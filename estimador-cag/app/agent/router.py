"""Expose the sequential graph through the existing transcript-to-estimate endpoint."""

from collections.abc import AsyncIterator
from decimal import Decimal
from typing import Annotated
from uuid import UUID, uuid4

import logfire
from fastapi import APIRouter, Depends, Header, HTTPException, Request, Response
from openai import AsyncOpenAI, OpenAIError
from psycopg import Error as PostgresError
from pydantic import BaseModel, Field
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncSession

from app.agent.retrieval import budget_search
from app.config import Settings, get_settings
from app.db.session import get_db_session
from app.embedding_pipeline.retrieval import RerankerUnavailable
from app.embedding_pipeline.router import get_embedder, get_reranker
from app.graph import GraphContext, GraphRunError, OpenAIPlanner, initial_state, to_response

router = APIRouter(tags=["Agent estimates"])


class EstimateRequest(BaseModel):
    transcript: str = Field(min_length=10, max_length=100_000, pattern=r"\S")
    hourly_rate_eur: Decimal = Field(default=Decimal("50"), gt=0, le=1000, decimal_places=2)


async def get_graph_context(
    request: EstimateRequest,
    settings: Settings = Depends(get_settings),
    session: AsyncSession = Depends(get_db_session),
) -> AsyncIterator[GraphContext | None]:
    """Request-scoped clients are runtime context, never checkpointed graph state."""
    if not settings.openai_api_key:
        yield None
        return
    async with AsyncOpenAI(api_key=settings.openai_api_key, max_retries=0) as client:
        search = budget_search(session, settings, get_embedder(settings), get_reranker(settings))
        yield GraphContext(planner=OpenAIPlanner(client, model=settings.graph_model), search=search)


@router.post("/agent/estimate")
async def estimate(
    request: EstimateRequest,
    http_request: Request,
    response: Response,
    settings: Settings = Depends(get_settings),
    context: GraphContext | None = Depends(get_graph_context),
    estimation_id: Annotated[UUID | None, Header(alias="X-Estimation-ID")] = None,
):
    graph = getattr(http_request.app.state, "estimation_graph", None)
    if graph is None:
        raise HTTPException(503, "The estimation graph is disabled or has not started.")
    thread_id = str(estimation_id or uuid4())
    response.headers["X-Estimation-ID"] = thread_id
    config = {"configurable": {"thread_id": thread_id}}
    try:
        with logfire.span("estimate.run", estimation_id=thread_id):
            previous = await graph.aget_state(config)
            if previous.values:
                if (previous.values.get("transcript") != request.transcript
                        or Decimal(previous.values["hourly_rate_eur"]) != request.hourly_rate_eur):
                    raise HTTPException(409, "This estimation ID belongs to a different request. Use a new ID.")
                if previous.next or previous.values.get("status") is None:
                    raise HTTPException(409, "This estimation is unfinished. Use a new ID for a fresh execution.")
                # Reinvoking with new input would merge reducer channels and duplicate evidence.
                return to_response(previous.values)
            if context is None:
                raise HTTPException(503, "The OpenAI API key is missing.")
            result = await graph.ainvoke(
                initial_state(request.transcript, thread_id, request.hourly_rate_eur),
                config,
                context=context,
            )
            return to_response(result)
    except (SQLAlchemyError, PostgresError, RerankerUnavailable) as exc:
        raise HTTPException(503, "Historical budget retrieval or checkpoint persistence is unavailable.") from exc
    except OpenAIError as exc:
        raise HTTPException(502, "The OpenAI API could not complete the estimate.") from exc
    except GraphRunError as exc:
        raise HTTPException(502, str(exc)) from exc
