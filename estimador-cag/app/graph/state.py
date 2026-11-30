"""Serializable shared state and the existing service response boundary."""

import operator
from decimal import Decimal
from typing import Annotated, Any, Literal, NotRequired, TypedDict


class Component(TypedDict):
    name: str
    category: str
    query: str
    requirement_indexes: list[int]
    requirements: NotRequired[list[str]]


class BudgetCandidate(TypedDict):
    id: str
    scope: str
    sector: str
    estimated_hours: int


class BudgetMatch(TypedDict):
    component: str
    reference_budget_id: str
    amount: int
    scope: str
    sector: str


class EstimationState(TypedDict):
    estimation_id: str
    transcript: str
    hourly_rate_eur: str
    requirements: list[str]
    components: list[Component]
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: dict[str, Any] | None
    status: Literal["validated", "needs_review"] | None
    errors: Annotated[list[str], operator.add]
    trace: Annotated[list[dict[str, Any]], operator.add]
    model: str


class GraphRunError(RuntimeError):
    """A model or retrieval result does not satisfy the estimation contract."""


def initial_state(transcript: str, estimation_id: str,
                  hourly_rate: Decimal = Decimal("50")) -> EstimationState:
    """Initialize a NEW estimation; an empty reducer list does not reset a saved thread."""
    rate = Decimal(str(hourly_rate))
    if not transcript.strip() or not estimation_id or not rate.is_finite() or rate <= 0:
        raise ValueError("A transcript, estimation ID and positive finite hourly rate are required.")
    return {"estimation_id": estimation_id, "transcript": transcript, "hourly_rate_eur": str(rate),
            "requirements": [], "components": [], "budget_matches": [], "estimate": None,
            "status": None, "errors": [], "trace": [], "model": ""}


def to_response(state: EstimationState) -> dict[str, Any]:
    """Keep all S12 response fields and expose the required validation status."""
    if state["estimate"] is None or state["status"] is None:
        raise GraphRunError("The graph has not produced a consolidated estimate.")
    return {"model": state["model"], "effort": "medium", "estimate": state["estimate"],
            "trace": state["trace"], "status": state["status"]}
