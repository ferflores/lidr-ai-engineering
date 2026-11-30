"""Exercise the real PostgreSQL saver across endpoint restarts; no live LLM cost.

Run explicitly against the project database:
    TEST_POSTGRES_URL="$DATABASE_URL" uv run pytest -q tests/test_graph_postgres.py
"""

from contextlib import asynccontextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import shutil
from uuid import uuid4

import httpx
import pytest
from fastapi import FastAPI

from app.agent.router import get_graph_context, router
from app.config import Settings, get_settings
from app.graph import GraphContext, to_response
from app.services.graph_runtime import open_estimation_graph
from examples.session13.run import completed_spans, markdown_report, reference_search, trace_summary

POSTGRES_URL = os.environ.get("TEST_POSTGRES_URL")
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "session12" / "sample_transcript_complex.txt"
pytestmark = [pytest.mark.anyio, pytest.mark.skipif(not POSTGRES_URL, reason="Set TEST_POSTGRES_URL to run against project PostgreSQL.")]

COMPONENTS = [
    {"name": "Logistics backend", "category": "backend",
     "query": "business backend API orders route assignment tracking", "requirement_indexes": [0]},
    {"name": "SAP integration", "category": "integration",
     "query": "SAP ERP integration IDoc middleware retries", "requirement_indexes": [1]},
    {"name": "Driver mobile app", "category": "mobile",
     "query": "mobile app Android iOS offline proof of delivery", "requirement_indexes": [2]},
    {"name": "Analytics dashboard", "category": "analytics",
     "query": "analytics dashboard KPI reporting trends", "requirement_indexes": [3]},
]


class FixedPlanner:
    model = actual_model = "scripted-postgres-integration-test"

    def __init__(self):
        self.calls = 0

    async def extract_requirements(self, transcript):
        self.calls += 1
        assert transcript == EXAMPLE.read_text(encoding="utf-8")
        return [
            "An order, route, shipment-tracking and pricing backend with an API.",
            "SAP integration for invoicing, clients and item master data using IDocs.",
            "An Android/iOS delivery app with signatures, photographs and offline synchronization.",
            "An analytics dashboard with KPIs, historical trends, filters and alerts.",
        ]

    async def classify_components(self, requirements):
        return deepcopy(COMPONENTS)

    async def select_references(self, component, candidates):
        return [item["id"] for item in candidates[:2]]


async def test_postgres_state_survives_endpoint_restart_and_replay():
    started_at = datetime.now(timezone.utc).isoformat()
    settings = Settings(_env_file=None, database_url=POSTGRES_URL, graph_enabled=True,
                        rerank_enabled=False, rerank_preload=False)
    planner = FixedPlanner()
    searches = []

    async def search(arguments):
        searches.append(arguments.component)
        return await reference_search(arguments)

    @asynccontextmanager
    async def lifespan(application):
        async with open_estimation_graph(settings.database_url) as graph:
            application.state.estimation_graph = graph
            yield

    def create_app():
        application = FastAPI(lifespan=lifespan)
        application.include_router(router, prefix="/api/v1")
        application.dependency_overrides[get_settings] = lambda: settings
        application.dependency_overrides[get_graph_context] = lambda: GraphContext(planner, search)
        return application

    estimation_id = str(uuid4())
    config = {"configurable": {"thread_id": estimation_id}}
    transcript_bytes = EXAMPLE.read_bytes()
    request = {"transcript": transcript_bytes.decode("utf-8"), "hourly_rate_eur": 50}
    headers = {"X-Estimation-ID": estimation_id}
    first_app = create_app()
    async with first_app.router.lifespan_context(first_app):
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=first_app), base_url="http://test") as client:
            first = await client.post("/api/v1/agent/estimate", json=request, headers=headers)
            assert first.status_code == 200, first.text
            assert first.headers["X-Estimation-ID"] == estimation_id
            expected = first.json()
            assert expected["status"] == "validated"
            assert expected["estimate"]["estimated_hours"] == 3496.1
            assert expected["estimate"]["cost_eur"] == 174805
            assert len(expected["trace"]) == 5
        snapshot = await first_app.state.estimation_graph.aget_state(config)
        original_state = deepcopy(snapshot.values)
        assert len(original_state["budget_matches"]) == 8

    # A new app and saver connection must recover the completed run unchanged.
    restarted_app = create_app()
    async with restarted_app.router.lifespan_context(restarted_app):
        graph = restarted_app.state.estimation_graph
        persisted = await graph.aget_state(config)
        assert persisted.values == original_state
        assert not persisted.next
        assert to_response(persisted.values) == expected
        checkpoints_before = [item async for item in graph.aget_state_history(config)]
        assert len(checkpoints_before) >= 7
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=restarted_app), base_url="http://test") as client:
            repeated = await client.post("/api/v1/agent/estimate", json=request, headers=headers)
            assert repeated.status_code == 200
            assert repeated.json() == expected
            conflict = await client.post("/api/v1/agent/estimate",
                                         json={**request, "transcript": "A different customer requests a new backend."},
                                         headers=headers)
            assert conflict.status_code == 409
            repriced = await client.post("/api/v1/agent/estimate", json={**request, "hourly_rate_eur": 75}, headers=headers)
            assert repriced.status_code == 409
        after = await graph.aget_state(config)
        assert after.values == original_state
        assert len([item async for item in graph.aget_state_history(config)]) == len(checkpoints_before)
    assert planner.calls == 1
    assert searches == [component["name"] for component in COMPONENTS]

    if report_dir := os.environ.get("SESSION13_TEST_REPORT_DIR"):
        import logfire
        from sqlalchemy import text
        from app.db.session import get_engine

        output = Path(report_dir)
        output.mkdir(parents=True, exist_ok=True)
        engine = get_engine(settings.database_url)
        async with engine.connect() as connection:
            tables = (await connection.execute(text(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' "
                "AND table_name IN ('documents', 'chunks', 'checkpoints', 'checkpoint_blobs', "
                "'checkpoint_writes', 'checkpoint_migrations') ORDER BY table_name"
            ))).scalars().all()
            vector_present = bool(await connection.scalar(text(
                "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
            )))
            assert {"documents", "chunks", "checkpoints"} <= set(tables)
            assert vector_present
            documents = await connection.scalar(text("SELECT count(*) FROM documents"))
            chunks = await connection.scalar(text("SELECT count(*) FROM chunks"))
        await engine.dispose()
        logfire.force_flush()
        trace_file = Path(os.environ["LOGFIRE_TRACE_FILE"])
        if trace_file.resolve() != (output / "trace.jsonl").resolve():
            shutil.copyfile(trace_file, output / "trace.jsonl")
        report = {
            "execution": "postgres_integration_test",
            "decision_source": "Scripted test double in tests/test_graph_postgres.py. No live LLM API call.",
            "retrieval": "course_reference_scaffolding",
            "observability": "Logfire SDK with an exported OpenTelemetry trace",
            "trace_export": "trace.jsonl",
            "input": "examples/session12/sample_transcript_complex.txt",
            "input_sha256": hashlib.sha256(transcript_bytes).hexdigest(),
            "started_at_utc": started_at,
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "estimation_id": estimation_id,
            "thread_id": estimation_id,
            "model_requested": planner.model,
            "http_status": first.status_code,
            **trace_summary(completed_spans(output / "trace.jsonl"), estimation_id),
            "persistence": {
                "reopened_connection": True, "response_matches": True,
                "checkpoint_count": len(checkpoints_before), "pending_nodes": [],
                "budget_match_count": len(original_state["budget_matches"]),
                "requirement_count": len(original_state["requirements"]),
                "component_count": len(original_state["components"]),
                "repeat_did_not_duplicate_state": True,
                "conflicting_transcript_http_status": conflict.status_code,
                "conflicting_rate_http_status": repriced.status_code,
                "shared_database": {"tables": tables, "pgvector_installed": vector_present,
                                    "documents": documents, "chunks": chunks},
            },
            "result": expected,
        }
        (output / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        (output / "trace.md").write_text(markdown_report(report), encoding="utf-8")
        print("SESSION13_REPORT_BEGIN")
        print(json.dumps(report, ensure_ascii=False))
        print("SESSION13_REPORT_END")
