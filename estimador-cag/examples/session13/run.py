"""Execute the real HTTP endpoint and export a complete Logfire/OpenTelemetry trace.

The default uses live OpenAI calls and the project's PostgreSQL hybrid retriever.
The explicit reference mode swaps only retrieval for the course scaffolding; it
still uses a live planner and the same real PostgreSQL checkpointer.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from uuid import UUID, uuid4

HERE = Path(__file__).resolve().parent
PROJECT = HERE.parents[1]
sys.path.insert(0, str(PROJECT))

NODES = (
    "extract_requirements",
    "classify_components",
    "search_budgets",
    "generate_estimate",
    "validate_and_consolidate",
)


def completed_spans(path: Path) -> list[dict]:
    """Ignore Logfire's pending markers and retain the actual finished spans."""
    spans = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [span for span in spans
            if span.get("end_time") and span.get("attributes", {}).get("logfire.span_type") != "pending_span"]


def timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def trace_summary(spans: list[dict], estimation_id: str | None = None) -> dict:
    """Check actual span identity, completion, order and nonoverlapping node times."""
    if estimation_id is not None:
        matching_traces = {span["context"]["trace_id"] for span in spans
                           if span.get("attributes", {}).get("estimation_id") == estimation_id}
        spans = [span for span in spans if span["context"]["trace_id"] in matching_traces]
    selected = [span for span in spans if span["name"] in {f"node: {name}" for name in NODES}]
    selected.sort(key=lambda span: span["start_time"])
    assert [span["name"] for span in selected] == [f"node: {name}" for name in NODES], (
        "Expected one completed span for each of the five nodes. Use a fresh estimation ID."
    )
    trace_ids = {span["context"]["trace_id"] for span in selected}
    assert len(trace_ids) == 1, "All nodes must belong to one trace."
    trace_id = trace_ids.pop()
    execution_spans = [span for span in spans if span["context"]["trace_id"] == trace_id]
    span_ids = {span["context"]["span_id"] for span in execution_spans}
    for span in selected:
        assert span.get("parent_id") in span_ids, "A node's parent span is missing from the export."
    for previous, current in zip(selected, selected[1:]):
        assert timestamp(previous["end_time"]) <= timestamp(current["start_time"]), (
            "Node execution must remain sequential for this pre-work."
        )
    baseline = timestamp(selected[0]["start_time"])
    nodes = [{
        "node": span["name"].removeprefix("node: "),
        "span_id": span["context"]["span_id"],
        "parent_id": span["parent_id"],
        "started_at": span["start_time"],
        "finished_at": span["end_time"],
        "duration_ms": round((timestamp(span["end_time"]) - timestamp(span["start_time"])).total_seconds() * 1000, 3),
        "relative_start_ms": round((timestamp(span["start_time"]) - baseline).total_seconds() * 1000, 3),
    } for span in selected]
    return {"trace_id": trace_id, "completed_span_count": len(execution_spans),
            "node_count": len(nodes), "sequential": True, "nodes": nodes}


async def reference_search(arguments):
    from examples.session12.reference_retrieval import search_budgets_stub

    filters = {"sectors": [arguments.filters.sector]} if arguments.filters and arguments.filters.sector else None
    return [{"id": item["budget_id"], "scope": item["content_preview"], "sector": item["sector"],
             "estimated_hours": int(item["estimated_hours"])}
            for item in search_budgets_stub(arguments.query, filters)]


async def run(args) -> dict:
    # These imports intentionally happen after CLI environment configuration.
    import httpx
    import logfire
    from openai import AsyncOpenAI
    from sqlalchemy import text

    from app.agent.router import get_graph_context
    from app.config import get_settings
    from app.db.session import get_engine
    from app.graph import GraphContext, OpenAIPlanner, to_response
    from app.main import app
    from app.services.graph_runtime import open_estimation_graph

    settings = get_settings()
    if not settings.openai_api_key:
        raise SystemExit("Set OPENAI_API_KEY in the environment or the project's .env file.")
    transcript_bytes = args.transcript.read_bytes()
    transcript = transcript_bytes.decode("utf-8")
    estimation_id = str(args.estimation_id or uuid4())
    config = {"configurable": {"thread_id": estimation_id}}
    started_at = datetime.now(timezone.utc).isoformat()

    async def reference_context():
        async with AsyncOpenAI(api_key=settings.openai_api_key, max_retries=0) as client:
            yield GraphContext(OpenAIPlanner(client, model=args.model), reference_search)

    if args.retrieval == "reference":
        app.dependency_overrides[get_graph_context] = reference_context
    try:
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                        base_url="http://session13.local") as client:
                with logfire.span("session13.complete_estimation", estimation_id=estimation_id,
                                  input_file=args.transcript.name, retrieval=args.retrieval):
                    response = await client.post(
                        "/api/v1/agent/estimate",
                        json={"transcript": transcript, "hourly_rate_eur": args.hourly_rate},
                        headers={"X-Estimation-ID": estimation_id},
                    )
                    response.raise_for_status()
                    result = response.json()
                    assert response.headers["X-Estimation-ID"] == estimation_id
                    assert result["status"] in {"validated", "needs_review"}
                    assert [step["action"] for step in result["trace"]] == list(NODES)
    finally:
        app.dependency_overrides.pop(get_graph_context, None)

    # The app's saver connection is now CLOSED. Rebuild against a fresh connection.
    async with open_estimation_graph(settings.database_url) as graph:
        snapshot = await graph.aget_state(config)
        checkpoints = [item async for item in graph.aget_state_history(config)]
        assert snapshot.values["estimation_id"] == estimation_id
        assert snapshot.values["transcript"] == transcript
        assert not snapshot.next, "A completed run must have no pending graph nodes."
        assert to_response(snapshot.values) == result, "The reopened state differs from the HTTP response."
        assert len(checkpoints) >= 7, "Expected input/start checkpoints and one checkpoint per node."
        restored = {"reopened_connection": True, "response_matches": True,
                    "checkpoint_count": len(checkpoints), "pending_nodes": list(snapshot.next),
                    "budget_match_count": len(snapshot.values["budget_matches"]),
                    "requirement_count": len(snapshot.values["requirements"]),
                    "component_count": len(snapshot.values["components"])}

    engine = get_engine(settings.database_url)
    async with engine.connect() as connection:
        tables = (await connection.execute(text(
            "SELECT table_name FROM information_schema.tables "
            "WHERE table_schema = 'public' AND table_name IN "
            "('documents', 'chunks', 'checkpoints', 'checkpoint_blobs', 'checkpoint_writes', 'checkpoint_migrations') "
            "ORDER BY table_name"
        ))).scalars().all()
        vector_present = bool(await connection.scalar(text(
            "SELECT EXISTS (SELECT 1 FROM pg_extension WHERE extname = 'vector')"
        )))
        assert {"documents", "chunks", "checkpoints"} <= set(tables)
        assert vector_present, "Use the project's existing PostgreSQL database with pgvector."
        document_count = await connection.scalar(text("SELECT count(*) FROM documents"))
        chunk_count = await connection.scalar(text("SELECT count(*) FROM chunks"))
    await engine.dispose()
    restored["shared_database"] = {"tables": tables, "pgvector_installed": vector_present,
                                   "documents": document_count, "chunks": chunk_count}

    logfire.force_flush()
    observed_trace = trace_summary(completed_spans(args.output_dir / "trace.jsonl"), estimation_id)
    return {
        "execution": "live_openai_responses_and_postgres_checkpointer",
        "retrieval": "project_hybrid_pgvector" if args.retrieval == "hybrid" else "course_reference_scaffolding",
        "observability": "Logfire SDK with an exported OpenTelemetry trace",
        "trace_export": "trace.jsonl",
        "input": str(args.transcript.relative_to(PROJECT)) if args.transcript.is_relative_to(PROJECT) else args.transcript.name,
        "input_sha256": hashlib.sha256(transcript_bytes).hexdigest(),
        "started_at_utc": started_at,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "estimation_id": estimation_id,
        "thread_id": estimation_id,
        "model_requested": args.model,
        "http_status": response.status_code,
        **observed_trace,
        "persistence": restored,
        "result": result,
    }


def markdown_report(report: dict) -> str:
    result = report["result"]
    persistence = report["persistence"]
    lines = [
        "# Session 13 — complete execution trace", "",
        "This report is generated from a real HTTP execution. Timings, span IDs and checkpoint counts are measured.", "",
        f"**Execution mode:** `{report['execution']}`.",
        f"**Planning source:** {report.get('decision_source', 'Live OpenAI Responses API calls.')}", "",
        "- [Raw exported Logfire/OpenTelemetry spans](trace.jsonl)",
        "- [Machine-readable execution report](report.json)", "",
        f"- Input: `{report['input']}`",
        f"- Input SHA-256: `{report['input_sha256']}`",
        f"- Estimation / thread ID: `{report['estimation_id']}`",
        f"- Trace ID: `{report['trace_id']}`",
        f"- Actual model: `{result['model']}`",
        f"- Retrieval: `{report['retrieval']}`",
        f"- Status: **`{result['status']}`**",
        f"- Run started (UTC): `{report['started_at_utc']}`", "",
        "## Sequential node spans", "",
        "| Node | Start offset (ms) | Duration (ms) | Span ID |",
        "|---|---:|---:|---|",
    ]
    for node in report["nodes"]:
        lines.append(f"| `{node['node']}` | {node['relative_start_ms']:.3f} | {node['duration_ms']:.3f} | `{node['span_id']}` |")
    lines.extend([
        "", "All five node spans share one trace ID, have their parent spans in the export, and do not overlap.", "",
        "## PostgreSQL persistence", "",
        "The application saver was closed, then a new saver and graph were opened against the same project database.",
        f"The restored response equals the HTTP response. **{persistence['checkpoint_count']} checkpoints** remain,",
        f"with no pending nodes, {persistence['component_count']} components and {persistence['budget_match_count']} budget matches.", "",
        "The same database contains pgvector, `documents`, `chunks`, and LangGraph's checkpoint tables.",
        f"Historical corpus: {persistence['shared_database']['documents']} documents / {persistence['shared_database']['chunks']} chunks.", "",
        "## Estimate", "",
        "| Component | Estimated hours | Cost (EUR) | References |",
        "|---|---:|---:|---|",
    ])
    for component in result["estimate"]["components"]:
        if component["unbudgeted"]:
            hours, cost = "Pending", "Pending"
        else:
            hours, cost = f"{component['estimated_hours']:.1f}", f"{component['cost_eur']:.2f}"
        references = ", ".join(f"`{ref}`" for ref in component["reference_ids"]) or "None"
        name = component["name"].replace("|", "\\|").replace("\n", " ")
        lines.append(f"| {name} | {hours} | {cost} | {references} |")
    estimate = result["estimate"]
    label = "Total" if estimate["complete"] else "Subtotal with evidence"
    lines.extend(["", f"**{label}: {estimate['estimated_hours']:.1f} hours / {estimate['cost_eur']:.2f} EUR.**",
                  "The calculation reuses the S12 median-reference rule and 15% contingency.", "",
                  "`validated` means the implemented coverage/evidence/arithmetic checks passed; it is not human approval of a commercial quote.", ""])
    errors = result["trace"][-1]["observation"]["errors"]
    if errors:
        lines.extend(["## Review items", "", *[f"- {error}" for error in errors], ""])
    lines.extend([
        "## Trace access", "",
        "This is an exported trace from Logfire's SDK, suitable for review through the repository links above.",
        "It is not a Logfire Cloud public-trace URL. To also inspect the run in Logfire Cloud, configure `LOGFIRE_TOKEN`",
        "before running and share the recorded trace from the Logfire UI.", "",
    ])
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path, nargs="?", default=HERE.parent / "session12" / "sample_transcript_complex.txt")
    parser.add_argument("--model", default="gpt-5-mini")
    parser.add_argument("--retrieval", choices=["hybrid", "reference"], default="hybrid")
    parser.add_argument("--hourly-rate", type=float, default=50)
    parser.add_argument("--estimation-id", type=UUID, help="A new estimation UUID; generated when omitted.")
    parser.add_argument("--output-dir", type=Path, default=HERE / "evidence")
    parser.add_argument("--print-report", action="store_true",
                        help="Also print the generated report between markers for CI log retrieval.")
    args = parser.parse_args()
    args.transcript = args.transcript.resolve()
    args.output_dir = args.output_dir.resolve()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    trace_file = args.output_dir / "trace.jsonl"
    trace_file.write_text("", encoding="utf-8")
    os.environ["GRAPH_ENABLED"] = "true"
    os.environ["GRAPH_MODEL"] = args.model
    os.environ["LOGFIRE_TRACE_FILE"] = str(trace_file)
    # This evidence run must capture every node even in a host that samples traces.
    os.environ["OTEL_TRACES_SAMPLER"] = "always_on"
    os.environ["OTEL_TRACES_SAMPLER_ARG"] = "1"
    report = asyncio.run(run(args))
    (args.output_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (args.output_dir / "trace.md").write_text(markdown_report(report), encoding="utf-8")
    print(json.dumps({"status": report["result"]["status"], "estimation_id": report["estimation_id"],
                      "trace_id": report["trace_id"], "node_count": report["node_count"],
                      "checkpoint_count": report["persistence"]["checkpoint_count"],
                      "report": str(args.output_dir / "trace.md")}, indent=2))
    if args.print_report:
        print("SESSION13_REPORT_BEGIN")
        print(json.dumps(report, ensure_ascii=False))
        print("SESSION13_REPORT_END")


if __name__ == "__main__":
    main()
