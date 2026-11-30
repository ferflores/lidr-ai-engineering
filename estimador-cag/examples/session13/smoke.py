"""Export a clearly labeled smoke-test trace: scripted planner and in-memory checkpoints.

This is reviewable development evidence, not the required PostgreSQL/live-model run.
"""

import asyncio
import hashlib
import json
import os
from pathlib import Path
import sys
from uuid import uuid4

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
os.environ['OTEL_TRACES_SAMPLER'] = 'always_on'
os.environ['OTEL_TRACES_SAMPLER_ARG'] = '1'
os.environ['LOGFIRE_SEND_TO_LOGFIRE'] = 'false'

import httpx
import logfire
from fastapi import FastAPI
from langgraph.checkpoint.memory import InMemorySaver

from app.agent.router import get_graph_context, router
from app.config import Settings, get_settings
from app.graph import GraphContext, build_graph
from app.services.graph_observability import configure_graph_observability
from examples.session13.run import completed_spans, reference_search, trace_summary
from tests.test_graph_postgres import EXAMPLE, FixedPlanner


async def main():
    output = HERE / 'evidence-smoke'
    output.mkdir(parents=True, exist_ok=True)
    trace_file = output / 'trace.jsonl'
    trace_file.write_text('', encoding='utf-8')
    settings = Settings(_env_file=None, graph_enabled=False, logfire_trace_file=str(trace_file))
    application = FastAPI()
    application.include_router(router, prefix='/api/v1')
    application.state.estimation_graph = build_graph(InMemorySaver())
    planner = FixedPlanner()
    planner.model = planner.actual_model = 'scripted-smoke-test'
    application.dependency_overrides[get_settings] = lambda: settings
    application.dependency_overrides[get_graph_context] = lambda: GraphContext(planner, reference_search)
    configure_graph_observability(application, settings)
    estimation_id = str(uuid4())
    transcript = EXAMPLE.read_bytes()
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=application), base_url='http://smoke') as client:
        response = await client.post('/api/v1/agent/estimate',
                                     json={'transcript': transcript.decode('utf-8'), 'hourly_rate_eur': 50},
                                     headers={'X-Estimation-ID': estimation_id})
        response.raise_for_status()
    logfire.force_flush()
    summary = trace_summary(completed_spans(trace_file), estimation_id)
    report = {'execution': 'in_memory_smoke_test', 'input': 'sample_transcript_complex.txt',
              'input_sha256': hashlib.sha256(transcript).hexdigest(), 'estimation_id': estimation_id,
              'decision_source': 'Scripted test planner; no live model call.',
              'retrieval': 'Course reference scaffolding', 'checkpoint_backend': 'InMemorySaver',
              'postgres_verified': False, 'http_status': response.status_code,
              **summary, 'result': response.json()}
    (output / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    lines = ['# Session 13 — traza de prueba en memoria', '',
             '**Esta evidencia no es la ejecución de entrega:** usa un planificador simulado,',
             'retrieval de referencia y checkpoints en memoria. No verifica PostgreSQL ni llamadas reales al modelo.', '',
             'El endpoint, el grafo de cinco nodos, los cálculos y los spans de Logfire sí se ejecutaron.', '',
             f'- HTTP: {response.status_code}', f'- Estado: `{response.json()["status"]}`',
             f'- Trace ID: `{summary["trace_id"]}`', f'- Estimation ID: `{estimation_id}`',
             f'- SHA-256 de la transcripción compleja: `{report["input_sha256"]}`', '',
             '[Spans originales](trace.jsonl) · [Informe JSON](report.json)', '',
             '| Nodo | Duración (ms) |', '|---|---:|']
    lines.extend(f'| `{node["node"]}` | {node["duration_ms"]:.3f} |' for node in summary['nodes'])
    lines.extend(['', 'Los cinco spans pertenecen a una sola traza y no se superponen.', '',
                  'La prueba con PostgreSQL está preparada en `tests/test_graph_postgres.py`.',
                  'La ejecución real se hace con `examples/session13/run.py` después de configurar la clave del modelo.', ''])
    (output / 'trace.md').write_text('\n'.join(lines), encoding='utf-8')
    print(json.dumps({key: report[key] for key in ['execution', 'http_status', 'trace_id', 'node_count', 'postgres_verified']}, indent=2))


if __name__ == '__main__':
    asyncio.run(main())
