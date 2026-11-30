"""Logfire instrumentation and an optional portable OpenTelemetry span export."""

import atexit
import os
from pathlib import Path

import logfire
from fastapi import FastAPI
from opentelemetry.sdk.trace.export import ConsoleSpanExporter, SimpleSpanProcessor

from app.config import Settings


def configure_graph_observability(app: FastAPI, settings: Settings) -> None:
    """Instrument once, before FastAPI starts; credentials remain in the environment."""
    processors = []
    if settings.logfire_trace_file:
        path = Path(settings.logfire_trace_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        stream = path.open("a", encoding="utf-8", buffering=1)
        atexit.register(stream.close)
        processors.append(SimpleSpanProcessor(ConsoleSpanExporter(
            out=stream, formatter=lambda span: span.to_json(indent=None) + "\n",
        )))
    logfire.configure(
        service_name="estimation-ai",
        send_to_logfire=None if "LOGFIRE_SEND_TO_LOGFIRE" in os.environ else "if-token-present",
        console=False,
        additional_span_processors=processors,
    )
    # FastAPI dependencies include Settings and live clients. Do not serialize their values.
    logfire.instrument_fastapi(app, capture_headers=False, request_attributes_mapper=lambda request, attributes: {})
    logfire.instrument_asyncpg()
    logfire.instrument_httpx()
