"""Keep the graph's PostgreSQL checkpointer open for the application lifetime."""

from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from sqlalchemy.engine import make_url

from app.graph import build_graph


def postgres_dsn(database_url: str) -> str:
    """Use the existing database with psycopg instead of SQLAlchemy's asyncpg driver."""
    return make_url(database_url).set(drivername="postgresql").render_as_string(hide_password=False)


@asynccontextmanager
async def open_estimation_graph(database_url: str):
    """Create LangGraph's own tables in the project database, then compile the graph."""
    async with AsyncPostgresSaver.from_conn_string(postgres_dsn(database_url)) as saver:
        await saver.setup()
        yield build_graph(saver)
