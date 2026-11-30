"""Explicit sequential LangGraph; parallelism and recovery belong to the live session."""

from langgraph.graph import END, START, StateGraph

from app.graph import nodes
from app.graph.services import GraphContext
from app.graph.state import EstimationState

NODE_NAMES = (
    "extract_requirements", "classify_components", "search_budgets",
    "generate_estimate", "validate_and_consolidate",
)


def build_graph(checkpointer):
    builder = StateGraph(EstimationState, context_schema=GraphContext)
    for name in NODE_NAMES:
        builder.add_node(name, getattr(nodes, name))
    for source, target in zip((START, *NODE_NAMES), (*NODE_NAMES, END)):
        builder.add_edge(source, target)
    return builder.compile(checkpointer=checkpointer)
