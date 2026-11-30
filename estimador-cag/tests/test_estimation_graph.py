"""Verify graph execution, evidence boundaries and state isolation without external IO."""

import asyncio
from copy import deepcopy
from decimal import Decimal

import pytest
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.runtime import Runtime

from app.graph import GraphContext, GraphRunError, build_graph, initial_state, to_response
from app.graph import nodes
from app.graph.build import NODE_NAMES


class FakePlanner:
    model = actual_model = "scripted-test-double"

    async def extract_requirements(self, transcript):
        return ["Order management API", "SAP invoicing synchronization"]

    async def classify_components(self, requirements):
        return [
            {"name": "Orders", "category": "backend", "query": "order management API",
             "requirement_indexes": [0]},
            {"name": "ERP", "category": "integration", "query": "SAP invoicing integration",
             "requirement_indexes": [1]},
        ]

    async def select_references(self, component, candidates):
        return [candidate["id"] for candidate in candidates]


class SearchProbe:
    def __init__(self, *, missing_erp=False):
        self.missing_erp = missing_erp
        self.events = []
        self.active = 0
        self.max_active = 0

    async def __call__(self, arguments):
        self.events.append(("start", arguments.component))
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        await asyncio.sleep(0)
        self.active -= 1
        self.events.append(("end", arguments.component))
        if arguments.component == "ERP" and self.missing_erp:
            return []
        hours = 100 if arguments.component == "Orders" else 200
        return [{"id": f"budget::{arguments.component}", "scope": arguments.query,
                 "sector": "logistics", "estimated_hours": hours}]


async def run_graph(*, planner=None, search=None):
    search = search or SearchProbe()
    graph = build_graph(InMemorySaver())
    config = {"configurable": {"thread_id": "graph-unit-test"}}
    state = await graph.ainvoke(initial_state("Estimate the requested order API and SAP integration.",
                                             "graph-unit-test", Decimal("50")), config,
                               context=GraphContext(planner or FakePlanner(), search))
    return graph, config, state, search


def test_graph_preserves_contract_and_executes_searches_sequentially():
    async def check():
        graph, config, state, search = await run_graph()
        response = to_response(state)
        assert set(response) == {"model", "effort", "estimate", "trace", "status"}
        assert response["status"] == "validated"
        assert response["estimate"]["estimated_hours"] == 345
        assert response["estimate"]["cost_eur"] == 17250
        assert [event["action"] for event in response["trace"]] == list(NODE_NAMES)
        assert search.max_active == 1
        assert search.events == [("start", "Orders"), ("end", "Orders"), ("start", "ERP"), ("end", "ERP")]
        snapshot = await graph.aget_state(config)
        assert snapshot.next == () and snapshot.values == state
        assert len(state["budget_matches"]) == 2
        assert len(state["trace"]) == 5
    asyncio.run(check())


def test_missing_reference_returns_reviewable_partial_estimate():
    _, _, state, _ = asyncio.run(run_graph(search=SearchProbe(missing_erp=True)))
    assert state["status"] == "needs_review"
    assert state["estimate"]["complete"] is False
    assert state["estimate"]["components"][1]["unbudgeted"] is True
    assert state["estimate"]["components"][1]["estimated_hours"] == 0
    assert state["estimate"]["estimated_hours"] == 115
    assert state["errors"] == ["No comparable historical budget for ERP."]
    assert [item["action"] for item in state["trace"]] == list(NODE_NAMES)


def test_model_cannot_invent_reference_ids():
    class InventedReference(FakePlanner):
        async def select_references(self, component, candidates):
            return ["nonexistent-budget"]
    with pytest.raises(GraphRunError, match="present in this search"):
        asyncio.run(run_graph(planner=InventedReference()))


def test_model_cannot_silently_omit_or_double_count_requirements():
    class MissingScope(FakePlanner):
        async def classify_components(self, requirements):
            components = await super().classify_components(requirements)
            components[1]["requirement_indexes"] = [0]
            return components
    with pytest.raises(GraphRunError, match="exactly one component"):
        asyncio.run(run_graph(planner=MissingScope()))


def test_each_node_returns_partial_updates_without_mutating_input():
    async def check():
        state = initial_state("Order API and SAP integration.", "pure-state-test")
        runtime = Runtime(context=GraphContext(FakePlanner(), SearchProbe()))
        for name in NODE_NAMES:
            before = deepcopy(state)
            function = getattr(nodes, name)
            update = await function(state, runtime) if name in NODE_NAMES[:3] else await function(state)
            assert state == before, f"{name} mutated input state"
            assert set(update) < set(state), f"{name} returned full state"
            for key, value in update.items():
                state[key] = state[key] + value if key in {"trace", "errors", "budget_matches"} else value
        assert state["status"] == "validated"
    asyncio.run(check())


def test_validation_detects_changed_totals():
    async def check():
        _, _, state, _ = await run_graph()
        state = deepcopy(state)
        state["estimate"]["cost_eur"] = 1
        update = await nodes.validate_and_consolidate(state)
        assert update["status"] == "needs_review"
        assert "calculated totals" in update["errors"][0]
    asyncio.run(check())
