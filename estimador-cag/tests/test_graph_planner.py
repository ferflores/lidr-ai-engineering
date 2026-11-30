"""Exercise structured planning through the real OpenAI SDK and a mock HTTP transport."""

import asyncio
import json

import httpx
import pytest
from langgraph.checkpoint.memory import InMemorySaver
from openai import AsyncOpenAI

from app.graph import GraphContext, GraphRunError, OpenAIPlanner, build_graph, initial_state

MODEL = "gpt-5-mini-2025-08-07"
TRANSCRIPT = "Build an order management API that also calculates shipment prices."
REQUIREMENTS = ["Order management API", "Calculate shipment prices in the API"]
COMPONENT = {"name": "Orders", "category": "backend", "query": "order management API shipment pricing",
             "requirement_indexes": [0, 1]}
REFERENCE = {"id": "budget::orders", "scope": "Order API with shipment pricing",
             "sector": "logistics", "estimated_hours": 120}


def response_body(data=None, *, status="completed", refusal=False):
    content = ([{"type": "refusal", "refusal": "The test response refuses this request."}] if refusal
               else [{"type": "output_text", "text": json.dumps(data), "annotations": []}])
    return {"id": "resp_planner_fixture", "object": "response", "created_at": 0,
            "model": MODEL, "status": status,
            "output": [{"type": "message", "id": "msg_fixture", "role": "assistant",
                        "status": "completed", "content": content}] if status == "completed" else [],
            "incomplete_details": {"reason": "max_output_tokens"} if status == "incomplete" else None}


def test_sdk_structured_planning_and_original_scope_reach_reference_selection():
    schemas = []

    def transport(request):
        assert request.url.path == "/v1/responses"
        body = json.loads(request.content)
        assert body["model"] == "gpt-5-mini"
        assert body["reasoning"] == {"effort": "medium"}
        output_format = body["text"]["format"]
        assert output_format["type"] == "json_schema" and output_format["strict"] is True
        assert output_format["schema"]["additionalProperties"] is False
        schema = output_format["name"]
        schemas.append(schema)
        if schema == "RequirementsResult":
            assert body["input"] == TRANSCRIPT
            data = {"requirements": REQUIREMENTS}
        elif schema == "ComponentsResult":
            assert json.loads(body["input"]) == {"0": REQUIREMENTS[0], "1": REQUIREMENTS[1]}
            data = {"components": [COMPONENT]}
        else:
            assert schema == "ReferencesResult"
            payload = json.loads(body["input"])
            assert payload["component"] == {**COMPONENT, "requirements": REQUIREMENTS}
            assert payload["candidates"] == [REFERENCE]
            data = {"reference_ids": [REFERENCE["id"]]}
        return httpx.Response(200, json=response_body(data))

    async def run():
        async def search(arguments):
            assert arguments.component == COMPONENT["name"]
            return [REFERENCE]

        async with AsyncOpenAI(api_key="offline-test", base_url="https://fixture.invalid/v1",
                               http_client=httpx.AsyncClient(transport=httpx.MockTransport(transport))) as client:
            planner = OpenAIPlanner(client)
            state = await build_graph(InMemorySaver()).ainvoke(
                initial_state(TRANSCRIPT, "sdk-fixture"), {"configurable": {"thread_id": "sdk-fixture"}},
                context=GraphContext(planner, search))
        assert planner.actual_model == state["model"] == MODEL
        assert state["requirements"] == REQUIREMENTS
        assert state["components"] == [COMPONENT]
        assert state["budget_matches"][0]["reference_budget_id"] == REFERENCE["id"]
        assert state["status"] == "validated"
        assert state["estimate"]["estimated_hours"] == 138
        assert state["estimate"]["cost_eur"] == 6900

    asyncio.run(run())
    assert schemas == ["RequirementsResult", "ComponentsResult", "ReferencesResult"]


@pytest.mark.parametrize("reply", [response_body(status="incomplete"), response_body(refusal=True)])
def test_incomplete_and_refused_sdk_responses_raise_graph_error(reply):
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=reply))
        async with AsyncOpenAI(api_key="offline-test", base_url="https://fixture.invalid/v1",
                               http_client=httpx.AsyncClient(transport=transport)) as client:
            with pytest.raises(GraphRunError, match="completed structured planning result"):
                await OpenAIPlanner(client).extract_requirements(TRANSCRIPT)
    asyncio.run(run())


def test_invalid_sdk_structured_output_uses_graph_error_contract():
    async def run():
        transport = httpx.MockTransport(lambda _: httpx.Response(200, json=response_body({"requirements": []})))
        async with AsyncOpenAI(api_key="offline-test", base_url="https://fixture.invalid/v1",
                               http_client=httpx.AsyncClient(transport=transport)) as client:
            with pytest.raises(GraphRunError, match="invalid structured planning result"):
                await OpenAIPlanner(client).extract_requirements(TRANSCRIPT)
    asyncio.run(run())
