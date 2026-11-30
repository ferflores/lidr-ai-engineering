"""Five state-pure nodes: read state, perform injected IO, return partial updates."""

from decimal import Decimal

import logfire
from langgraph.runtime import Runtime

from app.agent.tools import CalculateEstimate, SearchBudgets, calculate_estimate
from app.graph.services import GraphContext
from app.graph.state import BudgetMatch, EstimationState, GraphRunError


def event(step, action, purpose, observation):
    return {"step": step, "action": action, "purpose": purpose, "observation": observation}


def check_components(requirements, components):
    if not requirements or not components:
        raise GraphRunError("Requirements and components must be nonempty.")
    names = [item["name"].strip().casefold() for item in components]
    if any(not name for name in names) or len(names) != len(set(names)):
        raise GraphRunError("Component names must be nonempty and distinct.")
    indexes = [index for item in components for index in item["requirement_indexes"]]
    if (any(type(index) is not int for index in indexes)
            or sorted(indexes) != list(range(len(requirements)))):
        raise GraphRunError("Every requirement index must belong to exactly one component.")
    if any(not item["requirement_indexes"] or not item["category"].strip()
           or not item["query"].strip() for item in components):
        raise GraphRunError("Every component needs a category, search query and requirements.")


async def extract_requirements(state: EstimationState, runtime: Runtime[GraphContext]):
    with logfire.span("node: extract_requirements"):
        requirements = await runtime.context.planner.extract_requirements(state["transcript"])
        requirements = [item.strip() for item in requirements]
        if not requirements or any(not item for item in requirements):
            raise GraphRunError("The transcript must produce nonempty requirements.")
        return {"requirements": requirements, "model": runtime.context.planner.actual_model,
                "trace": [event(1, "extract_requirements", "Extract requested software scope.",
                                {"requirements": requirements})]}


async def classify_components(state: EstimationState, runtime: Runtime[GraphContext]):
    with logfire.span("node: classify_components"):
        components = await runtime.context.planner.classify_components(list(state["requirements"]))
        check_components(state["requirements"], components)
        return {"components": components, "model": runtime.context.planner.actual_model,
                "trace": [event(2, "classify_components", "Group scope into distinct components.",
                                {"components": components})]}


async def search_budgets(state: EstimationState, runtime: Runtime[GraphContext]):
    with logfire.span("node: search_budgets"):
        matches: list[BudgetMatch] = []
        searches = []
        for component in state["components"]:
            # Deliberately await each component before starting the next one.
            with logfire.span("budget: {component}", component=component["name"]):
                candidates = await runtime.context.search(SearchBudgets(
                    component=component["name"], query=component["query"], filters=None,
                    purpose="Find comparable historical work for this component."))
                evidence = {}
                for item in candidates:
                    if (not isinstance(item["id"], str) or not item["id"]
                            or type(item["estimated_hours"]) is not int or item["estimated_hours"] <= 0):
                        raise GraphRunError("Historical references require an ID and positive integer hours.")
                    if item["id"] in evidence and evidence[item["id"]] != item:
                        raise GraphRunError("A historical reference ID has conflicting evidence.")
                    evidence[item["id"]] = item
                selected = (await runtime.context.planner.select_references(
                    {**component, "requirement_indexes": list(component["requirement_indexes"]),
                     "requirements": [state["requirements"][index] for index in component["requirement_indexes"]]},
                    candidates)
                            if candidates else [])
                if len(selected) != len(set(selected)) or any(ref not in evidence for ref in selected):
                    raise GraphRunError("Selected reference IDs must be distinct and present in this search.")
                for reference_id in selected:
                    item = evidence[reference_id]
                    matches.append({"component": component["name"], "reference_budget_id": reference_id,
                                    "amount": item["estimated_hours"], "scope": item["scope"],
                                    "sector": item["sector"]})
                searches.append({"component": component["name"], "query": component["query"],
                                 "candidate_ids": list(evidence), "selected_ids": selected})
        return {"budget_matches": matches, "model": runtime.context.planner.actual_model,
                "trace": [event(3, "search_budgets", "Retrieve and select references sequentially.",
                                {"searches": searches, "matches": matches})]}


def calculate_from_state(state):
    evidence = {component["name"]: {} for component in state["components"]}
    for match in state["budget_matches"]:
        name, reference_id = match["component"], match["reference_budget_id"]
        if name not in evidence or reference_id in evidence[name]:
            raise GraphRunError("Budget evidence must belong to a component without duplicate references.")
        evidence[name][reference_id] = match["amount"]
    arguments = CalculateEstimate.model_validate({
        "components": [{"name": name, "reference_ids": list(refs), "reference_amounts": list(refs.values())}
                       for name, refs in evidence.items()],
        "purpose": "Consolidate all scoped components from verified historical evidence.",
    })
    return calculate_estimate(arguments, evidence, Decimal(state["hourly_rate_eur"]))


async def generate_estimate(state: EstimationState):
    with logfire.span("node: generate_estimate"):
        estimate = calculate_from_state(state)
        return {"estimate": estimate,
                "trace": [event(4, "generate_estimate", "Calculate hours and costs from references.", estimate)]}


async def validate_and_consolidate(state: EstimationState):
    with logfire.span("node: validate_and_consolidate"):
        errors = []
        try:
            check_components(state["requirements"], state["components"])
            if state["estimate"] != calculate_from_state(state):
                errors.append("The estimate does not match the historical evidence or calculated totals.")
        except (GraphRunError, ValueError) as exc:
            errors.append(str(exc))
        if state["estimate"] is None:
            errors.append("No estimate was generated.")
        else:
            errors.extend(f"No comparable historical budget for {row['name']}."
                          for row in state["estimate"]["components"] if row["unbudgeted"])
        status = "needs_review" if state["errors"] or errors else "validated"
        return {"status": status, "errors": errors,
                "trace": [event(5, "validate_and_consolidate", "Validate coverage, evidence and totals.",
                                {"status": status, "errors": [*state["errors"], *errors]})]}
