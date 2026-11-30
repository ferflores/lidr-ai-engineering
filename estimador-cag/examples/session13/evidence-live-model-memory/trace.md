# Live-model graph check — memory checkpoints only

**Level 2 remains incomplete: PostgreSQL persistence was not exercised.**

This run used the real OpenAI Responses API and the same five LangGraph nodes. Retrieval used the course reference scaffolding; checkpoints were in memory. It is not evidence of project pgvector retrieval, a hosted Logfire trace, or persistence across a process restart.

- [Machine-readable report](report.json)
- [Exported Logfire/OpenTelemetry spans](trace.jsonl)

## Observed result

- Model: `gpt-5-mini-2025-08-07`
- Status returned by the graph: `validated`
- Duration: 70.891 seconds
- Completed sequential node spans: 5
- Memory checkpoints: 7
- Trace ID: `0x01a22d66e13c4dcee89a9aa3514f8acc`
- Source commit: `1fb100a9eca7af4a5832d11eaaca3ebb0e03e284`
- Working tree had uncommitted prompt corrections: `true`

## Targeted correction

The first run incorrectly priced technology preferences and delivery phasing as a fifth component. The prompts were adjusted to attach these constraints to implementable deliverables and to reject pricing a constraint-only component. The second and final run preserved the four requested software deliverables without that extra line. This is a check of one sample, not a general accuracy claim.

| Node | Measured duration (ms) |
|---|---:|
| `extract_requirements` | 19607.302 |
| `classify_components` | 13525.082 |
| `search_budgets` | 37700.110 |
| `generate_estimate` | 0.204 |
| `validate_and_consolidate` | 0.193 |

The existing planner and graph test files passed: **10 tests**.

The arithmetic produced 3570.8 hours and EUR 178540.00 using illustrative course references; this is not a commercial quote.
