# Session 13 — complete execution trace

This report is generated from a real HTTP execution. Timings, span IDs and checkpoint counts are measured.

**Execution mode:** `postgres_integration_test`.
**Planning source:** Scripted test double in tests/test_graph_postgres.py. No live LLM API call.

- [Raw exported Logfire/OpenTelemetry spans](trace.jsonl)
- [Machine-readable execution report](report.json)

- Input: `examples/session12/sample_transcript_complex.txt`
- Input SHA-256: `cc8cd536db246b2d5b189e746c990927c8c4d71abab2eee91fe2dc8ef5303c35`
- Estimation / thread ID: `cf97d71b-fa48-4105-97be-edfa4c04be33`
- Trace ID: `0x01a22d71bc047bacc0555606027eb111`
- Actual model: `scripted-postgres-integration-test`
- Retrieval: `course_reference_scaffolding`
- Status: **`validated`**
- Run started (UTC): `2026-11-30T17:12:38.110695+00:00`

## Sequential node spans

| Node | Start offset (ms) | Duration (ms) | Span ID |
|---|---:|---:|---|
| `extract_requirements` | 0.000 | 0.225 | `0xe894d077c34418fc` |
| `classify_components` | 2.084 | 0.175 | `0x73f6b0c2c29b8f2d` |
| `search_budgets` | 4.637 | 2.796 | `0x268eb9797c393529` |
| `generate_estimate` | 8.532 | 0.164 | `0x8e7b07464850fb9e` |
| `validate_and_consolidate` | 10.128 | 0.283 | `0x224a1018b9b06b6a` |

All five node spans share one trace ID, have their parent spans in the export, and do not overlap.

## PostgreSQL persistence

The application saver was closed, then a new saver and graph were opened against the same project database.
The restored response equals the HTTP response. **7 checkpoints** remain,
with no pending nodes, 4 components and 8 budget matches.

The same database contains pgvector, `documents`, `chunks`, and LangGraph's checkpoint tables.
Historical corpus: 0 documents / 0 chunks.

## Estimate

| Component | Estimated hours | Cost (EUR) | References |
|---|---:|---:|---|
| Logistics backend | 1201.8 | 60090.00 | `BUD-CORE-2023-02`, `BUD-CORE-2022-09` |
| SAP integration | 908.5 | 45425.00 | `BUD-SAP-2023-05`, `BUD-SAP-2021-12` |
| Driver mobile app | 816.5 | 40825.00 | `BUD-APP-2023-03`, `BUD-APP-2022-06` |
| Analytics dashboard | 569.3 | 28465.00 | `BUD-BI-2023-01`, `BUD-BI-2022-04` |

**Total: 3496.1 hours / 174805.00 EUR.**
The calculation reuses the S12 median-reference rule and 15% contingency.

`validated` means the implemented coverage/evidence/arithmetic checks passed; it is not human approval of a commercial quote.

## Trace access

This is an exported trace from Logfire's SDK, suitable for review through the repository links above.
It is not a Logfire Cloud public-trace URL. To also inspect the run in Logfire Cloud, configure `LOGFIRE_TOKEN`
before running and share the recorded trace from the Logfire UI.
