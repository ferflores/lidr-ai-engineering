# Session 13 — traza de prueba en memoria

**Esta evidencia no es la ejecución de entrega:** usa un planificador simulado,
retrieval de referencia y checkpoints en memoria. No verifica PostgreSQL ni llamadas reales al modelo.

El endpoint, el grafo de cinco nodos, los cálculos y los spans de Logfire sí se ejecutaron.

- HTTP: 200
- Estado: `validated`
- Trace ID: `0x01a22d43d13520540ed0ad7314a5de9c`
- Estimation ID: `c61ab88b-635c-4d44-bcad-2d2bc695aa60`
- SHA-256 de la transcripción compleja: `cc8cd536db246b2d5b189e746c990927c8c4d71abab2eee91fe2dc8ef5303c35`

[Spans originales](trace.jsonl) · [Informe JSON](report.json)

| Nodo | Duración (ms) |
|---|---:|
| `extract_requirements` | 0.269 |
| `classify_components` | 0.110 |
| `search_budgets` | 2.242 |
| `generate_estimate` | 0.238 |
| `validate_and_consolidate` | 0.123 |

Los cinco spans pertenecen a una sola traza y no se superponen.

La prueba con PostgreSQL está preparada en `tests/test_graph_postgres.py`.
La ejecución real se hace con `examples/session13/run.py` después de configurar la clave del modelo.
