# Pre-work 13 · Grafo de estimación secuencial

El endpoint existente `POST /api/v1/agent/estimate` ejecuta ahora un grafo LangGraph dentro del servicio IA. Los cinco nodos se ejecutan en orden; la búsqueda espera el resultado de cada componente antes de pasar al siguiente. El backend de negocio conserva la misma petición.

## Estado de la entrega

**Rama publicada; PostgreSQL y modelo real verificados en ejecuciones separadas. Falta la ejecución integrada con ambos.**

La rama [session-13/pre-work](https://github.com/ferflores/lidr-ai-engineering/tree/session-13/pre-work) está publicada. El [workflow 46470577909](https://github.com/ferflores/lidr-ai-engineering/actions/runs/46470577909), sobre el commit `6caba86000d4d470c3ab14bbe8e2d31fb04e58d7`, completó la prueba de integración con PostgreSQL. En ese run, la etapa con OpenAI real se omitió porque el secreto `OPENAI_API_KEY` no estaba configurado en GitHub Actions.

| Evidencia | Planificador | Retrieval | Checkpointer | Resultado observado |
|---|---|---|---|---|
| [PostgreSQL real en CI](evidence-postgres/trace.md) · [procedencia](evidence-postgres/README.md) | Doble de prueba explícito | Scaffolding del curso | PostgreSQL real del compose del proyecto | Cinco spans, siete checkpoints, estado recuperado con una conexión nueva, repetición sin duplicados y conflictos HTTP 409. |
| [Modelo real con memoria](evidence-live-model-memory/trace.md) · [procedencia](evidence-live-model-memory/README.md) | `gpt-5-mini-2025-08-07`, llamadas reales | Scaffolding del curso | `InMemorySaver` | Cinco spans, siete checkpoints en memoria, cuatro entregables y `validated` en 70,891 segundos. |

Ambas ejecuciones usaron el archivo original `sample_transcript_complex.txt` con la misma huella SHA-256, registrada en sus reportes. Son ejecuciones distintas: todavía no existe evidencia de un run que combine el modelo real y PostgreSQL. La prueba de CI verificó que pgvector, `documents`, `chunks` y las tablas de checkpoints conviven en la misma base; el corpus estaba vacío y la búsqueda de esa prueba usó el scaffolding.

Los reportes y spans originales se conservan con su procedencia. La ejecución con modelo registra su commit original y `working_tree_dirty: true`; no se ha atribuido a un commit posterior. También se conserva la [prueba inicial con memoria y planificador simulado](evidence-smoke/trace.md), identificada como tal.

Para cerrar la comprobación integrada, ejecutar el runner con las credenciales del modelo y el PostgreSQL del proyecto. Logfire ya exporta spans reales a JSONL. En estas evidencias no hubo `LOGFIRE_TOKEN` ni un enlace público de Logfire Cloud; configurar el token permite enviar otra ejecución a ese servicio y compartirla con George.

## Grafo

```mermaid
flowchart TD
    start([START]) --> extract[extract_requirements]
    extract --> classify[classify_components]
    classify --> search[search_budgets]
    search --> generate[generate_estimate]
    generate --> validate[validate_and_consolidate]
    validate --> finish([END])
```

| Nodo | Trabajo y actualización del estado |
|---|---|
| `extract_requirements` | Extrae requisitos con una respuesta estructurada del modelo. |
| `classify_components` | Agrupa requisitos en componentes con categoría y consulta de búsqueda. Verifica que todos estén asignados una sola vez. |
| `search_budgets` | Reutiliza el buscador híbrido de S10/S12 y selecciona referencias comparables. Ejecuta cada búsqueda y selección en secuencia. |
| `generate_estimate` | Reutiliza el cálculo de S12: mediana de horas históricas por componente, 15 % de contingencia y tarifa del proyecto. |
| `validate_and_consolidate` | Comprueba cobertura, evidencia y aritmética. Devuelve `validated` o `needs_review`; una partida sin referencias sigue visible como pendiente. |

Los nodos no modifican el estado recibido: devuelven diccionarios con actualizaciones parciales. Las llamadas a modelos, búsqueda y telemetría son operaciones externas inyectadas mediante `GraphContext`; no se afirma pureza matemática de esas operaciones. El estado persistido contiene datos serializables, nunca clientes, funciones ni sesiones de base de datos.

`budget_matches`, `errors` y `trace` usan `Annotated[list[...], operator.add]`. Cada nodo devuelve solamente sus nuevos elementos. La traza funcional conserva acciones, objetivos públicos y observaciones; no es una cadena de razonamiento privada del modelo.

## Archivos principales

| Archivo | Responsabilidad |
|---|---|
| [state.py](../../app/graph/state.py) | `TypedDict`, reducers y adaptación de la respuesta. |
| [services.py](../../app/graph/services.py) | Contrato de dependencias y planificador con respuestas estructuradas. |
| [nodes.py](../../app/graph/nodes.py) | Los cinco nodos y sus spans de Logfire. |
| [build.py](../../app/graph/build.py) | Nodos, aristas directas y compilación. |
| [graph_runtime.py](../../app/services/graph_runtime.py) | Ciclo de vida de `AsyncPostgresSaver` sobre `DATABASE_URL`. |
| [graph_observability.py](../../app/services/graph_observability.py) | Logfire, instrumentación HTTP/asyncpg y exportación JSONL. |
| [router.py](../../app/agent/router.py) | Endpoint conservado e identificador de la estimación. |
| [run.py](run.py) | Ejecución real, exportación de spans y verificación tras reabrir PostgreSQL. |
| [test_graph_postgres.py](../../tests/test_graph_postgres.py) | Integración, reinicio y repetición de una estimación. |

## Contrato HTTP e identificación

La petición de S12 sigue siendo válida:

```json
{
  "transcript": "Transcripción de la reunión...",
  "hourly_rate_eur": 50
}
```

La respuesta conserva `model`, `effort`, `estimate` y `trace`. **La implementación anterior de S12 no incluía `status`**; se añade ese campo para cumplir el enunciado, sin eliminar ni renombrar los campos anteriores. El endpoint antiguo `POST /api/v1/estimate` y la interfaz de Streamlit conservan su comportamiento.

El servicio genera un UUID para cada estimación y lo usa como `configurable.thread_id`. Lo devuelve en la cabecera `X-Estimation-ID`. El cliente puede enviar esa cabecera si ya tiene un UUID para la estimación; no es obligatorio cambiar los consumidores existentes.

Una petición posterior con el mismo ID, texto y tarifa devuelve el resultado persistido. Cambiar el texto o la tarifa con ese ID devuelve HTTP 409. Una ejecución incompleta también exige un ID nuevo para iniciar otra ejecución. Esto evita volver a añadir las mismas referencias a los reducers. La protección cubre repeticiones secuenciales; esta pre-sesión no implementa coordinación de peticiones simultáneas con un mismo ID ni recuperación avanzada.

`validated` indica que pasaron las comprobaciones implementadas de cobertura y consistencia. No equivale a la aprobación humana de una cotización. La mediana heredada de S12 sigue siendo una simplificación: hay que revisar que las referencias sean alternativas comparables y que el alcance comercial esté completo.

## Arranque con el PostgreSQL existente

Desde `estimador-cag/`:

```bash
uv sync --frozen
# Preparar .env a partir de .env.example y configurar OPENAI_API_KEY.
# DATABASE_URL apunta al PostgreSQL que ya utiliza el proyecto.
docker compose up -d postgres
uv run alembic upgrade head
uv run uvicorn app.main:app --reload
```

`AsyncPostgresSaver` usa psycopg; la búsqueda existente sigue usando SQLAlchemy/asyncpg. Ambos conectan a la misma base. Solo se cambia el prefijo de la URL para el driver del checkpointer. `setup()` crea sus tablas al arrancar y su conexión se mantiene abierta durante todo el lifespan. Alembic excluye esas tablas de la autogeneración porque sus migraciones pertenecen a LangGraph.

`GRAPH_ENABLED=true` es el valor por defecto. Si se desactiva para las pruebas históricas sin base de datos, `/agent/estimate` devuelve 503. No se sustituye silenciosamente PostgreSQL por memoria.

## Ejecución real y traza para entregar

Con la API arrancada, ingestar el corpus si todavía no está disponible:

```bash
uv run python scripts/ingest_corpus.py
```

En otra terminal, con el mismo `.env` y la misma base:

```bash
uv run python examples/session13/run.py \
  --output-dir examples/session13/runs/live
```

El runner llama al endpoint real mediante HTTP en proceso, con el lifespan de FastAPI, los modelos de OpenAI y el buscador del proyecto. Después cierra el saver, abre una conexión nueva y comprueba que la respuesta y el estado siguen en PostgreSQL. Usa la transcripción original `examples/session12/sample_transcript_complex.txt` y registra su SHA-256.

Genera tres archivos:

- `trace.jsonl`: spans reales exportados por Logfire/OpenTelemetry con tiempos, IDs y relaciones padre-hijo.
- `report.json`: respuesta HTTP, ID de estimación, ID de traza, checkpoints y comprobación de persistencia.
- `trace.md`: vista legible de los cinco nodos, sus tiempos y el resultado.

Para depurar con el retrieval del scaffolding permitido por el curso, manteniendo OpenAI y PostgreSQL reales:

```bash
uv run python examples/session13/run.py --retrieval reference \
  --output-dir examples/session13/runs/reference
```

Este modo se elige explícitamente. No se activa como fallback si falla el retrieval real. Los archivos de salida identifican siempre qué modo se ejecutó.

### Logfire Cloud

Configurar `LOGFIRE_TOKEN` antes de ejecutar el runner envía además la misma traza al proyecto de Logfire. En la interfaz se busca su `trace_id` y se comparte la traza con George. El enlace a un proyecto privado por sí solo no garantiza acceso al instructor.

La exportación no serializa los argumentos resueltos de FastAPI: incluyen objetos `Settings` y clientes que no deben aparecer en una traza compartida. El runner fuerza captura completa en su proceso para no perder nodos por muestreo.

## Verificación

```bash
uv run pytest -q
TEST_POSTGRES_URL="$DATABASE_URL" uv run pytest -q tests/test_graph_postgres.py
uv run alembic check
```

La prueba PostgreSQL se omite únicamente cuando no se define `TEST_POSTGRES_URL`. Para guardar su evidencia, ejecutar en un proceso nuevo:

```bash
OTEL_TRACES_SAMPLER=always_on OTEL_TRACES_SAMPLER_ARG=1 \
LOGFIRE_SEND_TO_LOGFIRE=false \
LOGFIRE_TRACE_FILE=examples/session13/runs/integration/trace.jsonl \
SESSION13_TEST_REPORT_DIR=examples/session13/runs/integration \
TEST_POSTGRES_URL="$DATABASE_URL" \
uv run pytest -q -s tests/test_graph_postgres.py
```

Esta prueba utiliza la transcripción compleja, un planificador simulado y el retrieval de referencia. El grafo, el endpoint, los reducers, el PostgreSQL y la medición de spans son reales. El informe deja explícito que no hubo llamadas al modelo.

El workflow reutiliza el servicio `postgres` de `docker-compose.yml`, aplica las migraciones existentes y verifica que las tablas de embeddings y checkpoints conviven. Guarda los archivos como artefactos de GitHub Actions. No añade otro servicio de infraestructura.

## Referencias

- [LangGraph: Graph API](https://docs.langchain.com/oss/python/langgraph/graph-api)
- [LangGraph: persistencia](https://docs.langchain.com/oss/python/langgraph/persistence)
- [AsyncPostgresSaver](https://reference.langchain.com/python/langgraph.checkpoint.postgres/aio/AsyncPostgresSaver)
- [Logfire: trazas manuales](https://pydantic.dev/docs/logfire/instrument/python/add-manual-tracing/)
- [Logfire: FastAPI](https://pydantic.dev/docs/logfire/integrations/web-frameworks/fastapi/)
- [Logfire: compartir trazas](https://pydantic.dev/docs/logfire/observe/public-traces/)

El Nivel 3 opcional se deja fuera de esta rama. También quedan fuera el paralelismo, los reintentos, los fallbacks y la intervención humana, conforme al alcance de la pre-sesión.
