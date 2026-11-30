# Procedencia · Integración con PostgreSQL

Estos archivos proceden del [run de GitHub Actions 46470577909](https://github.com/ferflores/lidr-ai-engineering/actions/runs/46470577909), ejecutado sobre el commit [`6caba86000d4d470c3ab14bbe8e2d31fb04e58d7`](https://github.com/ferflores/lidr-ai-engineering/commit/6caba86000d4d470c3ab14bbe8e2d31fb04e58d7) de `session-13/pre-work`.

- [Vista de la traza](trace.md)
- [Reporte original](report.json)
- [Spans originales de Logfire/OpenTelemetry](trace.jsonl)

Los tres archivos son copias sin modificaciones del directorio `integration/` del artefacto del workflow. El reporte original no incorpora `source_commit`; la atribución al commit anterior procede del run de CI y se documenta aquí sin modificar el reporte.

## Qué demuestra

La prueba ejecutó el endpoint y los cinco nodos contra PostgreSQL real, utilizando el servicio `postgres` del `docker-compose.yml` del proyecto en el entorno de CI. Al cerrar y reabrir el saver recuperó la misma respuesta y siete checkpoints, sin nodos pendientes. Repetir la petición no duplicó estado; cambiar la transcripción o la tarifa con el mismo identificador devolvió HTTP 409.

La base tenía pgvector, `documents`, `chunks` y las tablas de checkpoints. Las tablas de documentos y chunks estaban vacías: la recuperación utilizada por esta prueba fue el scaffolding de referencia. El planificador era un doble de prueba explícito (`scripted-postgres-integration-test`), sin llamadas al modelo.

Entrada: `examples/session12/sample_transcript_complex.txt`. SHA-256: `cc8cd536db246b2d5b189e746c990927c8c4d71abab2eee91fe2dc8ef5303c35`.

## Alcance

Esta evidencia corresponde a una base de integración de CI con la configuración del proyecto. No demuestra una ejecución con OpenAI y PostgreSQL juntos ni una ejecución contra una base desplegada del usuario. Los tiempos corresponden a planificación simulada y no sirven para medir latencia del modelo.

Los spans son una exportación real de Logfire/OpenTelemetry; no se generó un enlace público de Logfire Cloud.
