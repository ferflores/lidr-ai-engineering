# Procedencia · Modelo real con checkpoints en memoria

Esta evidencia procede de la ejecución corregida sobre el transcript complejo, iniciada el `2026-11-30T17:00:46.749296+00:00`, con una duración de **70,891 segundos**.

- [Vista de la traza](trace.md)
- [Reporte original](report.json)
- [Spans originales de Logfire/OpenTelemetry](trace.jsonl)

`report.json` y `trace.jsonl` son copias sin modificaciones de los artefactos originales. En `trace.md` se retiró únicamente el enlace al primer intento, que no forma parte de este paquete; se conservaron sus resultados, tiempos y explicación de la corrección.

El reporte conserva el commit de origen `1fb100a9eca7af4a5832d11eaaca3ebb0e03e284` y `working_tree_dirty: true`: los prompts corregidos todavía no estaban confirmados cuando se ejecutó. Esta información no se ha reemplazado por el commit posterior de publicación.

## Qué demuestra

Los mismos cinco nodos de LangGraph ejecutaron llamadas reales a `gpt-5-mini-2025-08-07`, búsqueda secuencial con el retrieval de referencia del curso y cálculo real. Se registraron cinco spans completos, siete checkpoints en memoria y salida `validated`.

La revisión del caso confirmó los cuatro entregables solicitados. Las preferencias tecnológicas y prioridades quedaron adjuntas a sus entregables; no se cotizaron como una quinta partida. Esta revisión cubre el defecto observado en este caso, no una evaluación general de calidad del modelo.

Entrada: `examples/session12/sample_transcript_complex.txt`. SHA-256: `cc8cd536db246b2d5b189e746c990927c8c4d71abab2eee91fe2dc8ef5303c35`.

## Alcance

El reporte declara `live_model: true`, `postgres: false`, `retrieval: "reference"`, `checkpointer: "memory"` y `level_2_complete: false`. Esta ejecución no probó persistencia de PostgreSQL, recuperación híbrida del proyecto ni supervivencia del estado tras un reinicio de proceso.

Los spans son una exportación real de Logfire/OpenTelemetry; no se generó un enlace público de Logfire Cloud. El reporte y la [evidencia separada de PostgreSQL](../evidence-postgres/README.md) corresponden a ejecuciones distintas y no se presentan como un run integrado.
