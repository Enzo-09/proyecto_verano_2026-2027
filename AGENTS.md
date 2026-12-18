# AGENTS.md — Reglas de gobierno para `yt-story-lab`

Este documento define las reglas obligatorias y verificables para cualquier persona o agente de IA que trabaje en este repositorio. Ante cualquier duda, prima la regla más estricta.

## 1. Lectura obligatoria previa a editar

- **Regla:** Antes de crear, modificar o eliminar cualquier archivo de código o configuración, se deben leer completos `AGENTS.md`, `CONTRACTS.md` y `STATUS.md`.
- **Verificación:** Toda propuesta de cambio debe ser consistente con los contratos documentados y el estado actual de la fase en `STATUS.md`.

## 2. Sincronización estricta de contratos de datos

- **Regla:** Está prohibido agregar, renombrar, eliminar o cambiar tipos/restricciones de cualquier modelo Pydantic en `src/models.py` sin actualizar `CONTRACTS.md` **en el mismo cambio** (mismo commit/PR/tarea).
- **Verificación:** Si `git diff` incluye modificaciones en `src/models.py`, también debe incluir la actualización correspondiente en `CONTRACTS.md` (o justificación explícita si solo cambió un comentario sin impacto en el esquema).

## 3. Idempotencia en todas las etapas del pipeline

- **Regla:** Toda etapa en `src/stages/` debe ser estrictamente idempotente. Si el archivo de salida esperado ya existe y pasa la validación de su modelo Pydantic correspondiente, **NO** debe regenerarse ni invocarse a proveedores externos, salvo que el usuario pase explícitamente el flag `--force`.
- **Verificación:** Ejecutar la misma etapa dos veces consecutivas sobre el mismo `run` sin `--force` debe omitir el trabajo en la segunda ejecución y devolver/reutilizar el artefacto existente. Con `--force`, debe regenerarlo.

## 4. Logging literal de `ffmpeg` y `ffprobe`

- **Regla:** Todo comando de `ffmpeg` o `ffprobe` ejecutado por el sistema debe loguearse **completo y literal** (incluyendo binario, todos los flags y argumentos, por ejemplo mediante `shlex.join(cmd)`) **antes** de lanzar el subproceso.
- **Verificación:** Al inspeccionar los logs de una corrida, el comando registrado debe poder copiarse y ejecutarse manualmente en una terminal para reproducir exactamente la invocación.

## 5. Soporte obligatorio de `--test-mode`

- **Regla:** Todas las etapas y comandos de la CLI deben respetar el flag global `--test-mode`. Cuando esté activo, el pipeline debe generar salidas reducidas de **30 a 45 segundos** de duración total (guion corto, audio corto, video corto) para pruebas rápidas de integración y bajo costo.
- **Verificación:** Ejecutar el pipeline o cualquier etapa con `--test-mode` debe producir artefactos válidos dentro del rango de 30–45 segundos (o equivalentes en extensión/escala para esa etapa).

## 6. Prohibición de prompts literarios hardcodeados en Python

- **Regla:** Ningún archivo `.py` puede contener prompts literarios, plantillas narrativas, instrucciones de estilo de escritura ni guías creativas hardcodeadas. Todos los prompts viven exclusivamente en la carpeta `prompts/` (como archivos de texto/Markdown/YAML) y se cargan dinámicamente en tiempo de ejecución.
- **Verificación:** Revisión de `src/`: no debe haber strings multilínea extensos con instrucciones de generación de historias; solo rutas/referencias a archivos dentro de `prompts/`.

## 7. Alcance acotado y prohibición de refactors no pedidos

- **Regla:** No realizar refactors, renombrados masivos, reformateos de archivos ajenos ni agregar dependencias o abstracciones fuera del alcance explícito de la tarea actual.
- **Verificación:** Cada línea en `git diff` debe responder directamente al objetivo de la tarea solicitada.

## 8. Actualización de estado

- **Regla:** Al finalizar una tarea o hito de una fase, actualizar `STATUS.md` marcando el ítem completado (o registrando bloqueos si los hubiera).
