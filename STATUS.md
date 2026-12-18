# STATUS.md — Estado del proyecto `yt-story-lab` *(Proyecto completado)*

## Fase 0 — Fundación, entorno y gobierno *(Completada)*
- [x] Inicializar repositorio, entorno con `uv` (`pyproject.toml`, Python 3.11+) y dependencias base mínimas.
- [x] Crear estructura base de carpetas, archivos placeholder y `.gitignore` / `.env.example`.
- [x] Redactar `AGENTS.md`, encabezado de `CONTRACTS.md` y `STATUS.md` inicial.
- [x] Implementar utilidades base (`src/utils.py`: `generate_job_id`, logger Rich, `run_cmd`, `load_channel_config`).
- [x] Implementar diagnóstico `doctor` y stubs de CLI (`src/cli.py`) verificados con código de salida `0`.

## Fase 1 — Contratos, configuración y persistencia *(Completada)*
- [x] Definir modelos Pydantic de dominio y contratos de etapas en `src/models.py` (incluye helpers `save_json_model` y `load_json_model`).
- [x] Documentar todos los esquemas en `CONTRACTS.md`.
- [x] Crear perfil de prueba `channels/demo_en.yaml` y tests unitarios de contratos en `tests/test_contracts.py`.
- [x] Implementar helper de carga de configuración de canales (`channels/`) para el pipeline (`load_channel_config` en `src/utils.py`).
- [x] Implementar persistencia local en SQLite (`src/db.py`) para tracking de ejecuciones y fuentes procesadas.
- [x] Construir esqueleto de CLI con Typer y flags globales `--test-mode` y `--force` (`src/cli.py`).

## Fase 2 — Fuentes y generación de guion (Etapa 01) *(Completada)*
- [x] Definir interfaz e implementación base de proveedor LLM (`src/providers/llm.py`, `LLMProvider` + `OpenAICompatibleLLM`, extracción JSON, reintentos y tests en `tests/test_llm_provider.py`).
- [x] Implementar Fuente A: ingesta desde Reddit con anti-duplicados (`src/sources/reddit.py` y tests en `tests/test_reddit_source.py`).
- [x] Implementar Fuente B: pipeline encadenado de historias originales (escaleta -> bloques -> pulido -> segmentación en `src/stages/01_script.py`).
- [x] Crear plantillas de prompts en `prompts/` (`original_outline.md`, `original_expand_block.md`, `oral_polish.md`, `scene_segmentation.md`).
- [x] Implementar `src/stages/01_script.py` (idempotente, soporte `--test-mode`/`--force`), conectar subcomando `script` en `src/cli.py` y tests en `tests/test_stage_script.py`.

## Fase 3 — Narración y audio (Etapa 02) *(Completada)*
- [x] Definir interfaz e implementación base de proveedor TTS (`src/providers/tts.py`, `TTSProvider`, `EdgeTTSProvider`, `KokoroLocalProvider`, `ElevenLabsProvider`, `split_text_for_tts` y tests en `tests/test_tts.py`).
- [x] Implementar motor de audio (`src/audio_master.py`: silencios `anullsrc`, micro-fades, concatenación a `03_voice_clean.wav` con `SceneTiming`, `loudnorm` one/two-pass, mezcla ambiente loopeada a `03_master.wav`, generador `ensure_demo_ambient` y tests en `tests/test_audio_master.py`).
- [x] Implementar `src/subtitles.py` (`faster-whisper` con detección CUDA/CPU, `04_timestamps.json`, agrupación legible y compilación `04_subtitles.ass` con karaoke `\kf`) y `src/stages/02_audio.py` (idempotente, SQLite, conectado a `python -m src.cli audio`), con tests en `tests/test_subtitles.py` y `tests/test_stage_audio.py`.

## Fase 4 — Composición de video (Etapa 03) *(Completada)*
- [x] Definir interfaz e implementación base de proveedor de imágenes (`src/providers/image.py`: `ImageProvider`, `MockPlaceholderImageProvider`, `OpenAICompatibleImageProvider`, `LocalDiffusersOrComfyProvider`, `build_image_provider`, idempotencia por escena `scene_{id:04d}.png` y tests en `tests/test_image_provider.py`).
- [x] Implementar motor de renderizado en dos pasos (`src/video_render.py`: `detect_video_encoder` `h264_nvenc`/`libx264`, modo `scenes` con Ken Burns + fade-in/out + `concat demuxer -c:v copy` idempotente por clip, modo `atmosphere` con loops variados + `vignette` + `showwaves` opcional y loop sintético en `--test-mode`, y tests en `tests/test_video_render.py`).
- [x] Implementar `src/stages/03_video.py` (compositor final idempotente `05_final.mp4` + `05_video_manifest.json`, audio AAC 192k/48kHz, quemado ASS con escape en dos niveles o remux `-c:v copy`, verificación de delta con `ffprobe`, `--clean-tmp`, SQLite), conectar `python -m src.cli video`, agregar script de estrés `tests/stress_sync_test.py` y tests en `tests/test_stage_video.py`.

## Fase 5 — Empaquetado y publicación (Etapa 04) *(Completada)*
- [x] Implementar generador de metadatos y capítulos reales (`prompts/packaging_metadata.md`, `src/metadata_gen.py`: cálculo de capítulos desde `02_script.json` + `03_audio_manifest.json` o fallback automático cada ~5 min, formato `MM:SS`/`H:MM:SS`, `LLMProvider` con schema Pydantic, `thumbnail_hook` en `MetadataDocument`/`CONTRACTS.md`, `06_metadata.json` idempotente y acumulación de costo en SQLite, con tests en `tests/test_metadata.py`).
- [x] Implementar generador de miniaturas 1280x720 con Playwright headless (`playwright` en `pyproject.toml`, 3 plantillas HTML+CSS en `templates/thumbnails/`, `src/thumbnails.py` con selección de escena por mood, fallback en modo `atmosphere`, límite `< 2 MB` con compresión PNG/JPEG y `python -m src.cli preview-thumb`, con tests en `tests/test_thumbnails.py`).
- [x] Implementar `src/stages/04_package.py` (orquestación idempotente de metadatos y miniatura, SQLite) y conectar `package`, `upload` y `run` en `src/cli.py`.
- [x] Integración con YouTube Data API (`src/youtube_uploader.py`: OAuth por canal en `credentials/` gitignoreado, subida resumible con barra Rich, `privacyStatus="private"` hardcodeado, miniatura vía `thumbnails().set()`, `--dry-run`, con tests en `tests/test_package_upload.py`).
- [x] Crear perfiles YAML multi-canal validados con `doctor` (`channels/scifi_hfy_en.yaml`, `channels/horror_nosleep_en.yaml`, `channels/misterio_es.yaml`).
- [x] Implementar ejecutor por lotes confiable para corridas nocturnas (`src/batch.py`: soporte para colas YAML `{channel, count, test_mode}` y flags `--channel`/`--count`, aislamiento `try/except` por job con `runs/{job_id}/error.log` + `error_message`/`failed` en SQLite, tope opcional `--max-cost-usd` y tabla resumen con `rich`), conectar `python -m src.cli batch` en `src/cli.py`, crear `queues/example_batch.yaml` y agregar tests en `tests/test_batch.py`.
- [x] Implementar interfaz web local de revisión y aprobación (`src/web/api.py` con FastAPI/Uvicorn en `127.0.0.1:8000`, endpoints `/api/jobs`, `/api/jobs/{job_id}`, streaming con Range Requests para video/audio/miniatura, `rerun/{stage}`, `PATCH /metadata`, `POST /upload` siempre `private`; frontend liviano en `web/` con Vite + React + TypeScript + Tailwind CSS; comando `python -m src.cli ui` en `src/cli.py`).
- [x] Conectar métricas de YouTube Analytics API v2 y panel de experimentos (tabla `video_metrics` en `src/db.py`, `src/analytics.py` con OAuth `yt-analytics.readonly` y modo `--mock`, comando `python -m src.cli sync-metrics`, endpoint `GET /api/experiments` en `src/web/api.py`, pestaña `Experimentos` con tabla comparativa y gráfico de barras CTR/Retención 30s en `web/`, y tests en `tests/test_analytics.py`).

## Ajustes posteriores
- [x] Configurar `channels/demo_en.yaml` para formato de ~15 minutos (`ScriptConfig` y `LLMConfig.max_tokens` en `src/models.py` / `CONTRACTS.md`, `target_duration_sec: 900`, `2200–2500` palabras, `24–36` escenas), soporte de `max_tokens`/`num_ctx` y manejo de `finish_reason=length` en `src/providers/llm.py`, y pulido/segmentación por bloques con refuerzo anti-compresión en `src/stages/01_script.py` y `prompts/`.
- [x] Ajustar `src/stages/01_script.py` para modelos locales (`TARGET_WORDS_PER_BLOCK = 300`, 8 bloques para ~2.350 palabras manteniendo 1 bloque en `--test-mode`), agregar logs de conteo de palabras por sub-etapa (`expand`, `oral_polish`, `scene_segmentation`), reintento único de continuación (`prompts/original_expand_continue.md`) para bloques `< 75%` del objetivo y salvaguardas anti-compresión (`> 20%` pérdida) en `oral_polish` y `scene_segmentation`, con tests en `tests/test_stage_script.py`.
- [x] Agregar proveedor TTS 100% local `KokoroTTSProvider` basado en `kokoro-onnx` + `soundfile` (`assets/tts/` en `.gitignore`, descarga/caché automática de `kokoro-v1.0.onnx` y `voices-v1.0.bin` en `assets/tts/kokoro/`, mapeo de idioma `en` -> `en-us` / `es` -> `es`, chunking seguro, salida WAV 24 kHz mono `pcm_s16le` con duración exacta en ms y costo `0.0`), registrar `kokoro` en `TTSConfig` (`src/models.py`, `CONTRACTS.md`) y `build_tts_provider` (`src/providers/tts.py`, `src/stages/02_audio.py`), actualizar `channels/demo_en.yaml` (`am_michael`) y validación en `cli doctor`, con tests offline en `tests/test_tts.py` y `tests/test_contracts.py`.
- [x] Reforzar la instrucción de `thumbnail_hook` en `prompts/packaging_metadata.md` y agregar sanitización/recorte seguro a 2–4 palabras significativas (`sanitize_thumbnail_hook`) en `src/metadata_gen.py` para evitar fallos de validación con modelos locales, con tests en `tests/test_metadata.py`.
