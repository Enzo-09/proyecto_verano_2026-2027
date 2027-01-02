# Auditoría: Confesiones de Venganza (`confesiones_venganza_es`)

Fecha: 2027-01-01. Modo solo lectura: el único archivo creado es este.

**Alcance y límites**

- Se revisaron la config, los schemas, los prompts, el código de las 4 etapas, los tests y las 5 corridas del canal que hay en `runs/`.
- Las mediciones de audio y los renders de prueba (tarjeta inicial, separador y miniaturas) se hicieron en una carpeta temporal, fuera del repo.
- No se vieron videos de @Dastories ni de @tkstories3968. La comparación usa el objetivo de estilo que describiste y lo que dicen los prompts del repo.
- El código del 31/12 y el 1/1 todavía no produjo ningún video final de este canal. La tarjeta clara, `dastories_clean` y las miniaturas nuevas solo se pudieron evaluar en renders aislados.

---

## 1. Resumen ejecutivo

### Qué funciona bien

- **Fondos:** 3 clips de gameplay limpios, 1080p60, de 20 a 31 minutos. Reemplazaron las placas casi negras de las corridas del 30/12.
- **Sonoridad general:** el máster queda en torno a -16,5/-16,8 LUFS, con picos por debajo de -1 dBTP.
- **Subtítulos:** tamaño y posición legibles, con 4 o 5 palabras por cue.
- **Base técnica:** validación estricta de config, checkpoints por etapa y comandos FFmpeg logueados. Pasaron los 94 tests de las suites de confesiones y de configuración de canales que ejecuté.
- **Estructura narrativa pedida:** apertura, 4 actos y 2 actualizaciones es un buen esqueleto para el género.

### Qué está roto o a medio cablear

| # | Problema | Evidencia |
| --- | --- | --- |
| 1 | Pausas muertas de ~1,3 s entre oraciones, aunque la config pide 250 ms | `20261231_005`: 271 pausas de más de 1,2 s; 366 s de silencio en 19:32 |
| 2 | El separador ACTUALIZACIÓN borra subtítulos de palabras narradas y el control de cobertura aborta el job | `20261231_005`, error `SUBTITLE_CONSECUTIVE_SKIP` |
| 3 | La reparación automática mete actualizaciones en escenas que no corresponden | `20261231_005`: la escena 1 cuenta el final de la historia |
| 4 | El copy de miniatura de 9–15 palabras que pide el prompt se recorta a 4 | `src/metadata_gen.py:155` |
| 5 | La voz secundaria para diálogos nunca se activa | Las etiquetas se borran antes de guardar `02_script.json` |
| 6 | La música es prácticamente inaudible | Unos 33 dB por debajo de la voz en `20261231_005` |

### Brecha principal frente al estilo @Dastories

**La brecha principal es el guion, no el render.** La config dice `llm.provider: openai` con `model: null`, así que manda `.env`: `qwen2.5:7b` para outline y QA, y `gemma3:12b` para la prosa, ambos en Ollama local. Con esos modelos la última historia sale con contradicciones, poco diálogo y el desenlace repetido. Las capas de reparación agregan texto, pero no arreglan la trama, y a veces la empeoran.

La segunda brecha es el ritmo: casi un tercio del último audio es silencio.

---

## 2. Diagnóstico por etapa

### 2.1 Config y schema

Archivos: `channels/confesiones_venganza_es.yaml`, `src/models.py`, `CONTRACTS.md`.

**Estado actual:** el YAML valida y casi todos los campos específicos del canal llegan al código.

| Campo | Situación |
| --- | --- |
| `script.min_dialogue_ratio: 0.22` | No se exige. `src/script_guards.py` (~6504) limita el error global a `min(0.06, …)` y el aviso a `min(0.10, …)`. Por escena, con una sola cita ya es solo un aviso |
| `script.max_scenes: 6` | No se garantiza: `20261231_005` salió con 7 escenas |
| `script.wpm: 144` y `target_duration_sec: 1320` | Calibrados con las pausas largas incluidas. Hay que recalcularlos al corregir el audio |
| `llm.provider: openai`, `model: null` | Engañoso: el modelo real sale de `.env`. El schema ya admite `prose_model` y `structured_model` por canal, sin usar |
| `audio.dialogue_voice_shift`, `audio.secondary_voice` | Sin efecto real (ver 2.3) |
| `audio.music_style_hint` | Solo aparece en `src/web/api.py`; ninguna etapa lo usa |
| `visual.rotation_clip_count`, `crossfade_sec`, `doc_segment_*` | No influyen en la rama de gameplay. `render_confesiones_gameplay_video` no los recibe |
| Comentarios del YAML | Desactualizados: hablan de 1.02x, +8 % y pausas de 220–320 ms; los valores son 1.05 y 250 ms |

**Límites del schema para el estilo buscado:**

- `LLMConfig` no tiene endpoint por canal. `LLM_BASE_URL` es global, así que usar un modelo externo solo acá requiere un cambio.
- No hay presupuesto de palabras por bloque, ni límites configurables de copy de miniatura.
- No hay punto de inicio variable para el gameplay.
- `channel_handle` de la tarjeta está fijo en `src/visual_scenes.py:9400` como `@ConfesionesDeVenganza`. No usa `expected_youtube_handle`, que es `@Confesiones-de-Venganza-Reddit`.

### 2.2 Guion y QA

Archivos: `prompts/01*_confesiones_venganza.md`, `src/stages/01_script.py`, `src/script_guards.py`.

**Lo que produjeron las 5 corridas** (diálogo medido como palabras entre comillas dobles en `02_script.json`):

| Corrida | Escenas | Palabras | Diálogo | Resultado |
| --- | --- | --- | --- | --- |
| `20261230_004` | 10 | 2.071 | 1,5 % | No pasó de audio |
| `20261230_010` | 10 | 2.134 | 0,2 % | Video |
| `20261230_014` | 7 | 2.105 | 1,3 % | Video, tras fallos de subtítulos |
| `20261231_001` | 6 | 2.935 | 3,7 % | Video, con QA visual en FAIL por sonoridad |
| `20261231_005` | 7 | 2.913 | 6,9 % (9,4 % según el QA, que cuenta también rayas) | No pasó de subtítulos |

Las tres primeras usaban una config anterior, con objetivo de 1.950–2.150 palabras.

**Qué falla en el guion de `20261231_005`, que pasó el QA sin errores:**

- **Final revelado en la escena 1:** incluye "Actualización" y "Segunda actualización, tres meses después", con la renuncia al departamento.
- **Desenlace repetido:** la renuncia de Valeria al departamento se cuenta en las escenas 1, 3, 4, 6 y 7.
- **Personaje contradictorio:** Sebastián es el amante en la escena 1 y el hermano del narrador en la 7.
- **Montos contradictorios:** 36.000 dólares en la escena 6 y 35.000 en la 7.
- **Artefactos leídos en voz alta:** "Máquina de escribir: Sebas: ¿En serio? Yo: Sí." y "—Martín: —¿Cómo puedes hablarme así?".
- **Español no neutro:** "quilombo", "mis viejos", "te enfadas", "me iban a echar la bronca".

**Causas encontradas en el código:**

1. **La reparación contamina otras escenas.** `prompts/01m_repair_scene_qa_confesiones_venganza.md` incluye siempre el esqueleto de las 2 actualizaciones, aunque el fallo sea otro. La escena 1 se reparó por `truncated_block_ending` y la 4 por `confession_low_dialogue`; ambas volvieron con actualizaciones que no estaban en el borrador.
2. **El control de actualizaciones no mira dónde están.** `detect_confession_missing_updates` (`src/script_guards.py:2168`) busca 2 marcadores en todo el guion. Dio por buenas las de las escenas 1 y 4.
3. **La compuerta de palabras ignora la estructura.** `evaluate_script_word_count_gate` (`src/stages/01_script.py:9152`) exige el mismo mínimo a todas las escenas (366 palabras en esa corrida). El gancho planificado en 200 terminó en 340 y el cierre, también de 200, en 552.
4. **Lo expandido no se vuelve a auditar con LLM.** El QA narrativo corre antes de la expansión. En `20261231_005` se agregaron unas 1.000 palabras después, revisadas solo por reglas.
5. **Un outline inválido sigue adelante.** `validate_confession_outline` falló las 2 veces (timeline vacía y luego 7 bloques) y el pipeline continuó.
6. **Se pierden diálogos.** `strip_literal_single_quotes` (`src/tts_text_normalizer.py:1021`) borra las comillas simples. Si el modelo escribe `'Necesito hablarte'`, queda como narración y además baja el ratio de diálogo.
7. **El QA por LLM es débil.** `qwen2.5:7b` aprobó ese guion con `"issues": []`.

**¿Las reglas ayudan?**

- **Ayudan:** años históricos, modismos de España, cortes a mitad de frase y nombres prohibidos.
- **Generan fricción:** exigir marcadores literales de actualización abortó un job. Cada reparación reescribe la escena entera y puede romper algo que ya estaba bien.
- **Dejan pasar lo importante:** las listas de clichés buscan frases exactas. "El aire se volvió denso", "cargada de veneno" y "ojos que parecían cuchillos" pasan. No hay control de trama repetida, parentescos ni montos.

**Contradicciones dentro de los prompts:**

- La apertura se define como "0:00–0:20" pero con 180–220 palabras, que son más de un minuto de voz.
- El cierre se define como "15–20 segundos" pero con 180–250 palabras.
- El esquema del outline propone la actualización final a los 4 meses; las reglas piden 3.
- El prompt de bloque permite `[ANTAGONISTA]`, pero el QA marca `[` como error.
- Los prompts de bloque rondan los 15.000 caracteres y repiten las mismas prohibiciones, demasiado para un modelo de 12B.

### 2.3 TTS y audio

Archivos: `src/audio_master.py`, `src/stages/02_audio.py`.

**Pausas muertas. Son dos causas que se suman:**

1. **Edge TTS ya trae silencio en cada fragmento:** unos 0,2 s al inicio y 0,86 s al final (medido en `title_intro.wav`). `_synthesize_segmented_scene` (`src/audio_master.py:906`) agrega los 250 ms encima sin recortar los bordes.
2. **El recorte deja pasar más de lo que dice.** `trim_dead_silences_wav` usa `stop_duration=1.05` y `stop_silence=0.35`, y en FFmpeg esos valores se suman. Un silencio sintético de 3 s quedó en 1,42 s, y el máximo real medido fue 1,419 s.

| Medición en `03_voice_clean.wav` | `20261231_001` | `20261231_005` |
| --- | --- | --- |
| Duración | 16:03 | 19:32 |
| Pausas de más de 0,7 s | 5 | 275 |
| Pausa máxima | 0,98 s | 1,42 s |

Es una regresión del cambio que introdujo el tope de 1,05 s. Simulando un recorte de 0,25/0,20, el mismo audio baja a 15:30 con una pausa máxima de 0,47 s.

**Otros puntos:**

- **Frases cortadas:** las oraciones de más de 110 caracteres se parten en cláusulas y cada una se sintetiza por separado. La entonación cae a mitad de frase. Esa corrida hizo 278 síntesis.
- **Música inaudible:** en las pausas, la música sola mide -49 dBFS y la voz -16 dBFS. `music_gain_db_under_voice: -25` se aplica sobre la pista y después el ducking la baja más.
- **Voz secundaria desconectada:** `sanitize_display_text` borra todo lo que esté entre corchetes, así que `[ANTAGONISTA]` nunca llega al TTS. Si llegara, usaría siempre `es-CO-SalomeNeural`, incluso para un antagonista varón.
- **Gancho duplicado:** se lee el título ("¿Soy el malo por enviar pruebas…?") y enseguida la escena 1 repite casi la misma pregunta. Además, `hook_end_sec` guarda el fin del título, no el de la pregunta como dice `CONTRACTS.md`.
- **Máster en 24 kHz mono:** alcanza para la voz, pero le quita brillo y espacio a la música.
- **Poca variedad musical:** 4 pistas; las 2 últimas corridas usaron `lukrembo_bread.mp3`.

### 2.4 Video y subtítulos

Archivos: `src/video_render.py`, `src/visual_scenes.py`, `src/subtitles.py`, `src/stages/03_video.py`.

**Fallo que bloquea hoy la corrida `20261231_005`:**

1. `02_audio.py` (~805) marca una escena como actualización si lo dice su **título de capítulo**, aunque la narración no lo diga.
2. Se suprimen los subtítulos durante los primeros 1,6 s de esa escena (`_build_subtitle_suppression_ranges`, `02_audio.py:150`).
3. En las escenas 5 y 6 eso borró "semana siguiente fue tensa" y "verdad es que esperaba un escándalo aún".
4. `validate_subtitle_token_coverage` lo toma como salto y aborta. Reintentar no lo arregla.

La supresión tampoco hace falta: el cartel se dibuja arriba (14 % de la altura) y los subtítulos van abajo.

**El caso inverso también falla:** las actualizaciones dichas a mitad de una escena reciben efecto de sonido, pero no cartel, porque los tiempos se calculan solo al inicio de escena.

**Otras fricciones:**

- **Inicio desincronizado:** la alineación asigna las primeras palabras de la escena 1 al audio del título ("¿Soy" en 0 ms, cuando la escena empieza en 4.434 ms). El primer subtítulo visible arranca en "el malo por haberle mandado".
- **Fondos repetidos:** un clip alcanza para todo el video y siempre empieza en el segundo 0. Solo hay 3 comienzos posibles para todo el canal.
- **Selección no reproducible:** si no llega una semilla, usa `hash(episode_title)`, que cambia en cada proceso de Python (`src/video_render.py:1911`).
- **Tarjeta inicial:** buen contraste, pero con altura fija. Un título de 2 líneas deja la mitad vacía. Las "reacciones" son círculos con `! ? + * #` y el verificado es una letra "v".
- **Separador discreto:** un cartel chico arriba, sin cambio de fondo ni animación.
- **30 fps de salida** con fuentes de 60 fps; en parkour se nota.

### 2.5 Títulos y miniaturas

Archivos: `src/metadata_gen.py`, `src/thumbnails.py`, `templates/thumbnails/`, `prompts/es/04_package_metadata*_confesiones_venganza.md`.

**El copy de miniatura tiene cuatro reglas distintas:**

| Lugar | Límite |
| --- | --- |
| Prompt principal | 9–15 palabras |
| Prompt de reintento | 2–5 palabras |
| `CONFESIONES_MAX_HOOK_WORDS` (`metadata_gen.py:119`) | 5 palabras |
| `MAX_HOOK_WORDS` (`metadata_gen.py:155`), que recorta | 4 palabras |

El ejemplo del propio prompt, "ME DIVORCIÉ EN SECRETO… MIENTRAS ELLA CREÍA QUE YO SEGUÍA MANTENIÉNDOLA", sale como "ME DIVORCIÉ EN SECRETO". Cuando faltan opciones se completa con frases como "SIN EXPLICACIÓN".

Los textos largos tampoco entran bien. Con ese ejemplo completo, `dastories_high_contrast.html` y `template_split_drama.html` lo cortan con "…" y dejan restos de la línea siguiente. Solo `template_reddit_card.html` lo muestra entero.

**Resultados reales:**

- **Miniaturas:** "SOLTÓ LA COPA", "TRAICIÓN Y COLAPSO" y "SORPRESA LEGAL" no cuentan el conflicto. La de `20261230_014` mostraba "1975 · CIUDAD".
- **Títulos:** "Juan, la traición" o "7 AÑOS DE SACRIFICIO CUANDO MI ESPOSA ME HUMILLÓ: ¿Qué harías si supieras que tu marido te estafa?", que mezcla quién cuenta la historia.
- **Fondo:** gameplay oscurecido y desenfocado. Es legible, pero no transmite emoción; no hay caras, objetos ni pruebas.

El prompt de títulos ya se reescribió, pero todavía no se probó en una corrida real. Los temas que cargás como `custom_topic` suelen ser mejores que el título que termina generando el modelo.

El crédito "Orbital - No Copyright Gameplay" está fijo en `metadata_gen.py:3502`, sin importar qué clip se usó.

### 2.6 Dónde falla más el pipeline

| Etapa | Corridas afectadas | Motivo |
| --- | --- | --- |
| Guion | `004`, `001`, `005` | Años históricos, personajes no declarados, falta de diálogo, falta de actualizaciones |
| Subtítulos | `014`, `005` | Huecos y solapamientos; supresión por el cartel |
| Audio | `004` | QA previo al TTS, checkpoint desactualizado y texto sin fragmentos válidos |

`video_metrics` tiene 0 filas: todavía no hay datos de CTR ni de retención para decidir con números.

---

## 3. Hoja de ruta priorizada

### Prioridad 1: arreglos críticos y quick wins

**1.1 Pausas reales de 250/500 ms**
- **Qué:** recortar el silencio de los bordes de cada fragmento de TTS antes de sumar la pausa, y corregir el tope de silencio teniendo en cuenta que los dos parámetros se suman.
- **Archivos:** `src/audio_master.py`, `src/stages/02_audio.py`, tests.
- **Por qué:** es la mejora de ritmo más grande y elimina unos 4 minutos de aire muerto.
- **Riesgo:** `trim_dead_silences_wav` también la usa `relatos_nocturnos` y la síntesis segmentada la comparten otros canales. Hay que limitarlo al perfil `audiobook`. Los videos quedarán más cortos.

**1.2 El cartel de ACTUALIZACIÓN no debe borrar subtítulos**
- **Qué:** quitar la supresión en esos rangos y mostrar el cartel solo donde la narración dice "Actualización", también a mitad de escena.
- **Archivos:** `src/stages/02_audio.py`, `src/stages/03_video.py`, tests.
- **Por qué:** desbloquea la corrida actual y marca las actualizaciones donde ocurren.
- **Riesgo:** bajo; solo este canal genera `update_timestamps`.

**1.3 Actualizaciones solo en el Acto 4**
- **Qué:** incluir el esqueleto de actualizaciones en la reparación solo si ese es el fallo, y marcar error si aparecen antes de las 2 últimas escenas.
- **Archivos:** `prompts/01m_repair_scene_qa_confesiones_venganza.md`, `src/stages/01_script.py`, `src/script_guards.py`, tests.
- **Por qué:** evita contar el final en el primer minuto.
- **Riesgo:** puede aumentar los fallos de guion con los modelos actuales. Conviene borrar el párrafo sobrante antes que reescribir la escena.

**1.4 Una sola regla para el copy de miniatura**
- **Qué:** fijar 4–8 palabras en los dos prompts, el validador y el recorte.
- **Archivos:** `src/metadata_gen.py`, los dos prompts `04_package_metadata*_confesiones_venganza.md`, tests.
- **Por qué:** permite una idea completa y legible en el celular.
- **Riesgo:** `MAX_HOOK_WORDS` es global. El límite debe depender del canal.

**1.5 Un solo gancho al inicio**
- **Qué:** si la escena 1 abre con la pregunta, no leer antes el título. La tarjeta acompaña la pregunta y `hook_end_sec` marca su final real.
- **Archivos:** `src/stages/02_audio.py`, `src/subtitles.py`, tests.
- **Por qué:** los primeros 10 segundos avanzan en vez de repetirse, y mejora la sincronía inicial.
- **Riesgo:** medio; toca la alineación de los primeros subtítulos.

**1.6 Música audible**
- **Qué:** probar `music_gain_db_under_voice` entre -18 y -14 y elegir de oído.
- **Archivos:** `channels/confesiones_venganza_es.yaml`. Hay tests que fijan valores de este YAML.
- **Por qué:** hoy la música casi no existe.
- **Riesgo:** si se sube de más, tapa consonantes. No afecta a otros canales.

**1.7 Conservar los diálogos entre comillas simples**
- **Qué:** en español, convertir las citas de 3 o más palabras a comillas dobles en lugar de borrarlas.
- **Archivos:** `src/tts_text_normalizer.py`, tests.
- **Por qué:** recupera diálogo ya escrito y hace comprensibles los mensajes.
- **Riesgo:** la función es compartida; hay que limitarla por idioma para no tocar apóstrofes en inglés.

### Prioridad 2: mejoras estructurales

**2.1 Mejor modelo para la prosa (la de mayor impacto en la historia)**
- **Qué:** comparar el mismo tema con el modelo actual y con uno más capaz usando `llm.prose_model`. Si conviene, agregar endpoint por canal.
- **Archivos:** YAML del canal; para el endpoint, `src/models.py`, `CONTRACTS.md` y `src/providers/llm.py`.
- **Por qué:** ataca la causa de las contradicciones, el poco diálogo y el español mezclado.
- **Riesgo:** costo por video y envío de los guiones a un tercero. Referencia: la última corrida usó unos 96.000 tokens de entrada y 19.000 de salida.

**2.2 Presupuesto de palabras por bloque**
- **Qué:** que la compuerta use `block.target_words` y expanda solo los actos 2 y 3.
- **Archivos:** `src/stages/01_script.py`, tests.
- **Por qué:** gancho corto, conflicto largo, cierre breve.
- **Riesgo:** función compartida; activarlo solo para este modo.

**2.3 Prompts más cortos y sin contradicciones**
- **Qué:** corregir duraciones y palabras, dejar cada prohibición en un solo lugar y agregar 1 o 2 ejemplos de diálogo bien escrito.
- **Archivos:** `prompts/01a`, `01b`, `01i`, `01m` de confesiones y `prompts/es/oral_style_directive_confesiones_venganza.md`.
- **Por qué:** los modelos siguen mejor un ejemplo que una lista larga de prohibiciones.
- **Riesgo:** invalida checkpoints de guion existentes. No afecta a otros canales.

**2.4 Control de trama al final**
- **Qué:** frenar si el outline no es válido y auditar el guion ya expandido: parentescos, montos y desenlace contado una sola vez. Detectar etiquetas de chat como "Máquina de escribir:".
- **Archivos:** `src/stages/01_script.py`, `src/script_guards.py`, `prompts/01c_script_qa_confesiones_venganza.md`.
- **Por qué:** es lo que hoy rompe la credibilidad y nadie detecta.
- **Riesgo:** más fallos visibles y más tiempo por corrida. Con el modelo actual el auditor no es confiable, así que depende de 2.1.

**2.5 Umbral de diálogo real**
- **Qué:** hacer que `min_dialogue_ratio` signifique lo que dice y subirlo por pasos: 12 %, luego 18 %, luego 22 %.
- **Archivos:** `src/script_guards.py`, YAML, tests.
- **Por qué:** el diálogo es central en el formato.
- **Riesgo:** exigir 22 % hoy haría fallar las 5 corridas. Hacerlo después de 2.1.

**2.6 Fondos variados**
- **Qué:** empezar cada video en un punto distinto del clip, con semilla fija por `job_id`, cambiar de clip en cada actualización y probar 60 fps.
- **Archivos:** `src/video_render.py`, `src/stages/03_video.py`, YAML.
- **Por qué:** evita que todos los videos empiecen igual.
- **Riesgo:** 60 fps aumenta el tiempo de render y el peso; `20261231_001` ya pesó cerca de 1,3 GB a 30 fps.

**2.7 Tarjeta y separador**
- **Qué:** altura según el título, íconos reales, handle tomado de la config y un separador más grande con entrada animada.
- **Archivos:** `src/visual_scenes.py`, `src/video_render.py`.
- **Por qué:** mejora la primera impresión y marca mejor los giros.
- **Riesgo:** bajo; son funciones exclusivas del canal.

### Prioridad 3: experimentos y pulido

| Mejora | Archivos | Por qué acerca al estilo | Riesgo |
| --- | --- | --- | --- |
| Segunda voz solo en réplicas clave, según el género del personaje; si no convence, quitar los campos | `src/tts_text_normalizer.py`, `src/audio_master.py`, YAML | Da vida a los diálogos | Puede sonar artificial; el sanitizador es compartido |
| No partir oraciones largas en cláusulas | `src/audio_master.py` | Entonación más natural | Bajo si se limita a `audiobook` |
| Miniaturas con objeto o emoción: celular con chat, anillo, contrato | `src/thumbnails.py`, plantillas | Más contraste emocional | Costo si se usan imágenes generadas |
| Cargar métricas y comparar títulos | `src/analytics.py` | Decidir con CTR y retención reales | Ninguno en el render |
| Máster a 48 kHz estéreo | `src/audio_master.py`, `src/providers/tts.py` | Música con más cuerpo | Constantes globales; afecta a todos |
| Más pistas y créditos asociados a cada clip | `assets/`, `src/metadata_gen.py` | Menos repetición | Verificar licencias |
| Limpiar campos sin uso y comentarios viejos | YAML, `src/models.py`, `CONTRACTS.md` | Config confiable | El schema es compartido y rechaza campos desconocidos |

---

## 4. Próximo paso recomendado

**Bloque 1: que el audio respire bien y el video termine.** Incluye 1.1, 1.2 y 1.3.

Son cambios acotados, atacan fallos demostrados y no dependen de elegir otro modelo.

**Cómo se valida:**

1. Tests nuevos: fragmentos con silencio en los bordes, título "Actualización" sin marcador en la narración y marcador de actualización en la escena 1.
2. Regenerar audio y subtítulos de `20261231_005` sin tocar su guion. Sirve para medir, no para publicar.
3. Criterios de aceptación:
   - Ninguna pausa de más de 0,7 s, salvo las de actualización.
   - Duración cercana a 15:30.
   - Subtítulos sin `SUBTITLE_CONSECUTIVE_SKIP`.
4. Generar un guion nuevo y comprobar que no haya actualizaciones antes del Acto 4.
5. Correr los tests de `relatos_nocturnos` y `sleep_history` para confirmar que no cambiaron.

**Después:** la prueba comparativa de modelo (2.1), porque define cuánto conviene invertir en más reglas de QA.
