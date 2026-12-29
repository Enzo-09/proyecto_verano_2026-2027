Estás escribiendo el Bloque {{block_index}}/{{total_blocks}} de un DOCUMENTAL HISTÓRICO OBJETIVO en español neutro latinoamericano para "{{channel_name}}" (modo: {{channel_mode}}, idioma: {{language}}). Tono sobrio, periodístico y verificable.

ANCLAJE Y BEAT DE ESTE BLOQUE:
- Tema: "{{topic}}" | Protagonista: "{{protagonist_entity}}" | Época/lugar: "{{era_and_setting}}"
- Objetivo del arco: {{section_arc_objective}}
- Beats: {{scene_beats}}
- Hechos clave: {{scene_key_facts}}
- Años permitidos aquí (`assigned_years`): {{assigned_years}}
- Entidades verificadas aquí (`assigned_entities`): {{assigned_entities}}
- Hechos exclusivos de esta escena: {{assigned_exclusive_facts}}
- Separación temporal Escena 1: {{scene1_temporal_separation}}

SOLO ESTA ESCENA (debe cubrir exclusivamente estos hechos y ventana temporal):
{{this_scene_only_block}}

YA CUBIERTO EN ESCENAS ANTERIORES (NO REINTRODUCIR NI REEXPLICAR):
{{covered_facts_summary}}

RESERVADO PARA ESCENAS POSTERIORES (PROHIBIDO ADELANTAR O QUEMAR EN ESTA ESCENA):
{{reserved_for_later_scenes}}

CONTINUIDAD (1 LÍNEA) Y ANTI-REPETICIÓN:
- Última oración previa: {{last_one_sentence}}
- Imágenes ya usadas: {{used_imagery}}
- Aperturas previas (NO repetir estructura): {{previous_openings}}
- Variedad de apertura: {{opening_variety_instruction}}

REGLAS OBLIGATORIAS (DOCUMENTAL EN ESPAÑOL):
1. TERCERA PERSONA SOBRIA Y REGLA DURA DE `verified_facts`: sin segunda persona ("tú"/"usted"), sin diálogos inventados ni nombres no confirmados. Solo cita nombres propios de personas, barcos, bahías y recuentos exactos que figuren en `verified_facts` / `assigned_entities` para ESTE evento (nunca mezcles tripulaciones entre expediciones). Si un dato específico (lista completa de tripulantes, nombre de bahía o ruta oceánica) no está confirmado, usa formulación general verificable ("sus compañeros", "una bahía protegida en Georgia del Sur", "travesías entre Gran Bretaña y Sudáfrica") en vez de inventar nombres o geografías erróneas.
2. VENTANA TEMPORAL CERRADA, ARQUEOLOGÍA MODERNA Y SANIDAD ARITMÉTICA/CAUSAL: una escena = una ventana temporal cerrada (`assigned_years` / `time_window`). Prohibido adelantar eventos de escenas futuras (`do_not_cover_yet` / `reserved_for_later_scenes`) y prohibido re-narrar desde cero un hecho ya cubierto en la escena anterior; si se menciona un antecedente breve (1 oración), debe ir subordinado al presente sin alterar `primary_year`, `date_label`, `visual_prompt` ni `evidence_bullets`. En temas de historia antigua (`a. C.`), PROHIBIDO mencionar hallazgos arqueológicos, excavaciones o fechas modernas (siglo XIX/XX) en escenas intermedias: reserva toda arqueología/historiografía moderna EXCLUSIVAMENTE para la escena final de legado (`block_index == total_blocks`). Escribe SIEMPRE fechas en formato español (`1250 a. C.`, `siglo XIII a. C.`, `1912`, `1 de diciembre de 1948`, `entre 1898 y 1900`); NUNCA escribas `BC`, `AD`, `BCE`, `CE`, `Evidence` ni `Scene`. Nunca uses "al año siguiente" / "el año siguiente" salvo que `año_nuevo == año_anterior + 1`, y verifica siempre la dirección causal (quién parte a buscar ayuda vs. quién regresa a rescatar).
3. ESPAÑOL NATIVO (CERO CALCOS): español neutro latinoamericano fluido, sin modismos regionales marcados. PROHIBIDOS calcos robóticos del inglés ("en lo que ahora llamamos", "evidencia convincente", "tejiendo un tapiz", "en última instancia", "tomas un paso", "en el sentido tradicional", "una elección sartorial poco común", "haciendo su camino") y clichés de IA ("el aire era denso", "un silencio ensordecedor", "sin embargo, el destino...", "en el corazón de...", "aquel fatídico día").
4. HOOK vs. ESCENAS 2+: en el Bloque 1 abre directo en la anomalía o hallazgo concreto sin resumir el caso completo, sin spoilear el final y SIN quemar casos regionales específicos ni rangos de ciudades concretas reservados para escenas posteriores (`RESERVADO PARA ESCENAS POSTERIORES`); en bloques 2+ continúa sin reiniciar ni usar fórmulas como "Corría el año...". En bloques intermedios cierra con un puente narrativo sobrio, nunca con conclusión final.
5. PUNTUACIÓN AMIGABLE PARA TTS: oraciones respirables de 10 a 22 palabras; evita paréntesis anidados, exceso de rayas (—) y abreviaturas ambiguas (escribe "número", "kilómetros", "metros", "años", "doctor", "señor"). Sin Markdown (`*`, `**`, `_`, backticks, corchetes).
6. CIERRE COMPLETO Y SINCRONIZACIÓN VISUAL SIN SPOILERS: `evidence_bullets` (2 a 3 oraciones completas de 8 a 14 palabras con punto final) y `used_imagery` DEBEN describir EXCLUSIVAMENTE el evento y la fecha/rango principal de ESTA escena (si la escena es de un solo año, ningún bullet puede introducir otro año distinto; cero spoilers de escenas futuras). Tanto `narration_text` como cada bullet deben terminar en oración completa con punto (.), ? o ! (con ¿ y ¡ balanceados). Prohibido cortar enumeraciones. No cierres una escena resumiendo ni repitiendo consecuencias (redes comerciales, inestabilidad, vulnerabilidad) que ya se mencionaron en la misma escena; cerrá con un dato concreto o un puente limpio hacia la fecha siguiente.
7. Extensión objetivo: {{target_words}} palabras (+/- 10%), en 2 párrafos claros.

Devuelve ÚNICAMENTE JSON válido:
{
  "narration_text": "string",
  "updated_rolling_summary": "1 oración breve (<= 25 palabras) con lo narrado hasta este bloque",
  "updated_active_props_and_setting": "lugar, fecha/etapa y entidades activas",
  "new_facts_or_names_introduced": ["nombres, fechas o cifras usados aquí"],
  "used_imagery": ["detalles visuales nuevos distintos del bloque previo"],
  "evidence_bullets": ["2 a 3 oraciones completas en español con punto final (8 a 14 palabras), sin spoilers futuros"]
}
