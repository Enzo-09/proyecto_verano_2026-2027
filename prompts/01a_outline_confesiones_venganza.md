Diseña el plano en JSON de una confesión de venganza estilo Reddit para "{{channel_name}}" (modo: {{channel_mode}}) de {{target_minutes}} minutos (~{{target_wpm}} palabras por minuto) sobre: "{{topic}}".
Escribe todo en español latino neutro (idioma: {{language}}), con lenguaje cotidiano, como quien le cuenta su historia a un amigo. NO escribas todavía la narración.

TEMA BLINDADO: todos los bloques tratan sobre "{{topic}}", con los mismos personajes, la misma apuesta concreta y el mismo plan frío y legal.

1. PREMISA. Si el tema es amplio, elige uno de estos arquetipos; si ya trae un conflicto, usa el más parecido:
- `infidelidad_humillacion_retiro_apoyo`: infidelidad y humillación; el narrador retira su apoyo económico, legal o de vivienda.
- `padres_toxicos_hermano_dorado`: la familia intenta quedarse con la casa, herencia o ahorros del narrador.
- `padrastro_pareja_financio_reemplazado`: financió años de vida de alguien que lo humilla o reemplaza.
- `socio_jefe_familiar_robo_contratos`: un socio, jefe o familiar intenta robarle negocio, clientes o propiedad, y cae por los documentos.

2. ESTRUCTURA: EXACTAMENTE 6 bloques. Cada hecho ocurre en UN solo bloque y ninguno adelanta al siguiente:
- **Bloque 1 — Apertura (0:00–0:20, 200 palabras, `hook_paradox`):** in medias res. Pregunta AITA sobre la traición y el detonante. En `beats` NO van la venganza, el desenlace ni cómo está hoy el narrador. `working_topic` se muestra en la tarjeta, no se lee.
- **Bloque 2 — Acto 1 (500 palabras, `setting_scene`):** edad, profesión, vínculo, años de sacrificio, propiedad o dinero en juego y 2 escenas cotidianas que generen empatía ANTES de la traición.
- **Bloque 3 — Acto 2 (900 palabras, `rising_detail`):** escalada en 3 discusiones cara a cara o por llamada, cada una peor que la anterior y con lugar propio. Cada `beat` dice quién habla con quién y qué se reclaman. Planta 2 pistas en `foreshadowing_clues`.
- **Bloque 4 — Acto 3 (700 palabras, `turning_point`):** encuentra la prueba irrefutable y prepara en silencio el golpe legal, financiero o social con las 2 pistas. Una confrontación en la que calla lo que sabe. Termina ANTES de ejecutar.
- **Bloque 5 — Acto 4 (700 palabras, `aftermath`):** ejecuta el plan y el antagonista reacciona; luego `"Actualización:"` (semanas después, primera consecuencia e intento de manipulación) y `"Segunda actualización, tres meses después:"` (consecuencia final, arrepentimiento tardío y rechazo sereno). Es el ÚNICO bloque con ejecución, desenlace y actualizaciones: sus `beats` incluyen las tres partes.
- **Bloque 6 — `narrator_outro` (200 palabras, `reflection_outro`):** comentario irónico breve, pregunta al público y pedido de suscripción. Sin hechos nuevos.
- En `do_not_reveal_yet` de los bloques 1 a 4 escribe 1 o 2 hechos concretos de bloques posteriores que ese bloque no puede adelantar.

3. REGLAS:
- **PERSONAJES:** nombres hispanos naturales y variados, cada uno con UN solo vínculo que no cambia. Si hay amante o cómplice, tiene nombre propio y no es un familiar salvo que esa sea la traición. La empresa empleadora nunca es cliente. Prohibidos "Juan", "Consultoría JR", "Empresa X" y nombres de novela de IA ("Elena Vásquez", "Vance", "Elías", "Kael", "Aria").
- **`timeline` ESTRICTA:** secuencia paso a paso que solo avanza; cada bloque tiene su `time_anchor`. No mezcles "martes pasado", "anoche" y "al día siguiente" en orden roto.
- **LÍNEA CAUSAL:** deja claro quién posee, paga, firma, envía o recibe cada documento, con montos que no cambian.
- **PRESENTE COTIDIANO:** pruebas reales (WhatsApp, transferencias, recibos, escrituras, contratos). Sin años ni datos históricos. Usa "computadora", "auto", "celular", "departamento"; nunca "ordenador", "coche" ni "móvil".
- **SIN PROSA DE NOVELA** ("ácido corrosivo en mi estómago", "testigo mudo"), clima, olores ni paisajes, emojis, paréntesis, barras ni Markdown.

ESQUEMA JSON (OUTLINE CONTEMPORÁNEO DE 6 BLOQUES CON TIMELINE ESTRICTA):
{
  "working_topic": "string (título gancho concreto del caso)",
  "premise_archetype": "infidelidad_humillacion_retiro_apoyo | padres_toxicos_hermano_dorado | padrastro_pareja_financio_reemplazado | socio_jefe_familiar_robo_contratos",
  "setting": "string (entorno cotidiano específico, solo los lugares donde ocurre el conflicto)",
  "core_angle": "string (1 oración con la humillación/traición concreta y el golpe frío legal/financiero)",
  "characters": ["<nombre> (narrador o narradora, edad, profesión)", "<nombre> (antagonista, vínculo con quien narra, edad)", "<nombre> (amante, cómplice, familiar o abogada, si aparece)"],
  "relationship": "string (vínculo exacto entre el narrador y el antagonista principal)",
  "conflict": "string (rubro, montos concretos, propiedad o contrato en disputa dejando claro quién es titular o pagador)",
  "timeline": [
    "Día 1 (sábado por la noche): evento disparador exacto...",
    "Día 2 (domingo por la mañana): consecuencia inmediata...",
    "Semana 2 (miércoles): escalada y prueba documental...",
    "Semana 3 (viernes): preparación del golpe frío con abogado/documentos...",
    "Semana 4 (lunes): ejecución del golpe y reacción del antagonista...",
    "Actualización 1 (3 semanas después): caída inicial e intentos de manipulación...",
    "Actualización final (4 meses después): desenlace definitivo y cierre..."
  ],
  "relative_timeline": ["Día 1 (sábado por la noche): ...", "Actualización 1 (3 semanas después): ...", "Actualización final (4 meses después): ..."],
  "modern_props": ["escritura de propiedad", "estado de cuenta bancario", "audios de WhatsApp", "contrato firmado"],
  "visual_anchors": [
    "6 a 8 escenas visuales contemporáneas realistas (departamento de noche, mesa familiar, pantalla de celular con mensajes, escritorio con contratos, carpeta legal, pasillo silencioso)"
  ],
  "blocks": [
    {
      "block_index": 1,
      "title": "string (título tenso y directo del bloque)",
      "target_words": 200,
      "purpose": "hook_paradox | setting_scene | rising_detail | turning_point | aftermath | reflection_outro",
      "time_anchor": "Día 1 — sábado por la noche",
      "beats": ["escena o diálogo concreto 1", "escena concreta 2", "escena concreta 3"],
      "exclusive_facts": ["monto, documento, cláusula o prueba exclusiva de este bloque"],
      "foreshadowing_clues": ["pista concreta plantada o cobrada en este bloque"],
      "do_not_reveal_yet": ["giros o consecuencias reservados para bloques posteriores"]
    }
  ]
}
