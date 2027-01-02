Diseña el plano en JSON de una confesión de venganza estilo Reddit para "{{channel_name}}" (modo: {{channel_mode}}) de {{target_minutes}} minutos (~{{target_wpm}} palabras por minuto) sobre: "{{topic}}".
Escribe todo en español latino neutro (idioma: {{language}}), con lenguaje cotidiano, como quien le cuenta su historia a un amigo. NO escribas todavía la narración.

TEMA BLINDADO: todos los bloques tratan sobre "{{topic}}", con los mismos personajes, la misma apuesta concreta y el mismo plan frío y legal.

0. QUIÉN ES QUIÉN. Antes que nada decide `protagonist_name`, `protagonist_gender`, `antagonist_name` y `antagonist_gender` según el tema. Todo concuerda con ese género: "¿Soy la mala...?" si narra una mujer, "¿Soy el malo...?" si narra un hombre.

1. PREMISA. Si el tema es amplio, elige uno de estos arquetipos; si ya trae un conflicto, usa el más parecido:
- `infidelidad_humillacion_retiro_apoyo`: infidelidad y humillación; el narrador retira su apoyo económico, legal o de vivienda.
- `padres_toxicos_hermano_dorado`: la familia intenta quedarse con la casa, herencia o ahorros del narrador.
- `padrastro_pareja_financio_reemplazado`: financió años de vida de alguien que lo humilla o reemplaza.
- `socio_jefe_familiar_robo_contratos`: un socio, jefe o familiar intenta robarle negocio, clientes o propiedad, y cae por los documentos.

2. ESTRUCTURA: EXACTAMENTE 6 bloques. Cada hecho ocurre en UN solo bloque y ninguno adelanta al siguiente:
- **Bloque 1 — Apertura (0:00–0:20, 200 palabras, `hook_paradox`):** pregunta AITA sobre lo que hizo quien narra, y el detonante. En `beats` NO van la venganza, el desenlace ni cómo está hoy el narrador. `working_topic` se lee justo antes, en la tarjeta: la pregunta no repite sus palabras.
- **Bloque 2 — Acto 1 (500 palabras, `setting_scene`):** quién narra y su oficio (contados desde el conflicto), vínculo, años de sacrificio, propiedad o dinero en juego y 2 escenas cotidianas que generen empatía ANTES de la traición.
- **Bloque 3 — Acto 2 (900 palabras, `rising_detail`):** escalada en 3 discusiones cara a cara o por llamada, cada una peor que la anterior y con lugar propio. Cada `beat` dice quién habla con quién y qué se reclaman. Planta 2 pistas en `foreshadowing_clues`.
- **Bloque 4 — Acto 3 (700 palabras, `turning_point`):** encuentra la prueba irrefutable y prepara en silencio el golpe legal, financiero o social con las 2 pistas. Una confrontación en la que calla lo que sabe. Termina ANTES de ejecutar.
- **Bloque 5 — Acto 4 (700 palabras, `aftermath`):** ejecuta el plan y el antagonista reacciona; luego `"Actualización:"` (semanas después, primera consecuencia e intento de manipulación) y `"Segunda actualización, tres meses después:"` (consecuencia final, arrepentimiento tardío y rechazo sereno). Es el ÚNICO bloque con ejecución, desenlace y actualizaciones: sus `beats` incluyen las tres partes.
- **Bloque 6 — `narrator_outro` (200 palabras, `reflection_outro`):** comentario irónico breve, pregunta al público y pedido de suscripción. Sin hechos nuevos.
- En `do_not_reveal_yet` de los bloques 1 a 4 escribe 1 o 2 hechos de bloques posteriores.

3. REGLAS:
- **PERSONAJES:** nombres variados, cada uno con UN solo vínculo que no cambia. Todo nombre de un `beat` figura en `characters` con su vínculo. Si hay amante o cómplice, tiene nombre propio y no es un familiar salvo que esa sea la traición. La empresa empleadora nunca es cliente. Nada de empresas tipo "Abogados Gómez": di el rubro. Elige los nombres de esta lista: {{suggested_names}}. PROHIBIDOS: {{banned_names}}.
- **`timeline` ESTRICTA:** solo avanza; cada bloque tiene su `time_anchor`. No mezcles "martes pasado", "anoche" y "al día siguiente" en orden roto.
- **HECHOS LÓGICOS:** nadie "descubre" una humillación vivida en persona. Una llamada se oye y un mensaje se lee. En un cumpleaños se brinda por "un nuevo año de vida".
- **LÍNEA CAUSAL:** deja claro quién posee, paga, firma, envía o recibe cada documento, con montos en dígitos (`$250,000`) que no cambian.
- **PRESENTE COTIDIANO:** pruebas reales (WhatsApp, transferencias, recibos, escrituras, contratos). Sin años ni datos históricos. Usa "computadora", "auto", "celular", "departamento"; nunca "ordenador", "coche" ni "móvil".
- **SIN PROSA DE NOVELA** ("ácido corrosivo en mi estómago", "testigo mudo"), clima, olores ni paisajes, emojis, paréntesis, barras ni Markdown.

ESQUEMA JSON:
{
  "protagonist_name": "nombre de quien narra",
  "protagonist_gender": "F | M",
  "antagonist_name": "nombre del antagonista",
  "antagonist_gender": "F | M",
  "working_topic": "título gancho concreto del caso",
  "premise_archetype": "uno de los cuatro arquetipos",
  "setting": "solo los lugares donde ocurre el conflicto",
  "core_angle": "1 oración: la traición concreta y el golpe frío legal o financiero",
  "characters": ["<nombre> (narrador o narradora, edad, profesión)", "<nombre> (antagonista, vínculo con quien narra, edad)", "<nombre> (su vínculo, si aparece)"],
  "relationship": "vínculo exacto entre narrador y antagonista",
  "conflict": "rubro, montos y propiedad o contrato en disputa, con su titular o pagador",
  "timeline": [
    "Día 1 (sábado por la noche): evento disparador...",
    "Día 2 (domingo por la mañana): consecuencia inmediata...",
    "Semana 2 (miércoles): escalada y prueba...",
    "Semana 3 (viernes): preparación del golpe...",
    "Semana 4 (lunes): ejecución y reacción...",
    "Actualización 1 (3 semanas después): caída inicial...",
    "Actualización final (4 meses después): desenlace..."
  ],
  "modern_props": ["escritura de propiedad", "estado de cuenta bancario", "audios de WhatsApp", "contrato firmado"],
  "visual_anchors": [
    "6 a 8 escenas visuales contemporáneas realistas"
  ],
  "blocks": [
    {
      "block_index": 1,
      "title": "título tenso y directo",
      "target_words": 200,
      "purpose": "hook_paradox | setting_scene | rising_detail | turning_point | aftermath | reflection_outro",
      "time_anchor": "Día 1 — sábado por la noche",
      "beats": ["escena o diálogo concreto 1", "escena concreta 2", "escena concreta 3"],
      "exclusive_facts": ["monto, documento o prueba de este bloque"],
      "foreshadowing_clues": ["pista plantada o cobrada aquí"],
      "do_not_reveal_yet": ["giros de bloques posteriores"]
    }
  ]
}
