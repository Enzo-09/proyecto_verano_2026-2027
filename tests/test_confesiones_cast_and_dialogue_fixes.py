"""Tests unitarios para CastBible (limpieza de prefijos) y detector de diálogo directo en confesiones_venganza."""

from __future__ import annotations

from pathlib import Path

import pytest

from src.models import CastBible, Scene, ScriptDocument
from src.script_guards import (
    compute_direct_dialogue_ratio,
    compute_script_global_dialogue_stats,
    detect_cast_bible_violations,
    detect_confession_low_dialogue_ratio,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parent.parent
CHANNELS_DIR = REPO_ROOT / "channels"


def test_cast_bible_strips_spanish_sentence_and_title_prefixes_before_matching() -> None:
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="socio mayoritario silencioso y esposo",
        antagonist_name="Camila Paredes",
        antagonist_relation="esposa",
        supporting_characters=[
            "Sebastián Valenzuela (presidente del directorio)",
            "Lucía Navarro (abogada corporativa)",
        ],
        core_asset_or_conflict="Participación mayoritaria en la empresa donde ascendieron a Camila",
    )

    valid_text = (
        '"Soy Sebastián Valenzuela", dijo al entrar en la sala. '
        '"Hola Sebastián Valenzuela, gracias por venir", respondí tranquilo. '
        'Luego el Señor Sebastián Valenzuela y la Doctora Lucía Navarro mostraron el acta. '
        'Escucha Camila Paredes, el directorio ya votó.'
    )
    violations = detect_cast_bible_violations(valid_text, cast_bible)
    assert violations == [], f"No debería reportar falsos positivos con prefijos: {violations}"

    # Un personaje realmente no declarado SÍ debe detectarse (ya limpio del prefijo 'Soy')
    invalid_text = (
        '"Soy Rodrigo Méndez", anunció un desconocido que nunca estuvo en el reparto.'
    )
    inv_violations = detect_cast_bible_violations(invalid_text, cast_bible)
    assert ("undeclared_character_name", "Rodrigo Méndez") in inv_violations


def test_direct_dialogue_ratio_recognizes_all_four_spanish_quote_formats() -> None:
    # 1. Comillas rectas "..."
    r1, w1, q1 = compute_direct_dialogue_ratio('Ella me miró y dijo: "Ya estás muy por debajo de mi nivel."')
    assert q1 == 1 and w1 >= 7 and r1 > 0.5

    # 2. Comillas tipográficas “...”
    r2, w2, q2 = compute_direct_dialogue_ratio("Ella me miró y dijo: “Ya estás muy por debajo de mi nivel.”")
    assert q2 == 1 and w2 >= 7 and r2 > 0.5

    # 3. Comillas angulares «...»
    r3, w3, q3 = compute_direct_dialogue_ratio("Ella me miró y dijo: «Ya estás muy por debajo de mi nivel.»")
    assert q3 == 1 and w3 >= 7 and r3 > 0.5

    # 4. Rayas de diálogo —...
    r4, w4, q4 = compute_direct_dialogue_ratio("Ella me miró fría.\n—Ya estás muy por debajo de mi nivel.\nGuardé silencio.")
    assert q4 == 1 and w4 >= 7 and r4 > 0.4


def test_confession_low_dialogue_exempts_intro_and_closing_and_checks_central_scenes() -> None:
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="El brindis del ascenso",
            narration_text="Narración pura del gancho inicial sin comillas para abrir el contexto del conflicto.",
            visual_prompt="Party hall",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            chapter_title="Contexto y apuesta real",
            narration_text="Cinco años atrás invertí todos mis ahorros en el capital inicial de la firma.",
            visual_prompt="Office desk",
            mood="calm",
        ),
        Scene(
            scene_id=3,
            chapter_title="La discusión en la oficina",
            narration_text=(
                'Ella sonrió: "Ya estás muy por debajo de mi nivel." '
                'Yo respondí: "Mañana revisamos el acta del directorio." '
                'Ella insistió: "No tienes voz en esta empresa."'
            ),
            visual_prompt="Conference room",
            mood="tense",
        ),
        Scene(
            scene_id=4,
            chapter_title="El golpe frío en la junta",
            narration_text="Al día siguiente presenté la carpeta con las firmas y el directorio votó en silencio.",
            visual_prompt="Boardroom table",
            mood="tense",
        ),
        Scene(
            scene_id=5,
            chapter_title="Actualización final",
            narration_text='Dos semanas después me llamó llorando: "Por favor detén la auditoría interna ahora mismo."',
            visual_prompt="Phone call",
            mood="dramatic",
        ),
        Scene(
            scene_id=6,
            chapter_title="Cierre reflexivo",
            narration_text="Hoy aprendí que el respeto nunca se negocia y te pregunto qué habrías hecho en mi lugar.",
            visual_prompt="City skyline at dusk",
            mood="calm",
        ),
    ]

    findings = detect_confession_low_dialogue_ratio(scenes, min_dialogue_ratio=0.12, test_mode=False)
    flagged_ids = [sid for sid, _, _, _ in findings]
    # Escenas 1, 2 y 6 (cierre) quedan exentas; Escena 4 (central con 0 citas) sí se reporta
    assert 1 not in flagged_ids
    assert 2 not in flagged_ids
    assert 6 not in flagged_ids
    assert 4 in flagged_ids

    # Verificar que si el guion global cumple (>=10% y >=4 escenas con diálogo), una escena con >=1 cita baja se marca como warning
    cfg, _ = load_channel_config("confesiones_venganza_es", channels_dir=CHANNELS_DIR)
    rich_scenes = [
        Scene(
            scene_id=1,
            chapter_title="Gancho",
            narration_text='En la fiesta gritó: "Ya estás muy por debajo de mi nivel." Todos se rieron.',
            visual_prompt="Party",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            chapter_title="Contexto",
            narration_text='Recordé cuando mi abogado me dijo: "Firma esta escritura hoy mismo." Yo acepté.',
            visual_prompt="Office",
            mood="calm",
        ),
        Scene(
            scene_id=3,
            chapter_title="Escalada",
            narration_text=(
                'Ella dijo: "No pintas nada en mi ascenso." '
                'Respondí: "Mañana hablamos en el directorio." '
                'Ella rió: "Nadie te va a escuchar allí."'
            ),
            visual_prompt="Hallway",
            mood="tense",
        ),
        Scene(
            scene_id=4,
            chapter_title="La junta",
            narration_text=(
                "Al día siguiente me senté en la mesa principal con los documentos originales del fideicomiso, "
                "revisé cada cláusula frente a todos los directores y entregué las copias selladas por escribano "
                "mientras los socios verificaban la titularidad real de las acciones sin interrumpir la sesión "
                "durante varios minutos de silencio absoluto hasta que el presidente tomó la palabra. "
                'Dijo firme: "Él es nuestro socio mayoritario."'
            ),
            visual_prompt="Boardroom",
            mood="tense",
        ),
        Scene(
            scene_id=5,
            chapter_title="Actualización",
            narration_text='Actualización — tres semanas después. Me escribió: "Te pido perdón por todo."',
            visual_prompt="Phone",
            mood="calm",
        ),
        Scene(
            scene_id=6,
            chapter_title="Cierre reflexivo",
            narration_text="Hoy sigo adelante en paz y te pregunto qué hubieras hecho vos en mi lugar.",
            visual_prompt="Window",
            mood="calm",
        ),
    ]
    g_ratio, g_scenes, _ = compute_script_global_dialogue_stats(rich_scenes)
    assert g_ratio >= 0.10
    assert g_scenes >= 4

    doc = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa se rio de mí en su fiesta de ascenso",
        language="es",
        target_duration_sec=1320,
        scenes=rich_scenes,
    )
    qa = run_script_console_qa_gate(doc, channel_cfg=cfg, test_mode=False)
    low_dlg_errors = [f for f in qa.errors if f.category == "confession_low_dialogue"]
    assert low_dlg_errors == []


def test_cast_bible_ignores_non_human_institutions_places_and_offices() -> None:
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="propietario del inmueble",
        antagonist_name="Camila Paredes",
        antagonist_relation="esposa",
        supporting_characters=["Sebastián Valenzuela (abogado)"],
        core_asset_or_conflict="Titularidad de un departamento en disputa",
    )

    scene_text = (
        "El lunes temprano pasé por el Estudio Notarial para retirar la copia certificada. "
        "Al mediodía envié el expediente a Recursos Humanos y luego presenté la partida en el Registro Civil. "
        "También consulté en el Juzgado Comercial y en la Oficina Central del Banco Provincia junto a Sebastián Valenzuela."
    )
    violations = detect_cast_bible_violations(scene_text, cast_bible)
    assert violations == [], f"Instituciones/lugares no deben disparar undeclared_character_name: {violations}"

    # Verificar que un personaje humano no declarado SÍ sigue siendo detectado
    with_intruder = scene_text + " En la puerta me crucé con Esteban Morán."
    intruder_violations = detect_cast_bible_violations(with_intruder, cast_bible)
    assert ("undeclared_character_name", "Esteban Morán") in intruder_violations


def test_confession_low_dialogue_passes_when_global_ratio_ok_and_scenes_4_5_have_quotes() -> None:
    from src.script_guards import enforce_script_qa_gate

    cfg, _ = load_channel_config("confesiones_venganza_es", channels_dir=CHANNELS_DIR)
    # El guion de ejemplo tiene ~13% de diálogo: cumple un canal configurado en 12%.
    cfg = cfg.model_copy(update={"script": cfg.script.model_copy(update={"min_dialogue_ratio": 0.12})})

    # Escena 4: ~9.0% de diálogo con 5 citas cortas (15 palabras en citas sobre ~166 palabras totales)
    scene4_filler = (
        "Aquella mañana crucé la puerta del estudio con la carpeta azul bajo el brazo y revisé cada folio "
        "sellado sobre la mesa principal mientras los presentes guardaban silencio esperando la lectura oficial "
        "del escribano que verificaba los anexos financieros y las transferencias realizadas durante los últimos "
        "meses sin interrupción alguna en el salón amplio iluminado por los ventanales del piso superior. "
        "Miré las copias firmadas con serenidad absoluta, ordené los comprobantes bancarios por fecha exacta "
        "y dejé el contrato original junto al acta societaria para que cada integrante pudiera confirmar los montos "
        "transferidos desde mi cuenta personal hacia la sociedad comercial sin que quedara margen de duda posible "
        "sobre el origen legítimo del capital invertido desde el primer día de operaciones. "
        "Nadie levantó la mirada cuando el escribano cerró el libro foliado y deslizó la resolución definitiva "
        "hacia el centro de la mesa de vidrio."
    )
    scene4_text = (
        f'{scene4_filler} '
        'Ella susurró: "Por favor basta." '
        'Respondí: "Leé este papel." '
        'Preguntó: "¿Esto es real?" '
        'Confirmé: "Es totalmente real." '
        'Agregué: "Firmá ahora mismo."'
    )
    r4, _dw4, q4 = compute_direct_dialogue_ratio(scene4_text)
    assert q4 == 5
    assert 0.06 <= r4 < 0.12, f"Se esperaba ratio ~9% en Escena 4, obtenido {r4:.3f}"

    # Escena 5: ~2.3% de diálogo con 3 citas breves (9 palabras en citas sobre ~370 palabras totales)
    scene5_filler = (
        "Actualización final tres semanas después de la asamblea extraordinaria. "
        "La liquidación administrativa avanzó según los plazos previstos por el estudio contable y los auditores "
        "externos entregaron el dictamen completo sin observaciones adicionales sobre los movimientos históricos "
        "de la cuenta corporativa ni sobre las facturas emitidas durante el último trimestre del año anterior. "
        "Cada proveedor recibió la notificación formal del cambio de administración y los contratos vigentes "
        "continuaron operando con normalidad bajo la nueva firma autorizada por el directorio en pleno. "
        "Mientras ordenaba las últimas cajas del escritorio recibí un correo breve desde la administración del "
        "edificio confirmando la entrega de las credenciales y la baja definitiva de los accesos electrónicos "
        "anteriores en todas las oficinas del piso cuarto. "
        "Durante esos días preferí mantener la rutina tranquila, salir a caminar al atardecer por el parque "
        "cercano y dedicar las mañanas a revisar propuestas independientes que había postergado durante años "
        "por priorizar un proyecto compartido que ya había cumplido su ciclo por completo. "
        "También organicé los recibos pendientes, archivé las escrituras definitivas en una caja de seguridad "
        "bancaria y cerré las cuentas conjuntas para evitar cualquier reclamo futuro o confusión administrativa "
        "entre las partes involucradas en el acuerdo de disolución amistosa. "
        "Los socios minoritarios enviaron luego una nota formal agradeciendo la transición ordenada y confirmando "
        "que todas las obligaciones fiscales del ejercicio anual quedaban cubiertas con saldo favorable en caja. "
        "Asimismo el contador principal remitió los balances certificados al archivo legal para dejar constancia "
        "documental de cada transferencia aprobada durante el proceso de cierre societario sin deuda pendiente "
        "frente a terceros ni litigios abiertos en ninguna jurisdicción comercial local. "
        "Cuando sonó el teléfono el viernes por la tarde escuché apenas tres frases entrecortadas antes de "
        "despedirme con educación y cortar la llamada definitivamente."
    )
    scene5_text = (
        f'{scene5_filler} '
        'Ella dijo: "Te pido perdón." '
        'Contesté: "Ya es tarde." '
        'Cerré: "Que estés bien."'
    )
    r5, _dw5, q5 = compute_direct_dialogue_ratio(scene5_text)
    assert q5 == 3
    assert 0.015 <= r5 < 0.05, f"Se esperaba ratio ~2.3% en Escena 5, obtenido {r5:.3f}"

    # Escenas 1-3 con diálogo rico para garantizar ratio global >= 12%
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="El brindis del ascenso",
            narration_text=(
                'En medio de la cena ella levantó su copa y dijo: "Por fin dejé atrás a quienes nunca estuvieron a mi altura profesional." '
                'Todos rieron incómodos mientras yo respondía en voz baja: "Disfruta esta noche porque mañana revisamos los papeles del directorio."'
            ),
            visual_prompt="Dinner party toast",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            chapter_title="Contexto del acuerdo",
            narration_text=(
                'Cinco años atrás mi abogado me advirtió con claridad: "Si aportas todo el capital inicial deja tu participación registrada en escritura pública." '
                'Yo le contesté convencido: "Hazlo así para proteger nuestra inversión desde el primer día."'
            ),
            visual_prompt="Signing legal deed",
            mood="calm",
        ),
        Scene(
            scene_id=3,
            chapter_title="La discusión en la oficina",
            narration_text=(
                'Al día siguiente ella entró en mi despacho y exigió: "Quiero que renuncies hoy mismo a cualquier reclamo sobre esta empresa." '
                'Le mostré la carpeta sellada y respondí: "No voy a renunciar a la compañía que financié con mis ahorros durante cinco años." '
                'Ella sonrió fría y replicó: "Nadie en la junta te respalda porque todos responden únicamente a mi gerencia." '
                'Antes de salir le aclaré con calma: "Mañana a las nueve veremos a quién respaldan las escrituras originales."'
            ),
            visual_prompt="Office confrontation",
            mood="tense",
        ),
        Scene(
            scene_id=4,
            chapter_title="La lectura del acta",
            narration_text=scene4_text,
            visual_prompt="Notary office table",
            mood="tense",
        ),
        Scene(
            scene_id=5,
            chapter_title="Actualización final",
            narration_text=scene5_text,
            visual_prompt="Quiet apartment desk",
            mood="calm",
        ),
        Scene(
            scene_id=6,
            chapter_title="Cierre reflexivo",
            narration_text=(
                "Hoy aprendí que guardar cada comprobante a tiempo vale más que cualquier discusión inútil. "
                "¿Qué habrías hecho vos si descubrieras esa jugada en tu propia empresa?"
            ),
            visual_prompt="City skyline at dusk",
            mood="calm",
        ),
    ]

    g_ratio, _g_scenes, _g_quotes = compute_script_global_dialogue_stats(scenes)
    assert g_ratio >= 0.12, f"Se esperaba ratio global >= 12%, obtenido {g_ratio * 100:.1f}%"

    doc = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa se burló de mí frente al directorio",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )
    qa_report = run_script_console_qa_gate(doc, channel_cfg=cfg, test_mode=False)
    assert not any(
        f.category in {"confession_low_dialogue", "confession_low_dialogue_global"}
        for f in qa_report.errors
    ), f"No debe haber errores bloqueantes de diálogo: {qa_report.errors}"
    # No debe lanzar DeterministicQAGateError en [QA GATE SCRIPT-FINAL]
    enforce_script_qa_gate("20261231_001", qa_report, stage_label="SCRIPT-FINAL")


def test_cast_bible_ignores_document_email_titles_and_common_abstract_nouns() -> None:
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="propietario del inmueble",
        antagonist_name="Camila Paredes",
        antagonist_relation="esposa",
        supporting_characters=["Sebastián Valenzuela (abogado)"],
        core_asset_or_conflict="Titularidad de un departamento en disputa",
    )

    scene_text = (
        "Abrí el correo con el asunto Acuerdo Divorcio y descargué el archivo Venta Propiedad. "
        "Minutos después llegó otro mensaje titulado Confirmación Transferencia junto con Factura Original "
        "y Notificación Final del expediente. También revisé Liquidación Mensual y Cláusula Especial "
        "antes de reunirme con Sebastián Valenzuela."
    )
    violations = detect_cast_bible_violations(scene_text, cast_bible)
    assert violations == [], f"Títulos de documentos/correos no deben disparar undeclared_character_name: {violations}"

    # Un nombre propio humano real no declarado SÍ debe seguir detectándose
    with_intruder = scene_text + " En el pasillo saludó a Mariano Domínguez."
    intruder_violations = detect_cast_bible_violations(with_intruder, cast_bible)
    assert ("undeclared_character_name", "Mariano Domínguez") in intruder_violations


def test_confession_low_dialogue_global_8_3_percent_blocks_even_with_all_6_scenes() -> None:
    from src.script_guards import DeterministicQAGateError, enforce_script_qa_gate

    cfg, _ = load_channel_config("confesiones_venganza_es", channels_dir=CHANNELS_DIR)

    # 6 escenas distintas, cada una con ~55 palabras de narración + 1 cita de 5 palabras (~8.3% global), 6/6 con citas
    scene_specs = [
        (
            "El brindis",
            "Durante la cena familiar en el salón principal levantaron copas brillantes para festejar un ascenso "
            "que todos atribuían únicamente a su esfuerzo reciente, ignorando por completo los años en que trabajé "
            "turnos dobles para sostener los gastos mensuales del hogar y cubrir cada cuota pendiente de la hipoteca "
            "sin quejarme jamás delante de los invitados reunidos.",
            "Hoy empieza mi nueva vida.",
        ),
        (
            "El contexto",
            "Tres inviernos atrás invertí mis ahorros completos en la reforma integral del departamento céntrico "
            "porque confiaba plenamente en nuestra sociedad conyugal, firmando recibos de albañilería, planos de "
            "arquitectura y compras de materiales eléctricos desde mi propia caja de ahorro mientras ella cursaba "
            "su posgrado nocturno sin aportar un solo peso al presupuesto mensual.",
            "Firmemos el acuerdo esta semana.",
        ),
        (
            "La escalada",
            "Al martes siguiente encontré una mudanza armada junto al ascensor del edificio y descubrí que había "
            "cambiado las llaves de la cerradura principal sin avisarme, dejando mis valijas apiladas en el palier "
            "junto a una nota breve escrita con apuro donde reclamaba la posesión exclusiva del inmueble alegando "
            "derechos que jamás existieron en los papeles.",
            "Nunca te voy a escuchar.",
        ),
        (
            "El golpe frío",
            "Pedí turno temprano con el escribano titular para certificar la escritura original archivada en mi "
            "bóveda bancaria, comprobando que la titularidad figuraba exclusivamente a mi nombre desde antes del "
            "matrimonio y que cada transferencia impositiva se había debitado directamente desde mi cuenta salarial "
            "durante los últimos ocho años consecutivos sin interrupción administrativa.",
            "Esta firma anula tu plan.",
        ),
        (
            "Actualización final",
            "Dos semanas después el juzgado notificó la restitución inmediata de la vivienda y los inspectores "
            "levantaron un inventario detallado de cada mueble entregado bajo acta formal, obligándola a desocupar "
            "las habitaciones antes del mediodía mientras el consorcio anulaba sus tarjetas magnéticas de acceso "
            "al garaje subterráneo y a la terraza común del edificio.",
            "Por favor retira esa demanda.",
        ),
        (
            "Cierre reflexivo",
            "Hoy camino tranquilo por el parque cercano sabiendo que guardar cada comprobante bancario a tiempo "
            "evita abusos irreparables cuando se rompe la confianza doméstica, y te dejo abierta una pregunta "
            "sincera para reflexionar en los comentarios sobre si habrías ejecutado la escritura de inmediato o "
            "habrías intentado negociar una salida amistosa.",
            "Al final aprendí la lección.",
        ),
    ]
    scenes = [
        Scene(
            scene_id=idx,
            chapter_title=title,
            narration_text=f'{body} Ella dijo: "{quote}"',
            visual_prompt=f"Modern scene {idx}",
            mood="tense",
        )
        for idx, (title, body, quote) in enumerate(scene_specs, start=1)
    ]

    g_ratio, g_scenes, _g_quotes = compute_script_global_dialogue_stats(scenes)
    assert g_scenes == 5, "El cierre no entra en la medición"
    assert 0.06 <= g_ratio < 0.10, f"Se esperaba ratio global ~8.3% (en 6%–10%), obtenido {g_ratio * 100:.1f}%"

    doc = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa intentó quedarse con mi propiedad",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )
    qa_report = run_script_console_qa_gate(doc, channel_cfg=cfg, test_mode=False)
    assert any(f.category == "confession_low_dialogue_global" for f in qa_report.errors)
    with pytest.raises(DeterministicQAGateError, match="confession_low_dialogue_global"):
        enforce_script_qa_gate("20261231_001", qa_report, stage_label="SCRIPT-FINAL")


def test_cast_bible_morphological_filter_and_person_signal_gate() -> None:
    from src.models import BlueprintBlock, FactSheet, ScriptBlueprint

    cfg, _ = load_channel_config("confesiones_venganza_es", channels_dir=CHANNELS_DIR)
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="ingeniero y propietario",
        antagonist_name="Camila Paredes",
        antagonist_relation="esposa",
        supporting_characters=["Sebastián Valenzuela (abogado)"],
        core_asset_or_conflict="Participación societaria en la consultora",
    )
    blueprint = ScriptBlueprint(
        working_topic="Mi esposa intentó sacarme de mi propia empresa",
        era_and_setting="Presente contemporáneo",
        core_angle="Reversión legal con pruebas documentales",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(confirmed_facts=["Transferencia bancaria registrada"]),
        visual_anchors=["Modern office"],
        cast_bible=cast_bible,
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="El brindis",
                target_words=100,
                purpose="hook_paradox",
                beats=["Inicio del conflicto"],
            )
        ],
    )

    # 1) Disciplinas/carreras/adjetivos no-humanos y bigram aislado sin señal de persona -> NO disparan ERROR
    clean_text = (
        "Estudié Ingeniería Estructural durante seis años mientras cursaba seminarios de Derecho Penal "
        "y Administración Comercial para manejar el estudio. Al salir pasé frente a Torre Horizonte "
        'y recordé cuando Camila Paredes me dijo: "No tienes futuro aquí."'
    )
    raw_clean = detect_cast_bible_violations(clean_text, cast_bible)
    assert not any(k == "undeclared_character_name" for k, _ in raw_clean), raw_clean
    assert not any(
        tok in {"Ingeniería Estructural", "Derecho Penal", "Administración Comercial"}
        for _, tok in raw_clean
    ), raw_clean

    doc_ok = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa intentó sacarme de mi propia empresa",
        language="es",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El brindis",
                narration_text=clean_text,
                visual_prompt="Modern office",
                mood="tense",
            )
        ],
    )
    qa_ok = run_script_console_qa_gate(doc_ok, channel_cfg=cfg, blueprint=blueprint, test_mode=True)
    assert not any(f.category == "cast_bible_violation" for f in qa_ok.errors), qa_ok.errors

    # 2) Personaje inventado real en diálogo ("dijo Carlos Mendoza") -> se detecta en WARNING no bloqueante (0 ERRORs)
    bad_text = (
        'En mitad de la reunión dijo Carlos Mendoza: "Esta firma ya no te pertenece." '
        "Nadie en la sala entendía de dónde había salido ese hombre."
    )
    raw_bad = detect_cast_bible_violations(bad_text, cast_bible)
    assert ("undeclared_character_name", "Carlos Mendoza") in raw_bad

    doc_bad = doc_ok.model_copy(
        update={
            "scenes": [
                doc_ok.scenes[0].model_copy(update={"narration_text": bad_text}),
            ]
        }
    )
    qa_bad = run_script_console_qa_gate(doc_bad, channel_cfg=cfg, blueprint=blueprint, test_mode=True)
    assert not any(f.category == "cast_bible_violation" for f in qa_bad.errors), qa_bad.errors
    assert any(
        f.category == "cast_bible_violation" and "Carlos Mendoza" in f.message
        for f in qa_bad.warnings
    ), qa_bad.warnings


def test_cast_bible_tech_solutions_and_corporate_brands_pass_qa_gate_with_zero_errors() -> None:
    from src.models import BlueprintBlock, FactSheet, ScriptBlueprint
    from src.script_guards import enforce_script_qa_gate

    cfg, _ = load_channel_config("confesiones_venganza_es", channels_dir=CHANNELS_DIR)
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="fundador y socio mayoritario",
        antagonist_name="Camila Paredes",
        antagonist_relation="esposa",
        supporting_characters=["Sebastián Valenzuela (abogado)"],
        core_asset_or_conflict="Acciones de la empresa tecnológica",
    )
    blueprint = ScriptBlueprint(
        working_topic="Mi esposa intentó sacarme de mi propia empresa",
        era_and_setting="Presente contemporáneo",
        core_angle="Reversión legal con pruebas documentales",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(confirmed_facts=["Transferencia bancaria registrada"]),
        visual_anchors=["Modern tech office"],
        cast_bible=cast_bible,
        blocks=[
            BlueprintBlock(
                block_index=1,
                title="El brindis",
                target_words=100,
                purpose="hook_paradox",
                beats=["Inicio del conflicto"],
            )
        ],
    )

    scene_text = (
        "Trabajé diez años levantando Tech Solutions junto a Global Logistics y Digital Ventures. "
        "Cuando Tech Solutions firmó el contrato con Apex Holdings, Camila Paredes levantó su copa "
        'y dijo frente a todos: "Por fin dejé atrás a quienes nunca estuvieron a la altura."'
    )
    assert detect_cast_bible_violations(scene_text, cast_bible) == []

    doc = ScriptDocument(
        job_id="20261231_001",
        channel_id="confesiones_venganza_es",
        title="Mi esposa intentó sacarme de mi propia empresa",
        language="es",
        target_duration_sec=40,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El brindis",
                narration_text=scene_text,
                visual_prompt="Modern tech office",
                mood="tense",
            )
        ],
    )
    qa = run_script_console_qa_gate(doc, channel_cfg=cfg, blueprint=blueprint, test_mode=True)
    assert qa.errors == [], f"Tech Solutions no debe generar ERROR en [QA GATE SCRIPT-FINAL]: {qa.errors}"
    assert not any(f.category == "cast_bible_violation" for f in qa.warnings), qa.warnings
    enforce_script_qa_gate("20261231_001", qa, stage_label="SCRIPT-FINAL")

    # Contradicción real de género del narrador ("me sentí sola" con narrator_gender="male") SÍ sigue bloqueando
    gender_bad_doc = doc.model_copy(
        update={
            "scenes": [
                doc.scenes[0].model_copy(
                    update={"narration_text": scene_text + " Aquella noche me sentí sola en el pasillo."}
                )
            ]
        }
    )
    qa_gender = run_script_console_qa_gate(gender_bad_doc, channel_cfg=cfg, blueprint=blueprint, test_mode=True)
    assert any(
        f.category == "cast_bible_violation" and "narrator_gender_contradiction" in f.message
        for f in qa_gender.errors
    ), qa_gender.errors
