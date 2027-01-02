"""Tests de rediseño narrativo, outline estricto y QA del canal `confesiones_venganza_es`."""

from __future__ import annotations

from pathlib import Path

from src.models import (
    ContemporaryConfessionOutline,
    ContemporaryOutlineBlock,
    Scene,
    ScriptDocument,
)
from src.script_guards import (
    compute_direct_dialogue_ratio,
    detect_confession_low_dialogue_ratio,
    detect_confession_temporal_contradictions,
    run_script_console_qa_gate,
    validate_confession_outline,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def _build_valid_six_block_outline() -> ContemporaryConfessionOutline:
    return ContemporaryConfessionOutline(
        protagonist_name="Martín",
        protagonist_gender="M",
        antagonist_name="Rodrigo",
        antagonist_gender="M",
        working_topic="¿Soy el malo por cancelar la hipoteca de mi hermano después de que me humillara frente a toda la familia?",
        premise_archetype="padres_toxicos_hermano_dorado",
        setting="Estudio de arquitectura propio y casa familiar en las afueras de la ciudad",
        core_angle="Mi familia intentó forzarme a ceder la escritura de la casa que pagué durante ocho años; respondí ejecutando la cláusula de comodato ante escribano.",
        characters=[
            "Martín (34 años, arquitecto independiente, narrador)",
            "Rodrigo (31 años, hermano menor, antagonista)",
            "Estela (62 años, madre)",
            "Dra. Carolina Méndez (abogada inmobiliaria)",
        ],
        relationship="Hermano mayor y titular único de la escritura frente al hermano dorado consentido por su madre",
        conflict="Propiedad de tres dormitorios valuada en 185.000 dólares con contrato de comodato revocable firmado hace tres años",
        timeline=[
            "Día 1 (sábado por la noche): cena de cumpleaños donde Rodrigo exige las llaves definitivas y me humilla delante de doce invitados.",
            "Día 2 (domingo por la mañana): Estela me envía audios exigiendo que firme la cesión gratuita antes del viernes.",
            "Semana 2 (miércoles): reunión con la Dra. Carolina Méndez y revisión de la cláusula cuarta del comodato y los comprobantes bancarios.",
            "Semana 3 (viernes): ejecución fría del golpe legal con carta documento, revocación de comodato y cancelación del débito automático.",
            "Actualización 1 (3 semanas después): Rodrigo intenta manipular a mis clientes por teléfono y recibe la notificación judicial de desalojo.",
            "Actualización final (4 meses después): venta limpia de la propiedad, mudanza definitiva de Rodrigo y distancia sana con mi familia.",
        ],
        relative_timeline=[
            "sábado pasado",
            "al día siguiente",
            "dos semanas después",
            "Actualización — 3 semanas después",
            "Actualización final — 4 meses después",
        ],
        modern_props=[
            "escritura pública",
            "contrato de comodato",
            "comprobantes de transferencia",
            "audios de WhatsApp",
        ],
        visual_anchors=[
            "mesa familiar bajo luz cálida con copas a medio llenar",
            "pantalla de celular mostrando audios extensos de WhatsApp de noche",
            "escritorio de arquitectura con planos y carpeta legal",
            "contrato de comodato con cláusula subrayada",
            "pasillo silencioso de escribanía",
            "llaves sobre una mesa de madera oscura",
        ],
        blocks=[
            ContemporaryOutlineBlock(
                block_index=1,
                title="El brindis que rompió ocho años de paciencia",
                target_words=200,
                purpose="hook_paradox",
                time_anchor="Día 1 — sábado por la noche",
                beats=[
                    "Gancho brutal estilo ¿Soy el malo por...? con cita directa de humillación",
                    "CTA breve natural de 1 línea para comentarios",
                    "Inicio de la cena de cumpleaños donde estalla el reclamo",
                ],
                exclusive_facts=["Cena de cumpleaños con doce familiares"],
                foreshadowing_clues=[],
                do_not_reveal_yet=["Ejecución del comodato ante escribano"],
            ),
            ContemporaryOutlineBlock(
                block_index=2,
                title="Ocho años pagando una casa que no era mía para ellos",
                target_words=520,
                purpose="setting_scene",
                time_anchor="Día 2 — domingo por la mañana",
                beats=[
                    "Presentación del narrador: 34 años, arquitecto independiente",
                    "Detalle concreto de 185.000 dólares invertidos y 96 cuotas pagadas",
                    "Audios de Estela al día siguiente exigiendo la cesión",
                ],
                exclusive_facts=["185.000 dólares", "96 cuotas hipotecarias pagadas al 100% por Martín"],
                foreshadowing_clues=[],
                do_not_reveal_yet=["Cláusula cuarta de revocación unilateral"],
            ),
            ContemporaryOutlineBlock(
                block_index=3,
                title="Tres conversaciones que sellaron su destino",
                target_words=950,
                purpose="rising_detail",
                time_anchor="Semana 2 — miércoles",
                beats=[
                    "Escena 1: discusión en la cocina con diálogo directo cortante",
                    "Escena 2: llamada de Rodrigo jactándose frente a sus amigos",
                    "Escena 3: reunión con la Dra. Carolina Méndez plantando las 2 pistas",
                ],
                exclusive_facts=["Rodrigo cambió la cerradura del garaje sin permiso"],
                foreshadowing_clues=[
                    "Cláusula cuarta del comodato que permite revocación con 15 días de preaviso",
                    "Cuenta bancaria de servicios aún vinculada a la tarjeta corporativa de Martín",
                ],
                do_not_reveal_yet=["Desenlace tras 4 meses"],
            ),
            ContemporaryOutlineBlock(
                block_index=4,
                title="La carpeta azul sobre la mesa",
                target_words=700,
                purpose="turning_point",
                time_anchor="Semana 3 — viernes",
                beats=[
                    "Notificación formal por escribano cobrando la cláusula cuarta",
                    "Cancelación fría y documentada de servicios y garantías",
                    "Reacción incrédula de Rodrigo sin un solo grito de Martín",
                ],
                exclusive_facts=["Carta documento firmada y recibo de baja de débitos"],
                foreshadowing_clues=["Cobro de cláusula cuarta y baja de servicios"],
                do_not_reveal_yet=["Súplicas de las semanas siguientes"],
            ),
            ContemporaryOutlineBlock(
                block_index=5,
                title="Actualización 1 y Actualización final",
                target_words=650,
                purpose="aftermath",
                time_anchor="Actualización — 3 semanas después y Actualización final — 4 meses después",
                beats=[
                    "Actualización — 3 semanas después: caída de Rodrigo y mensajes de manipulación",
                    "Actualización final — 4 meses después: venta cerrada y cierre satisfactorio",
                ],
                exclusive_facts=["Rodrigo debió mudarse a un monoambiente alquilado por su cuenta"],
                foreshadowing_clues=[],
                do_not_reveal_yet=[],
            ),
            ContemporaryOutlineBlock(
                block_index=6,
                title="Lo que cuesta aprender a decir basta",
                target_words=200,
                purpose="reflection_outro",
                time_anchor="Cierre reflexivo actual",
                beats=[
                    "Reflexión serena en 3-4 líneas sobre límites familiares",
                    "Pregunta moral directa para la audiencia",
                ],
                exclusive_facts=[],
                foreshadowing_clues=[],
                do_not_reveal_yet=[],
            ),
        ],
    )


def test_confesiones_yaml_targets_18_to_24_min_6_blocks_and_isolated_from_other_channels() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    assert cfg.channel_mode == "confesiones_venganza"
    assert 2800 <= (cfg.script.target_words or 0) <= 3600
    assert cfg.script.min_words == 2800
    assert cfg.script.max_words == 3600
    assert 1080 <= (cfg.script.target_duration_sec or 0) <= 1440
    assert cfg.script.min_scenes == 6
    assert cfg.script.max_scenes == 6
    assert cfg.script.min_dialogue_ratio == 0.22
    assert "Juan" in cfg.script.banned_names
    assert "Consultoría JR" in cfg.script.banned_names

    # Verificar aislamiento: otros canales no fueron tocados
    for other_yaml in ("relatos_nocturnos_es.yaml", "misterio_es.yaml", "scifi_hfy_en.yaml", "horror_nosleep_en.yaml"):
        other_cfg, _ = load_channel_config(REPO_ROOT / "channels" / other_yaml)
        assert other_cfg.script.min_dialogue_ratio is None


def test_confesiones_prompts_contain_premise_bank_6_blocks_and_anti_cliche_rules() -> None:
    outline_md = (REPO_ROOT / "prompts" / "01a_outline_confesiones_venganza.md").read_text(encoding="utf-8")
    writer_md = (REPO_ROOT / "prompts" / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    qa_md = (REPO_ROOT / "prompts" / "01c_script_qa_confesiones_venganza.md").read_text(encoding="utf-8")

    for archetype in (
        "infidelidad_humillacion_retiro_apoyo",
        "padres_toxicos_hermano_dorado",
        "padrastro_pareja_financio_reemplazado",
        "socio_jefe_familiar_robo_contratos",
    ):
        assert archetype in outline_md

    for marker in ("Bloque 1", "Bloque 2", "Bloque 3", "Bloque 4", "Bloque 5", "Bloque 6", "{{banned_names}}", "{{suggested_names}}", "timeline"):
        assert marker in outline_md
    # El redactor identifica cada bloque por su función: un número fijo miente cuando el guion no tiene 6 bloques.
    for marker in ("Apertura", "Acto 1", "Acto 2", "Acto 3", "Acto 4", "narrator_outro", "Juan", "Consultoría JR"):
        assert marker in writer_md

    assert "Actualización" in writer_md
    assert "foreshadowing" in writer_md
    assert "comillas" in writer_md
    assert "Consultoría JR" in qa_md


def test_validate_confession_outline_passes_valid_and_rejects_broken_timeline_or_juan() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    valid_outline = _build_valid_six_block_outline()
    assert validate_confession_outline(valid_outline, banned_names=cfg.script.banned_names, require_six_blocks=True) == []

    # Caso fallido: usa "Juan", "Consultoría JR", mezcla marcadores temporales rotos y solo tiene 3 bloques sin Actualización
    bad_outline = ContemporaryConfessionOutline(
        protagonist_name="Pedro",
        protagonist_gender="M",
        antagonist_name="Juan",
        antagonist_gender="M",
        working_topic="Mi socio Juan intentó robarme la Consultoría JR",
        setting="Oficina genérica",
        core_angle="Juan me traicionó en un negocio y le di su merecido.",
        characters=["Juan (socio)", "Pedro (amigo)"],
        relationship="Socios",
        conflict="Un negocio abstracto",
        timeline=[
            "El martes pasado discutimos en la oficina.",
            "Anoche me envió un correo furioso.",
            "Ayer por la tarde me crucé con él en el pasillo.",
            "Al día siguiente firmé todo.",
        ],
        modern_props=["correo"],
        visual_anchors=["oficina oscura"],
        blocks=valid_outline.blocks[:3],
    )
    errs = validate_confession_outline(bad_outline, banned_names=cfg.script.banned_names, require_six_blocks=True)
    joined = "\n".join(errs)
    assert "6 bloques" in joined
    assert "Juan" in joined or "Consultoría JR" in joined
    assert "marcadores temporales contradictorios" in joined or "contradicción temporal" in joined
    assert "Actualización" in joined


def test_detect_confession_temporal_contradictions_catches_act1_jumble_and_bad_updates() -> None:
    broken_scenes = [
        (
            "El martes pasado celebrábamos el aniversario. Anoche me llegó su mensaje burlándose de mí. "
            "Ayer por la tarde fuimos a la casa de sus padres y nadie me saludó."
        ),
        (
            "Al día siguiente hablé con mi abogada. Luego anoche volví a revisar el contrato."
        ),
        (
            "Actualización — 4 meses después: ya habían embargado el auto. "
            "Actualización — 3 semanas después: me llamó llorando."
        ),
    ]
    issues = detect_confession_temporal_contradictions(broken_scenes)
    assert len(issues) >= 3
    assert any(sid == 1 and "anoche" in msg.lower() and "ayer por la tarde" in msg.lower() for sid, msg, _ in issues)
    assert any(sid == 2 and "al día siguiente" in msg.lower() for sid, msg, _ in issues)
    assert any(sid == 3 and "actualización" in msg.lower() for sid, msg, _ in issues)


def test_dialogue_ratio_and_full_qa_gate_for_confesiones_venganza() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")

    # Escena resumida (0% diálogo directo real) -> debe fallar QA
    summarized_script = ScriptDocument(
        job_id="dryrun_fail_01",
        channel_id="confesiones_venganza_es",
        title="Mi hermano quiso quedarse con mi departamento",
        language="es",
        target_duration_sec=1320,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El gancho",
                narration_text="¿Soy el malo por desalojar a mi hermano Rodrigo? Antes de empezar, contame qué hubieras hecho vos. El sábado pasado estalló todo en la cena.",
                visual_prompt="dark apartment",
                mood="tense",
            ),
            Scene(
                scene_id=2,
                chapter_title="La apuesta real",
                narration_text="Tengo 34 años, soy arquitecto independiente y pagué 185.000 dólares durante ocho años por esa casa con escritura a mi nombre.",
                visual_prompt="blueprints on desk",
                mood="serious",
            ),
            Scene(
                scene_id=3,
                chapter_title="La escalada resumida",
                narration_text=(
                    "Al día siguiente hablé con Rodrigo y le dije que era cosa de amigos y familia respetar los acuerdos. "
                    "Él se enojó mucho y me respondió con arrogancia sobre el contrato. Luego mi madre me llamó para presionarme "
                    "y finalmente fui a ver a mi abogada Carolina para revisar la cláusula cuarta del comodato."
                ),
                visual_prompt="kitchen table",
                mood="tense",
            ),
            Scene(
                scene_id=4,
                chapter_title="El golpe frío",
                narration_text=(
                    "Dos semanas después fui con la escribana y le entregué la carta documento. "
                    "Le dije fríamente que el contrato vencía en quince días y cancelé los débitos automáticos."
                ),
                visual_prompt="legal folder",
                mood="cold",
            ),
            Scene(
                scene_id=5,
                chapter_title="Actualizaciones",
                narration_text=(
                    "Actualización — 3 semanas después: Rodrigo tuvo que entregar las llaves. "
                    "Actualización final — 4 meses después: vendí la casa y recuperé mi paz."
                ),
                visual_prompt="keys on table",
                mood="resolved",
            ),
            Scene(
                scene_id=6,
                chapter_title="Cierre reflexivo",
                narration_text="A veces poner un límite firme es la única manera de que te respeten. ¿Vos hubieras ejecutado el contrato o le habrías dado otra oportunidad?",
                visual_prompt="city skyline at dusk",
                mood="calm",
            ),
        ],
    )
    report_fail = run_script_console_qa_gate(summarized_script, channel_cfg=cfg, test_mode=False)
    low_dialogue_errors = [f for f in report_fail.errors if f.category == "confession_low_dialogue"]
    assert len(low_dialogue_errors) >= 2
    assert any(f.scene_id == 3 for f in low_dialogue_errors)

    # En --test-mode NO debe bloquear por diálogo mínimo (respeta Regla 5 de AGENTS.md)
    report_test_mode = run_script_console_qa_gate(summarized_script, channel_cfg=cfg, test_mode=True)
    assert not any(f.category == "confession_low_dialogue" for f in report_test_mode.errors)

    # Escena dramatizada con diálogo directo real en comillas -> pasa ratio y QA gate
    dramatized_scene_3 = (
        'Al día siguiente encontré a Rodrigo en la cocina revisando mis planos. '
        '"¿En serio pensás cobrarme alquiler en una casa familiar?", me soltó con una sonrisa sobradora. '
        'Dejé la taza sobre la mesada y lo miré tranquilo. '
        '"No te cobro alquiler, Rodrigo, solo te recuerdo que firmaste un comodato por tres años", le respondí. '
        'Esa misma tarde llamó a nuestra madre en altavoz delante de mí. '
        '"Mamá, decile a Martín que deje de hacerse el dueño de todo o me llevo mis cosas hoy mismo", gritó. '
        'Yo no levanté la voz. Guardé el recibo de los servicios a mi nombre y llamé a Carolina. '
        '"La cláusula cuarta te permite revocar el comodato con quince días de aviso", me confirmó mi abogada.'
    )
    ratio, _dw, qcount = compute_direct_dialogue_ratio(dramatized_scene_3)
    assert ratio >= 0.12
    assert qcount >= 3

    dramatized_scene_4 = (
        'Dos semanas después llegué puntual a la casa con la carpeta azul y el escribano. '
        'Rodrigo abrió la puerta convencido de que yo iba a pedir disculpas. '
        '"¿Trajiste la escritura para pasarla a mi nombre?", preguntó con burla. '
        'Apoyé la carta documento sobre la mesa sin alterar el tono. '
        '"Traje la revocación formal del comodato y la baja de los servicios automáticos", le dije con calma. '
        'Su sonrisa se borró en un segundo mientras el escribano le pedía la firma de recepción.'
    )
    dramatized_scene_5 = (
        'Actualización — 3 semanas después. Rodrigo me llamó desde un número desconocido el viernes por la noche. '
        '"Hermano, no consigo garante para ningún departamento, por favor frená la venta", me rogó por teléfono. '
        '"Tuviste ocho años para valorar lo que hice por vos y elegiste humillarme", le contesté antes de cortar. '
        'Actualización final — 4 meses después. Firmé la venta definitiva por ciento noventa mil dólares y cerré esa etapa.'
    )

    passing_script = summarized_script.model_copy(
        update={
            "scenes": [
                summarized_script.scenes[0],
                summarized_script.scenes[1],
                summarized_script.scenes[2].model_copy(update={"narration_text": dramatized_scene_3}),
                summarized_script.scenes[3].model_copy(update={"narration_text": dramatized_scene_4}),
                summarized_script.scenes[4].model_copy(update={"narration_text": dramatized_scene_5}),
                summarized_script.scenes[5],
            ]
        }
    )
    assert detect_confession_low_dialogue_ratio(passing_script.scenes, min_dialogue_ratio=0.12, test_mode=False) == []
    report_pass = run_script_console_qa_gate(passing_script, channel_cfg=cfg, test_mode=False)
    assert not any(
        f.category in {"confession_low_dialogue", "confession_temporal_contradiction", "banned_llm_name"}
        for f in report_pass.errors
    )
