"""Tests unitarios para el estilo oral Reddit de `confesiones_venganza` y normalizador pre-TTS en español."""

from __future__ import annotations

import importlib
from pathlib import Path
import re
import sys
import types

import pytest

from src.models import (
    BlueprintBlock,
    CastBible,
    ContemporarySceneRegenerationOutput,
    FactSheet,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
)
from src.providers.llm import LLMResponse
from src.providers.tts import EdgeTTSProvider
from src.script_guards import (
    detect_confession_literary_prose,
    detect_confession_missing_updates,
    detect_spain_regionalisms,
    find_confession_update_markers,
    run_script_console_qa_gate,
)
stage_script = importlib.import_module("src.stages.01_script")
enforce_script_deterministic_qa_gate = stage_script.enforce_script_deterministic_qa_gate
from src.tts_text_normalizer import (
    normalize_spanish_tts_spoken_forms,
    normalize_text_for_tts,
    number_to_spanish_words,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_confesiones_prompts_enforce_oral_reddit_style_regional_neutrality_and_4_acts() -> None:
    outline_md = (REPO_ROOT / "prompts" / "01a_outline_confesiones_venganza.md").read_text(encoding="utf-8")
    writer_md = (REPO_ROOT / "prompts" / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    qa_md = (REPO_ROOT / "prompts" / "01c_script_qa_confesiones_venganza.md").read_text(encoding="utf-8")
    directive_md = (REPO_ROOT / "prompts" / "es" / "oral_style_directive_confesiones_venganza.md").read_text(
        encoding="utf-8"
    )

    for doc in (outline_md, writer_md, qa_md, directive_md):
        assert "ácido corrosivo en mi estómago" in doc
        assert "testigo mudo" in doc
        assert "ordenador" in doc
        assert "computadora" in doc

    for marker in ("Acto 1", "Acto 2", "Acto 3", "Acto 4", "0:00–0:20", "Segunda actualización"):
        assert marker in outline_md
        assert marker in writer_md


def test_qa_gate_blocks_literary_ai_prose_in_confesiones() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    literary_text = (
        "Sentí un ácido corrosivo en mi estómago al ver el contrato. La mesa era testigo mudo de su traición, "
        "pero yo ya tenía un plan meticulosamente orquestado. Solté un suspiro amargo y decidí terminar con esta maldición."
    )
    hits = detect_confession_literary_prose(literary_text)
    assert len(hits) >= 5

    script = ScriptDocument(
        job_id="qa_literary_01",
        channel_id="confesiones_venganza_es",
        title="Mi hermano intentó quedarse con mi departamento",
        language="es",
        target_duration_sec=1320,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Apertura",
                narration_text=literary_text,
                visual_prompt="dark room",
                mood="tense",
            )
        ],
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg, test_mode=True)
    assert any(f.category == "confession_literary_prose" and f.severity == "error" for f in report.findings)


def test_qa_gate_blocks_spain_regionalisms_and_allows_neutral_latam() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    spain_text = (
        "Me senté frente al ordenador en Madrid, agarré mi móvil y salí a buscar el coche. "
        "Les dije a todos que vosotros nunca pagaron ni un dólar."
    )
    hits = detect_spain_regionalisms(spain_text)
    lowered = {h.lower() for h in hits}
    assert {"ordenador", "madrid", "móvil", "coche", "vosotros"}.issubset(lowered)

    neutral_text = (
        "Me senté frente a la computadora en mi departamento, agarré mi celular y bajé a buscar el auto. "
        "Les dije a todos que ustedes nunca pagaron ni un dólar."
    )
    assert detect_spain_regionalisms(neutral_text) == []

    script = ScriptDocument(
        job_id="qa_spain_01",
        channel_id="confesiones_venganza_es",
        title="Mi cuñado quiso quedarse con mi auto",
        language="es",
        target_duration_sec=1320,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="Apertura",
                narration_text=spain_text,
                visual_prompt="apartment desk",
                mood="tense",
            )
        ],
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg, test_mode=True)
    assert any(f.category == "confession_regionalism_leak" and f.severity == "error" for f in report.findings)


def test_qa_gate_detects_missing_explicit_updates_in_long_confession() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    scenes_no_updates = [
        Scene(
            scene_id=i,
            chapter_title=f"Bloque {i}",
            narration_text=(
                f'En el bloque {i}, hablé con Rodrigo. "No voy a firmar nada", me dijo él. '
                '"Entonces hablamos con la abogada", le contesté sin levantar la voz.'
            ),
            visual_prompt="apartment",
            mood="tense",
        )
        for i in range(1, 7)
    ]
    missing = detect_confession_missing_updates(scenes_no_updates, test_mode=False)
    assert missing is not None
    assert missing[0] == 5

    script = ScriptDocument(
        job_id="qa_updates_01",
        channel_id="confesiones_venganza_es",
        title="Mi hermano quiso quedarse con mi casa",
        language="es",
        target_duration_sec=1320,
        scenes=scenes_no_updates,
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg, blueprint=types.SimpleNamespace(), test_mode=False)
    assert any(f.category == "confession_missing_updates" and f.severity == "error" for f in report.findings)

    # Con ambas transiciones explícitas de Acto 4 -> pasa el check
    scenes_no_updates[4] = scenes_no_updates[4].model_copy(
        update={
            "narration_text": (
                "Actualización: tres semanas después Rodrigo perdió el crédito y me llamó arrepentido. "
                '"Perdóname, me equivoqué", me dijo llorando. "Ya es tarde", le respondí. '
                "Segunda actualización, tres meses después: vendí el departamento y corté todo contacto."
            )
        }
    )
    assert detect_confession_missing_updates(scenes_no_updates, test_mode=False) is None


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (0, "cero"),
        (1, "uno"),
        (15, "quince"),
        (21, "veintiuno"),
        (50, "cincuenta"),
        (100, "cien"),
        (500, "quinientos"),
        (1000, "mil"),
        (5000, "cinco mil"),
        (12500, "doce mil quinientos"),
        (1_000_000, "un millón"),
    ],
)
def test_number_to_spanish_words(value: int, expected: str) -> None:
    assert number_to_spanish_words(value) == expected


def test_spanish_tts_normalizer_converts_fractions_currencies_parens_emojis_and_acronyms() -> None:
    raw = (
        "**OP** propuso dividir los gastos 50/50 porque trabajaba 24/7 (incluso fines de semana) 😡. "
        "Le transferí $12,500 y luego USD 5.000 por WhatsApp al Dr. Méndez del Depto. legal; "
        "él pidió un 15% extra #estafa *urgente* etc. vs. lo acordado."
    )
    spoken = normalize_text_for_tts(raw, language="es")

    assert "cincuenta y cincuenta" in spoken
    assert "veinticuatro siete" in spoken
    assert "doce mil quinientos dólares" in spoken
    assert "cinco mil dólares" in spoken
    assert "quince por ciento" in spoken
    assert "WhatsApp" in spoken
    assert "Doctor" in spoken
    assert "departamento" in spoken
    assert "etcétera" in spoken
    assert "contra" in spoken
    assert re.search(r"\bOP\b", spoken) is None
    assert "yo" in spoken.lower()

    # Verificar que ningún carácter prohibido ni abreviatura cruda quede en el texto enviado al TTS
    for forbidden_char in ("/", "$", "%", "*", "#", "(", ")", "😡", "`", "[", "]"):
        assert forbidden_char not in spoken, f"Carácter prohibido encontrado en TTS: {forbidden_char!r} en {spoken!r}"

    raw_abbrev_re = re.compile(
        r"\b(?:OP|USD|EUR|DM|DMs|RRHH|Dr\.|Dra\.|Sr\.|Sra\.|Srta\.|Lic\.|Ing\.|Arq\.|Depto\.|Dpto\.|etc\.|aprox\.|vs\.|km/h)\b",
        re.IGNORECASE,
    )
    # `OP` es case-sensitive en español, verificamos el set completo de abreviaturas crudas
    assert raw_abbrev_re.search(spoken) is None, f"Abreviatura cruda encontrada en TTS: {spoken!r}"


def test_edge_tts_provider_sends_fully_normalized_spanish_text_without_forbidden_symbols(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_texts: list[str] = []

    class _FakeCommunicate:
        def __init__(self, text: str, **kwargs: object) -> None:
            captured_texts.append(text)

        async def save(self, path: str) -> None:
            Path(path).write_bytes(b"fake-mp3")

    fake_edge_mod = types.SimpleNamespace(Communicate=_FakeCommunicate)
    monkeypatch.setitem(sys.modules, "edge_tts", fake_edge_mod)

    # Mock ffmpeg decode so EdgeTTSProvider writes a tiny valid WAV without calling external network/audio
    def _fake_run_cmd(cmd: list[str], **kwargs: object) -> types.SimpleNamespace:
        out_path = Path(cmd[-1])
        out_path.write_bytes(b"RIFF" + b"\x00" * 40)
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr("src.providers.tts.run_cmd", _fake_run_cmd)
    monkeypatch.setattr("src.providers.tts.get_audio_duration_sec", lambda _p, **_kw: 1.5)

    provider = EdgeTTSProvider(language="es")
    dirty_text = (
        "## Actualización 1 🔥\n"
        "OP acordó 50/50 (sin excusas) y trabajó 24/7 por $12,500 y USD 5.000 con 20% de recargo. "
        "El Sr. Morales mandó *pruebas* por WhatsApp #karma etc."
    )
    out_wav = tmp_path / "scene_001.wav"
    provider.synthesize(dirty_text, voice="es-CO-GonzaloNeural", output_wav=out_wav, speed=1.08)

    assert captured_texts, "EdgeTTSProvider debió invocar Communicate con el texto normalizado"
    full_sent = " ".join(captured_texts)
    assert "cincuenta y cincuenta" in full_sent
    assert "veinticuatro siete" in full_sent
    assert "doce mil quinientos dólares" in full_sent
    assert "cinco mil dólares" in full_sent
    assert "veinte por ciento" in full_sent
    assert "WhatsApp" in full_sent

    for forbidden in ("/", "$", "%", "*", "#", "(", ")", "🔥"):
        assert forbidden not in full_sent, f"El texto enviado al TTS contiene {forbidden!r}: {full_sent!r}"
    assert re.search(r"\b(?:OP|USD|Sr\.|etc\.)\b", full_sent) is None


def test_normalize_spanish_tts_spoken_forms_direct_cases() -> None:
    assert "cincuenta y cincuenta" in normalize_spanish_tts_spoken_forms("Todo era 50/50.")
    assert "veinticuatro siete" in normalize_spanish_tts_spoken_forms("Trabajaba 24/7.")
    assert "cinco mil dólares" in normalize_spanish_tts_spoken_forms("Pagó USD 5.000.")
    assert "doce mil quinientos dólares" in normalize_spanish_tts_spoken_forms("Ahorré $12,500 y 12,500 dólares.")
    assert "cien por ciento" in normalize_spanish_tts_spoken_forms("Estaba 100% seguro - sin dudas.")
    cleaned = normalize_spanish_tts_spoken_forms("OP pagó $12,500 (100%) por 50/50 - *listo* #karma")
    for ch in ("/", "$", "%", "*", "#", "(", ")"):
        assert ch not in cleaned
    assert " - " not in cleaned


def test_qa_gate_rejects_truncated_update_block_and_missing_aita_opening() -> None:
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    scenes = [
        Scene(
            scene_id=1,
            chapter_title="Apertura",
            narration_text="Todo empezó el sábado pasado en la cena familiar sin ninguna pregunta de apertura.",
            visual_prompt="room",
            mood="tense",
        ),
        *[
            Scene(
                scene_id=i,
                chapter_title=f"Bloque {i}",
                narration_text='Hablaron en la sala. "No voy a ceder", dijo él. "Veremos", respondí.',
                visual_prompt="room",
                mood="tense",
            )
            for i in range(2, 5)
        ],
        Scene(
            scene_id=5,
            chapter_title="Actualizaciones",
            narration_text=(
                "Actualización: tres semanas después me llamó llorando porque perdió el crédito del banco. "
                "Segunda actualización, tres meses después: me mudé de ciudad y"
            ),
            visual_prompt="phone",
            mood="tense",
        ),
        Scene(
            scene_id=6,
            chapter_title="Cierre",
            narration_text="El karma siempre cobra en silencio. Déjame tu comentario, dale like y suscríbete.",
            visual_prompt="city",
            mood="calm",
        ),
    ]
    truncated = detect_confession_missing_updates(scenes, test_mode=False)
    assert truncated is not None
    assert "truncado" in truncated[1].lower()

    script = ScriptDocument(
        job_id="qa_aita_trunc_01",
        channel_id="confesiones_venganza_es",
        title="Mi cuñada quiso quedarse con mi casa",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )
    report = run_script_console_qa_gate(script, channel_cfg=cfg, blueprint=types.SimpleNamespace(), test_mode=False)
    cats = {f.category for f in report.findings if f.severity == "error"}
    assert "confession_missing_opening_question" in cats
    assert "confession_missing_updates" in cats


def _make_six_scene_confession(scene5_text: str, scene4_text: str | None = None) -> list[Scene]:
    s4 = scene4_text or (
        'El viernes llevé la carpeta con los comprobantes al estudio de la abogada. '
        '"Esto invalida el reclamo de Sofía por completo", me explicó ella con calma. '
        '"Perfecto, envíale la notificación hoy mismo", le respondí.'
    )
    return [
        Scene(
            scene_id=1,
            chapter_title="Apertura",
            narration_text=(
                "¿Soy el malo por retirar mi respaldo del alquiler después de descubrir que mi cuñada Sofía "
                "me robó el depósito? Okay, antes de que me juzguen, necesito contarles cómo empezó todo."
            ),
            visual_prompt="living room",
            mood="tense",
        ),
        Scene(
            scene_id=2,
            chapter_title="Contexto",
            narration_text=(
                'Tengo 32 años, trabajo como contador independiente y pagué la garantía del departamento '
                'durante tres años. "Te prometo que te devuelvo todo", me decía Sofía cada mes.'
            ),
            visual_prompt="desk",
            mood="tense",
        ),
        Scene(
            scene_id=3,
            chapter_title="Escalada",
            narration_text=(
                'El miércoles revisé el estado de cuenta y vi transferencias sin autorización. '
                '"Eso es dinero de la familia", me gritó Sofía. "No, eso está a mi nombre", le contesté.'
            ),
            visual_prompt="phone",
            mood="tense",
        ),
        Scene(
            scene_id=4,
            chapter_title="Jugada fría",
            narration_text=s4,
            visual_prompt="office",
            mood="tense",
        ),
        Scene(
            scene_id=5,
            chapter_title="Actualizaciones",
            narration_text=scene5_text,
            visual_prompt="apartment",
            mood="tense",
        ),
        Scene(
            scene_id=6,
            chapter_title="Cierre",
            narration_text=(
                "Cuando alguien abusa de tu confianza, los documentos hablan más fuerte que los gritos. "
                "Cuéntame en los comentarios qué habrías hecho tú, dale like y suscríbete."
            ),
            visual_prompt="city",
            mood="calm",
        ),
    ]


def test_confession_missing_updates_single_update_fails() -> None:
    """(a) Escena con 1 sola actualización -> falla `confession_missing_updates` (detectadas: 1/2)."""
    scenes = _make_six_scene_confession(
        "Sofía se quedó sin argumentos cuando llegó la carta documento. "
        "Actualización: tres semanas después perdió el contrato de alquiler y me llamó llorando para pedirme ayuda."
    )
    res = detect_confession_missing_updates(scenes, test_mode=False)
    assert res is not None
    sid, msg = res
    assert sid == 5
    assert "1/2" in msg


@pytest.mark.parametrize(
    ("first_marker", "second_marker"),
    [
        ("Actualización:", "Segunda actualización, tres meses después:"),
        ("Actualizacion,", "ultima actualizacion:"),
        ("Actualización.", "Nueva actualización:"),
        ("Actualización —", "Actualización final."),
        ("Primera actualización:", "Segunda actualización."),
        ("Actualización 1:", "Actualización 2 —"),
        ("ACTUALIZACION 1.", "ACTUALIZACION FINAL:"),
    ],
)
def test_confession_missing_updates_accepts_two_valid_variants(
    first_marker: str,
    second_marker: str,
) -> None:
    """(b) Escena con 2 variantes válidas (case-insensitive y tolerante a tildes/puntuación) -> pasa."""
    scene5 = (
        f"El trámite se cerró esa misma tarde sin escándalos. "
        f"{first_marker} dos semanas después Sofía perdió el crédito del banco y trató de culparme frente a todos. "
        f"{second_marker} ya pasaron tres meses, recuperé mi dinero y corté todo contacto con ella para siempre."
    )
    scenes = _make_six_scene_confession(scene5)
    assert detect_confession_missing_updates(scenes, test_mode=False) is None


def test_confession_missing_updates_no_double_count_single_segunda_actualizacion() -> None:
    """(c) Escena con 'Segunda actualización:' único -> cuenta 1 (no 2) y falla `confession_missing_updates`."""
    for single_header in (
        "Segunda actualización:",
        "Segunda actualización, tres meses después:",
        "Última actualización:",
        "Actualización final:",
    ):
        text = (
            f"Después de la reunión todo quedó en silencio. "
            f"{single_header} Sofía tuvo que mudarse a otro barrio y yo seguí adelante con mi vida tranquila."
        )
        markers = find_confession_update_markers(text)
        assert len(markers) == 1, f"Se esperaba 1 marcador para {single_header!r}, detectados: {[m.group(0) for m in markers]}"
        scenes = _make_six_scene_confession(text)
        res = detect_confession_missing_updates(scenes, test_mode=False)
        assert res is not None
        assert "1/2" in res[1]

    # Prosa normal con "actualización." al final de una oración no debe contarse como marcador
    prose_only = "Esperé una actualización. No recibí ninguna actualización, así que cerré el correo y me fui."
    assert find_confession_update_markers(prose_only) == []


def test_confession_missing_updates_triggers_scene_autorepair_with_cast_and_ngrams() -> None:
    """(d) `confession_missing_updates` dispara la reparación dedicada de Escena 5 en texto plano, con el texto
    actual, la cast bible y las 2 últimas oraciones de Escena 4 como contexto negativo."""
    cfg, _ = load_channel_config(REPO_ROOT / "channels" / "confesiones_venganza_es.yaml")
    # Aísla la reparación de Actualizaciones: el guion de ejemplo tiene ~18% de diálogo.
    cfg = cfg.model_copy(update={"script": cfg.script.model_copy(update={"min_dialogue_ratio": 0.12})})
    shared_ngram = "carpeta azul sobre escritorio madera"
    scene4_text = (
        f'El viernes dejé la {shared_ngram} frente a la abogada. '
        '"Esto anula el reclamo de Sofía", me dijo ella. "Envíalo hoy mismo", le respondí.'
    )
    scene5_broken = (
        f'Al día siguiente volví a ver la {shared_ngram} mientras esperaba noticias. '
        'Actualización: tres semanas después Sofía me llamó llorando. "Por favor ayúdame", me rogó. '
        '"Ya no puedo cubrir tus deudas", le dije con calma.'
    )
    scenes = _make_six_scene_confession(scene5_broken, scene4_text=scene4_text)
    script = ScriptDocument(
        job_id="qa_autorepair_updates_01",
        channel_id="confesiones_venganza_es",
        title="Mi cuñada Sofía intentó quedarse con mi depósito",
        language="es",
        target_duration_sec=1320,
        scenes=scenes,
    )
    cast_bible = CastBible(
        narrator_gender="male",
        narrator_role="contador independiente y titular del depósito",
        antagonist_name="Sofía",
        antagonist_relation="cuñada",
        supporting_characters=["la abogada"],
        core_asset_or_conflict="depósito y contrato de alquiler pagados por el narrador",
        scene_beats=["Apertura", "Contexto", "Escalada", "Jugada fría", "Actualizaciones", "Cierre"],
    )
    blueprint = ScriptBlueprint(
        working_topic="Mi cuñada Sofía intentó quedarse con mi depósito",
        era_and_setting="departamento actual",
        core_angle="Retiro frío del respaldo legal tras robo de depósito",
        tone_profile="investigative_documentary",
        fact_sheet=FactSheet(confirmed_facts=["Sofía usó el depósito sin permiso"]),
        visual_anchors=["departamento", "celular"],
        cast_bible=cast_bible,
        blocks=[
            BlueprintBlock(
                block_index=i,
                title=f"Bloque {i}",
                target_words=200,
                purpose="aftermath" if i == 5 else "rising_detail",
                beats=[f"Beat {i}"],
            )
            for i in range(1, 7)
        ],
    )

    captured_calls: list[dict[str, object]] = []

    class _FakeRepairProvider:
        def generate(self, *, system: str, prompt: str, json_schema: object = None, **kwargs: object) -> LLMResponse:
            captured_calls.append({"system": system, "prompt": prompt, "json_schema": json_schema})
            repaired = (
                "La notificación legal llegó esa misma tarde y Sofía se quedó sin margen para seguir mintiendo.\n\n"
                'Actualización: tres semanas después el propietario le rechazó la renovación y Sofía me llamó '
                'desesperada. "Perdóname, cometí un error enorme", me dijo llorando. '
                '"Las cuentas ya están claras y no voy a firmar nada más", le respondí con calma.\n\n'
                "Segunda actualización, tres meses después: recuperé cada peso del depósito, Sofía tuvo que "
                "mudarse a un cuarto compartido y yo bloqueé su número para seguir adelante en paz."
            )
            return LLMResponse(
                content=repaired,
                input_tokens=100,
                output_tokens=120,
                model="gemma3:12b",
                estimated_cost_usd=0.0,
            )

    repaired_script = enforce_script_deterministic_qa_gate(
        resolved_job_id="qa_autorepair_updates_01",
        script=script,
        channel_cfg=cfg,
        prompts_root=REPO_ROOT / "prompts",
        provider=_FakeRepairProvider(),  # type: ignore[arg-type]
        track=lambda resp: resp,
        temperature=0.7,
        configured_max_tokens=2000,
        blueprint=blueprint,
        test_mode=False,
    )

    assert len(captured_calls) == 1, "Debe disparar la auto-reparación sobre Escena 5 en 1 intento"
    sys_prompt = str(captured_calls[0]["system"])
    # Verifica que pasa el texto actual de la Escena 5 y los personajes de CAST_BIBLE
    assert "Ya no puedo cubrir tus deudas" in sys_prompt
    assert "Sofía" in sys_prompt
    assert captured_calls[0]["json_schema"] is None
    # Verifica que recibe el final de la Escena 4 con la regla de no repetir frases de 4+ palabras
    previous_tail = sys_prompt.split("NO REPITAS frases de 4 o más palabras", 1)[1].split("TEXTO ACTUAL", 1)[0]
    assert "Envíalo hoy mismo" in previous_tail
    # Verifica que la escena reparada pasa el validador determinista
    assert detect_confession_missing_updates(repaired_script.scenes, test_mode=False) is None
