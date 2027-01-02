"""Auditoría de coherencia narrativa de `confesiones_venganza`, con los textos reales de la prueba de 2 min `20270102_001`."""

from __future__ import annotations

import importlib
from pathlib import Path

import pytest
from pydantic import ValidationError

from src.confession_coherence import (
    CONFESSION_COHERENCE_CATEGORIES,
    align_narrator_gender,
    apply_confession_coherence_fixes,
    detect_confession_coherence_issues,
    find_block_coherence_issues,
    find_broken_dialogue,
    find_channel_contradictions,
    find_cliche_companies,
    find_cv_introductions,
    find_hook_repetition,
    find_illogical_discoveries,
    find_narrator_gender_mismatches,
    find_unintroduced_characters,
    fix_confession_text,
    repair_dialogue_attribution,
    validate_outline_leads,
)
from src.metadata_gen import validate_titles_individually
from src.models import (
    BlueprintBlock,
    CastBible,
    ConfessionLeads,
    ContemporaryConfessionOutline,
    FactSheet,
    FactSheetEntity,
    Scene,
    ScriptBlueprint,
    ScriptDocument,
)
from src.packaging_grounding import extract_script_facts, script_facts_prompt_vars
from src.script_guards import (
    _BLOCKING_QA_GATE_CATEGORIES,
    DeterministicQAGateError,
    enforce_script_qa_gate,
    format_cast_bible_prompt_block,
    run_script_console_qa_gate,
)
from src.utils import load_channel_config

stage_script = importlib.import_module("src.stages.01_script")
REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]

TITLE = "Mi hermana me humilló en mi cumpleaños, así respondí"
CAST = CastBible(
    protagonist_name="María",
    protagonist_gender="F",
    narrator_gender="female",
    narrator_role="ingeniera de 28 años, titular de la propiedad",
    antagonist_name="Ana",
    antagonist_gender="F",
    antagonist_relation="hermana mayor, abogada de 30 años",
    supporting_characters=["Carlos (amigo de Ana, 31 años, empresario)"],
    core_asset_or_conflict="la casa familiar",
)

# Literales del guion que aprobó el QA anterior con "0 error(es), 3 warning(s)".
REAL_SCENE_1 = (
    "¿Soy el malo por lo que hice cuando descubrí que mi hermana me humilló frente a todos mis invitados? Estaba "
    "emocionada, creía que sería una noche especial.\n\n"
    "Carlos siempre bromeaba con Ana diciendo que era demasiado competitiva conmigo; nunca pensé que llegaría tan lejos.\n\n"
    "Cuando todos estaban sentados a comer, y yo estaba haciendo un brindis por el nuevo año… "
    '[VOZ_FEMENINA]"Nadie vino por ti, solo vinieron por la comida gratis", me dijo Ana con una sonrisa burlona.'
)
REAL_SCENE_2 = (
    "Soy María, tengo veintiocho años y soy ingeniera en una empresa de construcción. Mi hermana es Ana, abogada en "
    "Abogados Gómez; siempre ha sido más ambiciosa que yo.\n\n"
    "Estaba en mi computadora revisando planos para un nuevo proyecto cuando Ana me llamó por WhatsApp. "
    '[VOZ_FEMENINA]"María, ¿tienes tiempo? Necesito tu opinión sobre algo", decía el mensaje con emojis de caritas '
    "sonrientes que nunca usa en persona.\n\n"
    "¿Qué te pasa? ¿Por qué eres tan hostil? insistió Ana."
)
GOOD_SCENE_1 = (
    "¿Soy la mala por apagar la música y echar a todos de mi propia fiesta? Mi hermana esperó a que yo levantara la copa. "
    '[VOZ_FEMENINA]"Nadie vino por ti, solo vinieron por la comida gratis", me dijo.'
)
GOOD_SCENE_2 = (
    'Ana lleva años llamándome igual. [VOZ_FEMENINA]"María, tú siempre exagerando", me dice cada vez que le reclamo algo. '
    "A mis veintiocho años, lo que más me dolía no era la burla. Como ingeniera paso la semana en obra para pagar la casa "
    "donde ella también creció.\n\n"
    "Esa tarde me escribió por WhatsApp. Mi amigo Carlos leyó el mensaje por encima de mi hombro. "
    '"No le contestes", me pidió.'
)


def _script(*texts: str, title: str = TITLE) -> ScriptDocument:
    return ScriptDocument(
        job_id="20270102_001",
        channel_id="confesiones_venganza_es",
        title=title,
        language="es",
        target_duration_sec=120,
        scenes=[
            Scene(scene_id=i, chapter_title=f"Parte {i}", narration_text=t, visual_prompt="departamento", mood="tenso")
            for i, t in enumerate(texts, start=1)
        ],
    )


def _blueprint(**overrides: object) -> ScriptBlueprint:
    fields: dict[str, object] = {
        "working_topic": TITLE,
        "era_and_setting": "departamento",
        "core_angle": "humillación en el cumpleaños",
        "tone_profile": "investigative_documentary",
        "fact_sheet": FactSheet(
            entities=[
                FactSheetEntity(name=name, type="person", verified_role_or_detail=detail)
                for name, detail in (
                    ("María", "María (narradora, 28 años, ingeniera)"),
                    ("Ana", "Ana (antagonista, hermana mayor)"),
                    ("Carlos", "Carlos (amigo de Ana, 31 años, empresario)"),
                )
            ]
        ),
        "visual_anchors": ["mesa"],
        "blocks": [BlueprintBlock(block_index=1, title="B", target_words=100, purpose="hook_paradox", beats=["x"])],
        "cast_bible": CAST,
    }
    return ScriptBlueprint.model_validate(fields | overrides)


def _categories(script: ScriptDocument, cast: CastBible | None = CAST) -> dict[int, set[str]]:
    found: dict[int, set[str]] = {}
    for issue in detect_confession_coherence_issues(script.scenes, cast, title=script.title):
        found.setdefault(issue.scene_id, set()).add(issue.category)
    return found


# --- El gate bloquea el guion real --------------------------------------------------------------------


def test_real_script_triggers_every_rule() -> None:
    assert _categories(_script(REAL_SCENE_1, REAL_SCENE_2)) == {
        1: {
            "confession_hook_repetition",
            "confession_gender_mismatch",
            "confession_illogical_hook",
            "confession_unintroduced_character",
            "confession_ambiguous_event",
            "confession_broken_dialogue",
        },
        2: {
            "confession_abrupt_introduction",
            "confession_cliche_company",
            "confession_channel_contradiction",
            "confession_broken_dialogue",
        },
    }


def test_every_rule_blocks() -> None:
    assert CONFESSION_COHERENCE_CATEGORIES <= _BLOCKING_QA_GATE_CATEGORIES
    assert CONFESSION_COHERENCE_CATEGORIES <= stage_script._CONFESSION_PLOT_CATEGORIES, "Cada regla tiene reparación"


@pytest.mark.parametrize("stage_label", ["PRE-TTS", "PRE-RENDER"])
def test_real_script_never_reaches_audio(stage_label: str) -> None:
    """`02_audio.py` y `03_video.py` corren este mismo par de funciones antes de sintetizar o renderizar."""
    report = run_script_console_qa_gate(_script(REAL_SCENE_1, REAL_SCENE_2), channel_cfg=CFG, blueprint=_blueprint())
    only_new = [f for f in report.errors if f.category in CONFESSION_COHERENCE_CATEGORIES]
    assert {f.category for f in only_new} == CONFESSION_COHERENCE_CATEGORIES
    report.findings[:] = only_new
    with pytest.raises(DeterministicQAGateError, match="confession_"):
        enforce_script_qa_gate("20270102_001", report, stage_label=stage_label)


def test_corrected_script_passes_the_audit() -> None:
    assert _categories(_script(GOOD_SCENE_1, GOOD_SCENE_2)) == {}


def test_other_channels_are_not_audited() -> None:
    cfg = load_channel_config("relatos_nocturnos_es", channels_dir=REPO_ROOT / "channels")[0]
    script = _script(REAL_SCENE_1, REAL_SCENE_2).model_copy(update={"channel_id": "relatos_nocturnos_es"})
    report = run_script_console_qa_gate(script, channel_cfg=cfg)
    assert not [f for f in report.findings if f.category in CONFESSION_COHERENCE_CATEGORIES]


# --- 1. Género ----------------------------------------------------------------------------------------


def test_outline_requires_the_leads_before_the_title() -> None:
    assert list(ContemporaryConfessionOutline.model_fields)[:5] == [
        "protagonist_name",
        "protagonist_gender",
        "antagonist_name",
        "antagonist_gender",
        "working_topic",
    ]
    with pytest.raises(ValidationError):
        ContemporaryConfessionOutline.model_validate({"working_topic": "x"})


@pytest.mark.parametrize(
    ("gender", "text", "fixed"),
    [
        ("F", "¿Soy el malo por irme? Me quedé helado.", "¿Soy la mala por irme? Me quedé helada."),
        ("M", "¿Soy la mala por irme? Estoy muy cansada.", "¿Soy el malo por irme? Estoy muy cansado."),
        ("F", "¿SOY EL MALO por irme?", "¿SOY LA MALA por irme?"),
        ("F", "¿Soy yo el malo? Me sentí completamente traicionado.", "¿Soy yo la mala? Me sentí completamente traicionada."),
    ],
)
def test_gender_is_detected_and_aligned(gender: str, text: str, fixed: str) -> None:
    assert find_narrator_gender_mismatches(text, gender)  # type: ignore[arg-type]
    assert align_narrator_gender(text, gender) == fixed  # type: ignore[arg-type]
    assert find_narrator_gender_mismatches(fixed, gender) == []  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "text",
    [
        'Mi hermano gritó: "¡Estoy cansado! ¿Soy el malo?".',
        "Fui solo a decirle la verdad y salí enseguida.",
        "Estoy demasiado cansada. Ana estaba furiosa y mi padre, callado.",
        "Me quedé con el vestido puesto.",
    ],
)
def test_gender_rule_ignores_dialogue_adverbs_and_other_people(text: str) -> None:
    assert find_narrator_gender_mismatches(text, "F") == []


def test_cast_bible_obeys_the_outline_and_recovers_carlos() -> None:
    leads = ConfessionLeads(protagonist_name="María", protagonist_gender="F", antagonist_name="Ana", antagonist_gender="F")
    generated = CastBible(
        narrator_gender="male",
        narrator_role="ingeniera",
        antagonist_name="Lucía",
        antagonist_relation="hermana",
        core_asset_or_conflict="casa",
        entities=[{"name": "Abogados Gómez", "role": "empleador"}, {"name": "Ana", "role": "antagonista"}],
    )
    cast = stage_script._apply_outline_cast(generated, _blueprint(confession_leads=leads))
    assert (cast.protagonist_name, cast.protagonist_gender, cast.narrator_gender) == ("María", "F", "female")
    assert (cast.antagonist_name, cast.antagonist_gender) == ("Ana", "F")
    assert cast.supporting_characters == ["Carlos (amigo de Ana, 31 años, empresario)"]
    assert [e.name for e in cast.entities] == ["Ana"]
    block = format_cast_bible_prompt_block(cast)
    assert "María" in block and "¿Soy la mala" in block and "femenino" in block
    minimal = stage_script._minimal_cast_bible(_blueprint(confession_leads=leads))
    assert minimal is not None and minimal.protagonist_gender == "F"


def test_old_cast_bible_without_leads_still_loads() -> None:
    cast = CastBible(
        narrator_gender="female", narrator_role="r", antagonist_name="Ana", antagonist_relation="hermana", core_asset_or_conflict="c"
    )
    assert "¿Soy la mala" in format_cast_bible_prompt_block(cast)


def test_titles_must_agree_with_the_narrator() -> None:
    facts = extract_script_facts(_script(GOOD_SCENE_1, GOOD_SCENE_2), cast_bible=CAST)
    assert script_facts_prompt_vars(facts)["aita_phrase"] == "¿Soy la mala"
    title = "¿Soy el malo por apagar la música después de que mi hermana me humilló en mi cumpleaños?"

    def _gender_errors(candidate: str) -> list[str]:
        errors = validate_titles_individually([candidate], CFG, script_facts=facts)
        return [e for e in errors.get(0, []) if "género" in e]

    assert _gender_errors(title)
    assert not _gender_errors(title.replace("el malo", "la mala"))


# --- 2. Gancho ----------------------------------------------------------------------------------------


def test_hook_cannot_repeat_the_card() -> None:
    assert find_hook_repetition(TITLE, REAL_SCENE_1) == ["hermana", "humillo"]
    assert find_hook_repetition(TITLE, GOOD_SCENE_1) == []
    # Solo el vínculo en común no alcanza.
    assert find_hook_repetition(TITLE, "¿Soy la mala por dejar a mi hermana en la calle?") == []


@pytest.mark.parametrize(
    ("text", "illogical"),
    [
        ("¿Soy la mala por lo que hice cuando descubrí que me humilló frente a todos?", True),
        ("Me enteré de que mi jefe me insultó en plena reunión.", True),
        ("Supe que mi primo me llamó inútil delante de mis hijos.", True),
        ("Descubrí que mi novia me engañaba.", False),
        ("Descubrí que mi jefe me insultaba a mis espaldas.", False),
        ("Mi hermana me humilló frente a todos.", False),
    ],
)
def test_illogical_discovery(text: str, illogical: bool) -> None:
    assert bool(find_illogical_discoveries(text)) is illogical


# --- 3. Presentación ----------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "is_cv"),
    [
        ("Soy María, tengo veintiocho años y soy ingeniera en una empresa de construcción.", True),
        ("Me llamo Pedro. Tengo 34 años. Trabajo en un banco.", True),
        (GOOD_SCENE_2, False),
        ("Me llamo Martín y trabajo como contador.", False),
    ],
)
def test_cv_introduction(text: str, is_cv: bool) -> None:
    assert bool(find_cv_introductions(text)) is is_cv


def test_cliche_companies() -> None:
    text = "Trabaja en Abogados Gómez, antes en Pérez & Asociados y en Estudio Contable García."
    assert find_cliche_companies(text) == ["Abogados Gómez", "Pérez & Asociados", "Estudio Contable García"]
    assert find_cliche_companies("El señor Gómez entró al Estudio Valderrama. Mi socia Ana Pérez lo siguió.") == []


# --- 4. Coherencia ------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "unknown"),
    [
        ("Carlos siempre bromeaba con eso.", ["Carlos"]),
        ("Mi hermana invitó a Carlos.", ["Carlos"]),
        ("La novia de Carlos me saludó.", ["Carlos"]),
        ("Mi amigo Carlos siempre bromeaba con eso.", []),
        ("Lo hizo delante de mi hermano Carlos haciendo muecas.", []),
        ("Carlos, un compañero de trabajo, me avisó.", []),
        ("Llamé a Carlos. Era mi vecino desde la infancia.", []),
        ("Entró el abogado, un hombre alto llamado Carlos Suárez.", []),
        ('"Carlos, ayúdame", le pedí a mi primo.', []),
    ],
)
def test_first_mention_says_who_the_character_is(text: str, unknown: list[str]) -> None:
    assert [name for _pos, name, _sentence in find_unintroduced_characters([text])] == unknown


def test_declared_antagonist_is_known_once_the_relation_was_told() -> None:
    assert find_unintroduced_characters(["Mi hermana llegó tarde. Ana ni me saludó. María, me dije, calma."], CAST) == []
    # Presentarlo recién en la escena siguiente no alcanza.
    late = ["Carlos se rió.", "Mi amigo Carlos me llamó."]
    assert [(pos, name) for pos, name, _ in find_unintroduced_characters(late)] == [(0, "Carlos")]


@pytest.mark.parametrize(
    ("text", "clashes"),
    [
        ('Ana me llamó por WhatsApp. "¿Tienes tiempo?", decía el mensaje con emojis.', True),
        ('Me escribió a medianoche. "Eres una egoísta", me dijo con la voz quebrada.', True),
        ('Ana me llamó por teléfono. "¿Tienes tiempo?", me dijo.', False),
        ('Ana me llamó por teléfono y no contesté. Después llegó un texto. "¿Tienes tiempo?", decía el mensaje.', False),
        ('Me escribió por WhatsApp. "¿Tienes tiempo?", decía el mensaje con emojis.', False),
        ("Me llamó exagerada. El mensaje era claro.", False),
    ],
)
def test_channel_contradiction(text: str, clashes: bool) -> None:
    assert bool(find_channel_contradictions(text)) is clashes


def test_new_year_toast_is_only_ambiguous_outside_new_year() -> None:
    def _has(text: str) -> bool:
        issues = find_block_coherence_issues(text, role="apertura", cast_bible=None)
        return "confession_ambiguous_event" in [category for category, _msg, _samples in issues]

    assert _has("Era mi cumpleaños e hicimos un brindis por el nuevo año.")
    assert not _has("Era mi cumpleaños e hicimos un brindis por un nuevo año de vida.")
    assert not _has("Era 31 de diciembre, casi mi cumpleaños, e hicimos un brindis por el nuevo año.")
    assert not _has("Hicimos un brindis por el nuevo año.")


@pytest.mark.parametrize(
    ("broken", "fixed"),
    [
        ("¿Sobre qué?, pregunté con calma.", '"¿Sobre qué?", pregunté con calma.'),
        ("¿Qué te pasa? ¿Por qué eres tan hostil? insistió Ana.", '"¿Qué te pasa? ¿Por qué eres tan hostil?", insistió Ana.'),
        ("[VOZ_FEMENINA] ¿De qué hablas?, preguntó.", '[VOZ_FEMENINA]"¿De qué hablas?", preguntó.'),
        ('Todos callaron… "Nadie vino por ti", me dijo Ana.', 'Todos callaron: "Nadie vino por ti", me dijo Ana.'),
        ('"Nadie vino por ti". dijo Ana.', '"Nadie vino por ti", dijo Ana.'),
        (
            '"María, sé objetiva", me presionó Ana. ¿Crees que esto es correcto? Me estaba probando.',
            '"María, sé objetiva", me presionó Ana. "¿Crees que esto es correcto?" Me estaba probando.',
        ),
    ],
)
def test_broken_dialogue_is_detected_and_repaired(broken: str, fixed: str) -> None:
    assert find_broken_dialogue(broken)
    assert repair_dialogue_attribution(broken) == fixed
    assert find_broken_dialogue(fixed) == []


@pytest.mark.parametrize(
    "text",
    [
        'Se acercó. "No vales nada", me dijo. "Ya lo veremos", le contesté.',
        'Me miró fijo: "No vales nada".',
        'Me llamó "exagerada" y respondí con un simple "gracias".',
        "¿Qué habría hecho otra persona? Me pregunté eso toda la noche.",
        '"Vete", me dijo. ¿Te imaginas lo que sentí?',
        '"A ver", dijo Ana, "explícame esto".',
    ],
)
def test_clean_dialogue_is_left_alone(text: str) -> None:
    assert find_broken_dialogue(text) == []
    assert repair_dialogue_attribution(text) == text


def test_unclosed_quote_blocks_and_is_not_guessed() -> None:
    text = 'Me gritó: "No vales nada. Salí de la casa.'
    assert find_broken_dialogue(text)
    assert repair_dialogue_attribution(text) == text


def test_voice_tag_without_a_line_blocks() -> None:
    """Corrida real `20270102_901`: la escena 1 terminó en la etiqueta, sin la frase de la hermana."""
    text = "Luego la vi entrar con esa sonrisa de siempre.\n\n[VOZ_FEMENINA]  "
    assert find_broken_dialogue(text)
    assert find_broken_dialogue(repair_dialogue_attribution(text)), "No se inventa la réplica: se reescribe"
    assert find_broken_dialogue('Me miró. [VOZ_FEMENINA] "Vete", me dijo.') == []


def test_dialogue_rewrite_is_fixed_before_being_judged(monkeypatch: pytest.MonkeyPatch) -> None:
    """La reparación que sube el diálogo no se descarta por una puntuación que se arregla sin LLM."""
    flat = " ".join(f"Esa noche revisé el recibo número {n} sentada en la cocina de mi casa." for n in range(12))
    scenes = _script(GOOD_SCENE_1, flat, GOOD_SCENE_2).scenes
    rewritten = flat + ' Ana llamó a la puerta… "Necesito que me abras ahora mismo", me dijo.'
    monkeypatch.setattr(stage_script, "_rewrite_confession_scene_dialogue", lambda *_a, **_k: rewritten)
    repaired = stage_script._repair_confession_global_dialogue(
        scenes,
        resolved_job_id="t",
        min_dialogue_ratio=0.5,
        cast_bible=CAST,
        language="es",
        prompts_root=REPO_ROOT / "prompts",
        provider=None,  # type: ignore[arg-type]
        track=lambda r: r,
        temperature=0.5,
        collect_findings=lambda items: detect_confession_coherence_issues(items, CAST, title=TITLE),
        max_scene_repairs=1,
    )
    changed = [sc.narration_text for sc, old in zip(repaired, scenes) if sc.narration_text != old.narration_text]
    assert changed == [rewritten.replace("puerta…", "puerta:")]


# --- Correcciones sin LLM -----------------------------------------------------------------------------


def test_safe_fixes_leave_only_what_needs_rewriting() -> None:
    script = _script(REAL_SCENE_1, REAL_SCENE_2, title="¿Soy el malo por echar a todos de mi cumpleaños?")
    fixed = apply_confession_coherence_fixes(script, CAST)
    assert fixed.title == "¿Soy la mala por echar a todos de mi cumpleaños?"
    first, second = (scene.narration_text for scene in fixed.scenes)
    assert first.startswith("¿Soy la mala por lo que hice")
    assert 'brindis por un nuevo año de vida: [VOZ_FEMENINA]"Nadie vino por ti' in first
    assert "Ana me escribió por WhatsApp" in second
    assert _categories(fixed.model_copy(update={"title": TITLE})) == {
        1: {"confession_hook_repetition", "confession_illogical_hook", "confession_unintroduced_character"},
        2: {"confession_abrupt_introduction", "confession_cliche_company"},
    }
    assert apply_confession_coherence_fixes(fixed, CAST) is fixed, "Idempotente"


def test_fix_does_not_touch_a_good_scene() -> None:
    assert fix_confession_text(GOOD_SCENE_2, role="acto_1", cast_bible=CAST, context=TITLE) == GOOD_SCENE_2


# --- Outline y prompts --------------------------------------------------------------------------------


def _outline(**overrides: object) -> ContemporaryConfessionOutline:
    fields: dict[str, object] = {
        "protagonist_name": "María",
        "protagonist_gender": "F",
        "antagonist_name": "Ana",
        "antagonist_gender": "F",
        "working_topic": TITLE,
        "setting": "departamento",
        "core_angle": "echó a todos de su fiesta",
        "characters": ["María (narradora, 28 años)", "Ana (hermana mayor)", "Carlos (amigo de Ana)"],
        "relationship": "hermanas",
        "conflict": "la casa familiar",
        "visual_anchors": ["mesa"],
        "blocks": [{"block_index": 1, "title": "B", "target_words": 100, "purpose": "hook_paradox", "beats": ["La fiesta"]}],
    }
    return ContemporaryConfessionOutline.model_validate(fields | overrides)


def test_outline_leads_are_validated_before_writing() -> None:
    assert validate_outline_leads(_outline()) == []
    for overrides, expected in (
        ({"protagonist_gender": "M"}, "protagonist_gender"),
        ({"working_topic": "¿Soy el malo por echar a todos?"}, "¿Soy la mala"),
        ({"antagonist_name": "Lucía"}, "antagonist_name"),
        ({"characters": ["María (narradora)", "Ana (hermana)", "Carlos"]}, "Carlos"),
        ({"conflict": "trabaja en Abogados Gómez"}, "Abogados Gómez"),
        ({"core_angle": "descubrió todo cuando descubrí que me humilló frente a todos"}, "ilógica"),
    ):
        assert any(expected in error for error in validate_outline_leads(_outline(**overrides))), expected


def test_prompts_have_no_fixed_gender() -> None:
    prompts = REPO_ROOT / "prompts"
    writer = (prompts / "01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    packaging = (prompts / "es/04_package_metadata_confesiones_venganza.md").read_text(encoding="utf-8")
    for text in (writer, packaging):
        assert "Soy el malo" not in text and "{{aita_phrase}}" in text
    assert "{{intro_card_title}}" in writer and "PRESENTACIÓN FLUIDA" in writer
    for name in ("01c_script_qa", "01f_script_preflight_qa", "01m_repair_scene_qa"):
        assert "{{cast_bible_block}}" in (prompts / f"{name}_confesiones_venganza.md").read_text(encoding="utf-8")
