"""Títulos, miniatura, descripción y capítulos de `confesiones_venganza` a partir del job real 20270102_001."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from PIL import Image, ImageStat

from src.metadata_gen import (
    CONFESIONES_MAX_TITLE_CHARS,
    ConfesionesCopyLLMOutput,
    ConfesionesReviewLLMOutput,
    _finalize_confesiones_titles,
    _generate_confesiones_copy,
    _order_titles_by_style,
    build_confesiones_description,
    compose_confesiones_titles,
    finalize_confesiones_chapter_titles,
    normalize_thumbnail_hooks,
    validate_confesiones_description,
    validate_thumbnail_hook,
    validate_titles_individually,
)
from src.models import CastBible, Chapter, Scene, ScriptDocument
from src.packaging_grounding import (
    ScriptFacts,
    chapter_sentence_case,
    detect_broken_infinitive,
    extract_script_facts,
    is_internal_chapter_label,
)
from src.providers.llm import LLMResponse
from src.thumbnails import (
    CONFESIONES_BG_MIN_LUMA,
    compute_confesiones_hook_font_size,
    grade_confesiones_background,
    render_thumbnail_html,
    score_confesiones_background,
)
from src.utils import load_channel_config

REPO_ROOT = Path(__file__).resolve().parents[1]
MODE = "confesiones_venganza"
TEMPLATES = REPO_ROOT / "templates" / "thumbnails"
SCENES = (
    (
        "Humillación en el cumpleaños",
        "Mi hermana me humilló frente a todos mis invitados. Compré el pastel de chocolate que a ella le gusta. "
        '"Nadie vino por ti, solo vinieron por la comida gratis", me dijo Ana con una sonrisa burlona. Apagué la música.',
    ),
    ("Edad, profesión y vínculo", "Soy María, tengo veintiocho años. Ana me llamó por WhatsApp. Respondí a regañadientes."),
    ("Escalada en las discusiones", "Ana me escribió de nuevo. Salí del departamento sin mirarla."),
    (
        "Prueba irrefutable y plan",
        "Revisé mis cuentas con manos temblorosas. Vi transferencias a Suiza: las fechas, los montos y la dirección IP de origen. "
        "Encargué una auditoría forense.",
    ),
    (
        "Ejecución del plan y consecuencias",
        "Inicié la denuncia ante el Colegio de Abogados. Le suspendieron la licencia. Ana perdió a sus clientes y "
        "tenía 48 horas para abandonar las instalaciones. Bloqueé su número esa misma noche.",
    ),
    ("Reflexión final", "Me siento aliviada. Guardé una captura de pantalla para después."),
)


def _script() -> ScriptDocument:
    return ScriptDocument(
        job_id="job_ctr",
        channel_id="confesiones_venganza_es",
        title="Mi hermana me humilló en mi cumpleaños, así respondí",
        language="es",
        target_duration_sec=600,
        scenes=[
            Scene(scene_id=i, chapter_title=title, narration_text=text, visual_prompt="casa", mood="tenso")
            for i, (title, text) in enumerate(SCENES, start=1)
        ],
    )


@pytest.fixture(scope="module")
def facts() -> ScriptFacts:
    bible = CastBible(
        narrator_gender="female",
        narrator_role="ingeniera",
        antagonist_name="Ana",
        antagonist_relation="hermana",
        supporting_characters=[],
        core_asset_or_conflict="humillación en el cumpleaños",
        scene_beats=["cumpleaños", "denuncia"],
    )
    return extract_script_facts(_script(), cast_bible=bible)


@pytest.fixture(scope="module")
def cfg() -> Any:
    return load_channel_config("confesiones_venganza_es", channels_dir=REPO_ROOT / "channels")[0]


# --- Títulos ------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("title", "reason"),
    [
        ("MI HERMANA ME HUMILLÓ EN MI CUMPLEAÑOS… Y CONSEGUIR PRUEBAS", "infinitivo suelto"),
        ("MI HERMANA ME HUMILLÓ… ASÍ QUE CONSEGUÍ LAS FECHAS Y LA DIRECCIÓN IP", "adelanta el giro"),
        ("Mi hermana me humilló y el Colegio de Abogados le quitó la licencia", "adelanta el giro"),
        ("ME HUMILLÓ EN MI CUMPLEAÑOS… Y ESTA VEZ NO ME CALLÉ", "sujeto claro"),
        ("¿Soy el malo por no perdonar a mi hermana?", "género"),
        ("¿Soy la mala por decirle 'No digas tonterías' a mi hermana?", "cita suelta"),
        ("Mi hermana me humilló frente a todos mis invitados en mi cumpleaños y esta vez no me callé", "excede el máximo"),
        ("MI HERMANA ME HUMILLÓ EN MI CUMPLEAÑOS Y... ¿Soy la mala?", "corta la frase"),
        ("MI HERmana me humilló en mi cumpleaños y no me callé", "español mal"),
    ],
)
def test_real_bad_titles_are_rejected(title: str, reason: str, facts: ScriptFacts, cfg: Any) -> None:
    errors = validate_titles_individually(["", "", title], cfg, script_facts=facts)
    assert any(reason in e for e in errors.get(2, [])), errors


@pytest.mark.parametrize(
    ("text", "broken"),
    [
        ("Mi hermana me humilló y guardar silencio", True),
        ("¿Soy la mala por denunciarla y dejarla sola?", False),
        ("Mi hermana arruinó mi cena familiar y mi hogar", False),
        ("Mi jefe me gritó y ayer renuncié", False),
    ],
)
def test_broken_infinitive(text: str, broken: bool) -> None:
    assert bool(detect_broken_infinitive(text)) is broken


def _copy(**overrides: Any) -> ConfesionesCopyLLMOutput:
    data: dict[str, Any] = {
        "title_harms": [
            "me humilló frente a mis invitados",
            "Mi hermana me avergonzó en mi cumpleaños.",
            "me expuso delante de todos",
            "apagué la música",  # el sujeto sería quien narra
            "me humilló con una sonrisa burlona",
            "me humilló frente a absolutamente todos los invitados de mi cumpleaños número veintiocho",
        ],
        "title_endings": [
            "y no esperaba mi respuesta", "Y mi calma, inesperada", "pero no me callé", "y se equivocó conmigo",
            "nada más", "y guardé silencio esa noche",
        ],
        "dilemmas": ["no perdonar a mi hermana", "apagar la música", "bloquear a mi hermana"],
        "hooks_consequence": ["PERDIÓ SUS CLIENTES", "SE QUEDÓ SIN NADA", "MÚSICA CESÓ"],
        "hooks_stakes": ["TENÍA 48 HORAS", "TENÍA 72 HORAS", "48 HORAS"],
        "hooks_reaction": ["NO ME QUEDÉ CALLADA", "SILENCIO", "BLOQUEÉ SU NÚMERO"],
        "description_line_1": "Mi hermana me humilló con una sonrisa burlona en pleno cumpleaños.",
        "description_line_2": "¿Qué hubieras hecho en mi lugar?",
        "chapter_titles": ["El pastel de chocolate", "EDAD, PROFECCIÓN Y VÍNCULO", "Salí sin mirarla"],
    }  # fmt: skip
    return ConfesionesCopyLLMOutput.model_validate({**data, **overrides})


def test_composed_titles_keep_subject_length_and_gender(facts: ScriptFacts, cfg: Any) -> None:
    titles = compose_confesiones_titles(_copy(), facts)
    stories = [t for t in titles if not t.startswith("¿")]
    assert stories and all(t.startswith("Mi hermana me ") and len(t) <= CONFESIONES_MAX_TITLE_CHARS for t in stories)
    assert not any("inesperada" in t or "veintiocho" in t for t in stories)
    assert "¿Soy la mala por no perdonar a mi hermana?" in titles

    final = _finalize_confesiones_titles(
        _order_titles_by_style(titles), channel_cfg=cfg, blueprint=None, script_facts=facts,
        prompts_dir=REPO_ROOT / "prompts", alternatives=titles,
    )  # fmt: skip
    assert len(set(final)) == 5
    assert "…" in final[0] and final[4].startswith("¿Soy la mala por")
    assert validate_titles_individually(final, cfg, script_facts=facts) == {}


def test_reserve_titles_alone_fill_the_five_slots(facts: ScriptFacts, cfg: Any) -> None:
    final = _finalize_confesiones_titles(
        ["ME HUMILLÓ EN MI CUMPLEAÑOS… Y CONSEGUIR PRUEBAS"], channel_cfg=cfg, blueprint=None, script_facts=facts,
        prompts_dir=REPO_ROOT / "prompts",
    )  # fmt: skip
    assert len(set(final)) == 5 and validate_titles_individually(final, cfg, script_facts=facts) == {}


class _ProseLLM:
    def __init__(self, *outputs: Any) -> None:
        self.outputs = list(outputs)

    def generate(self, system: str, prompt: str, **_: Any) -> LLMResponse:
        assert "{{" not in system
        return LLMResponse(
            content=self.outputs.pop(0), input_tokens=1, output_tokens=1, model="fake", estimated_cost_usd=0.0
        )


def _run_copy(llm: _ProseLLM, facts: ScriptFacts, cfg: Any) -> Any:
    return _generate_confesiones_copy(
        llm, prompts_dir=REPO_ROOT / "prompts", language="es", script=_script(), channel_cfg=cfg, blueprint=None,
        script_facts=facts,
    )  # fmt: skip


def test_copy_stage_keeps_only_reviewed_titles_and_one_hook_of_each_kind(facts: ScriptFacts, cfg: Any) -> None:
    review = ConfesionesReviewLLMOutput(best_titles=[2, 1, 99], best_hooks=[], description_ok=True)
    copy = _run_copy(_ProseLLM(_copy(), review), facts, cfg)
    assert len(copy.titles) == 2
    assert copy.hooks[:3] == ["PERDIÓ SUS CLIENTES", "TENÍA 48 HORAS", "NO ME QUEDÉ CALLADA"]
    assert not {"MÚSICA CESÓ", "TENÍA 72 HORAS", "48 HORAS", "SILENCIO"} & set(copy.hooks)
    assert copy.description.startswith("Mi hermana me humilló")
    assert copy.chapters == {0: "El pastel de chocolate", 2: "Salí sin mirarla"}


def test_copy_stage_discards_a_badly_written_description_and_survives_failures(facts: ScriptFacts, cfg: Any) -> None:
    review = ConfesionesReviewLLMOutput(best_titles=[1], best_hooks=[1], description_ok=False)
    assert _run_copy(_ProseLLM(_copy(), review), facts, cfg).description is None
    assert _run_copy(_ProseLLM(_copy()), facts, cfg).titles  # sin revisión quedan las reglas
    assert _run_copy(_ProseLLM(), facts, cfg) is None


# --- Hooks --------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("hook", "ok"),
    [
        ("TENÍA 48 HORAS", True),
        ("NO LO VIO VENIR", True),
        ("SE QUEDÓ SIN NADA", True),
        ("MI HERMANA ME HUMILLÓ", False),  # repite el título
        ("HUMILLÓ EN CUMPLEAÑOS", False),
        ("DIRECCIÓN IP DE ORIGEN", False),
        ("DESCUBRÍ ALGO SHOCKANTE", False),
        ("ANA PERDIÓ CLIENTES", False),
        ("250 MIL", False),
        ("SE QUEDÓ", False),
    ],
)
def test_hook_complements_the_title(hook: str, ok: bool, facts: ScriptFacts) -> None:
    title = "Mi hermana me humilló en mi cumpleaños… Y NO ESPERABA MI RESPUESTA"
    errors = validate_thumbnail_hook(hook, title=title, language="es", channel_mode=MODE, script_facts=facts)
    assert (errors == []) is ok, errors


def test_missing_hooks_never_repeat_the_same_text(facts: ScriptFacts) -> None:
    hooks = normalize_thumbnail_hooks(
        [], title_options=["Mi hermana me humilló en mi cumpleaños"], story_title=facts.premise, language="es",
        channel_mode=MODE, script_facts=facts,
    )  # fmt: skip
    assert len(set(hooks)) == 3 and "ASÍ RESPONDÍ" not in hooks


# --- Descripción y capítulos --------------------------------------------------------------------------


def test_description_order_is_hook_chapters_hashtags_credits_notice(facts: ScriptFacts) -> None:
    raw = (
        "Aviso: historia de ficción.\nMi hermana me humilló en mi cumpleaños.\n¿Soy el malo por responder?\n\n#Familia #CumpleañosHúmedos"
    )
    text = build_confesiones_description(raw, [Chapter(start_sec=0, title="El pastel"), Chapter(start_sec=61, title="La llamada")], script_facts=facts)
    lines = text.splitlines()
    assert lines[:2] == ["Mi hermana me humilló en mi cumpleaños.", "¿Soy la mala por responder?"]
    order = [text.index(part) for part in ("00:00 El pastel", "01:01 La llamada", "#Familia", "Créditos:", "Aviso:")]
    assert order == sorted(order)
    assert "ficción" in lines[-1] and text.count("ficción") == 1
    assert 3 <= text.count("#") <= 5 and "Húmedos" not in text


@pytest.mark.parametrize(
    "line",
    [
        "Me vi obligada a humillar a todos en mi cumpleaños.",  # sin sujeto claro
        "Mi hermana me humilló y perdió su licencia.",
        "Mi hermana Ana me humilló en mi cumpleaños.",
    ],
)
def test_description_rejects_spoilers_names_and_missing_subject(line: str, facts: ScriptFacts) -> None:
    assert validate_confesiones_description(f"{line}\n¿Exageré?\n\n#A1 #B2 #C3", script_facts=facts)


@pytest.mark.parametrize("label", [title for title, _ in SCENES[1:]] + ["EDAD, PROFECCIÓN Y VÍNCULO", "Consecuencias"])
def test_internal_labels_are_banned(label: str) -> None:
    assert is_internal_chapter_label(label)


def test_chapters_replace_internal_labels_with_scene_facts(facts: ScriptFacts) -> None:
    titles = finalize_confesiones_chapter_titles(_script(), {1: "LA LLAMADA POR WHATSAPP"}, facts)
    assert titles[0] == "Humillación en el cumpleaños" and titles[1] == "La llamada por WhatsApp"
    assert len(titles) == len(SCENES) == len(set(titles))
    for title in titles:
        assert not is_internal_chapter_label(title) and not title.isupper()
        assert not any(word in title.casefold() for word in ("licencia", "denuncia", "forense", "transferencias", "ana "))


def test_sentence_case_keeps_proper_names() -> None:
    assert chapter_sentence_case("EL VIAJE A SUIZA", frozenset({"Suiza"})) == "El viaje a Suiza"
    assert chapter_sentence_case("La Llamada Perdida.") == "La llamada perdida"


# --- Fondo y plantillas -------------------------------------------------------------------------------


def _checker(a: tuple[int, int, int], b: tuple[int, int, int]) -> Image.Image:
    img = Image.new("RGB", (320, 180), a)
    for x in range(0, 320, 40):
        for y in range(0, 180, 40):
            if (x + y) // 40 % 2:
                img.paste(b, (x, y, x + 40, y + 40))
    return img


def test_bright_frames_win_and_dark_ones_are_lifted() -> None:
    tunnel, sky = _checker((40, 26, 10), (62, 40, 16)), _checker((40, 170, 230), (250, 210, 60))
    assert score_confesiones_background(sky) > score_confesiones_background(tunnel) + 1.0
    for image in (tunnel, sky):
        assert ImageStat.Stat(grade_confesiones_background(image).convert("L")).mean[0] >= CONFESIONES_BG_MIN_LUMA


@pytest.mark.parametrize("template", ["dastories_high_contrast", "template_reddit_card", "template_split_drama"])
def test_templates_do_not_blur_or_darken_the_background(template: str) -> None:
    css = (TEMPLATES / f"{template}.html").read_text(encoding="utf-8")
    assert "blur(" not in css and "brightness(" not in css


def test_short_hooks_fill_the_frame_and_numbers_keep_their_unit() -> None:
    assert compute_confesiones_hook_font_size("NO LO VIO VENIR", max_px=190, box=(690, 600)) >= 150
    html = render_thumbnail_html(
        TEMPLATES / "dastories_high_contrast.html",
        image_data_uri="data:image/png;base64,AAAA",
        hook_text="LE DIERON 48 HORAS",
        accent_color="#FFE600",
        quote_text="Nadie vino por ti",
    )
    assert '<span class="hook-highlight">48&nbsp;HORAS</span>' in html and "Nadie vino por ti</div>" in html
