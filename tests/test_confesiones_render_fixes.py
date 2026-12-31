"""Tests unitarios para los 4 fixes de `Confesiones de Venganza`:
1. Sanitización común pre-TTS y pre-subtítulos (fix de `☐`, emojis, `#` -> 'Número.', `*`, `_`, `~`, `[...]`, `?.` -> `?`, `!.` -> `!`).
2. Rediseño de tarjeta `MENSAJE RECIBIDO`/`MENSAJE ENVIADO` (solo citas literales reales, sin congelar narrador ni inventar citas) y transición `fadeblack` (cero solapamiento).
3. Reglas de línea causal estricta, prohibición de emojis/hashtags/`#` y no cortar enumeraciones con puntos falsos en prompts.
4. Pausas ágiles en `channels/confesiones_venganza_es.yaml` (0.25–0.40s intra-escena, 0.70–0.90s entre escenas).
"""

from __future__ import annotations

import math
import struct
import wave
from pathlib import Path
from unittest.mock import patch

from PIL import Image, ImageChops, ImageStat

from src.audio_master import TTS_SAMPLE_RATE, segment_narration_for_pauses
from src.models import Scene, ScriptDocument, TimestampsDocument, WordTimestamp
from src.subtitles import compile_ass_subtitles, compile_srt_captions, sanitize_subtitle_timestamps
from src.tts_text_normalizer import (
    sanitize_display_text,
    sanitize_pre_tts_text,
    sanitize_unicode_and_symbols_common,
)
from src.utils import load_channel_config
from src.video_render import render_atmosphere_video
from src.visual_scenes import (
    extract_confession_chat_card_data,
    render_confesiones_scene_plate,
)


def _make_short_wav(path: Path, *, duration_sec: float = 10.0, sr: int = TTS_SAMPLE_RATE) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(sr * duration_sec)
    amp = int(32767 * 0.15)
    samples = [int(amp * math.sin(2.0 * math.pi * 220.0 * (i / sr))) for i in range(n)]
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(struct.pack(f"<{n}h", *samples))
    return path


# ---------------------------------------------------------------------------
# 1. Sanitización común pre-TTS y pre-subtítulos (`☐`, emojis, `#`, `?.`, `!.`)
# ---------------------------------------------------------------------------


def test_common_sanitizer_strips_broken_glyphs_emojis_hashes_and_punct_collisions() -> None:
    raw = "☐ Recibí el paquete 📦🔥 con #venganza y un # suelto ~raro~ [pausa] ¿en serio?. ¡Sí!."

    common_clean = sanitize_unicode_and_symbols_common(raw)
    assert "☐" not in common_clean
    assert "📦" not in common_clean
    assert "🔥" not in common_clean
    assert "#" not in common_clean
    assert "~" not in common_clean
    assert "[" not in common_clean and "]" not in common_clean
    assert "?." not in common_clean and "!." not in common_clean
    assert "¿en serio?" in common_clean
    assert "¡Sí!" in common_clean

    pre_tts = sanitize_pre_tts_text(raw, language="es")
    assert "#" not in pre_tts
    assert "Número" not in pre_tts and "número" not in pre_tts
    assert "☐" not in pre_tts and "📦" not in pre_tts
    assert "?." not in pre_tts and "!." not in pre_tts

    display = sanitize_display_text(raw, language="es")
    assert "☐" not in display and "📦" not in display and "🔥" not in display
    assert "#" not in display
    assert "¿en serio?" in display and "¡Sí!" in display
    # Preservamos `#01` en tarjetas documentales de display
    assert sanitize_display_text("EXPEDIENTE #01", language="es") == "EXPEDIENTE #01"


def test_subtitle_sanitizer_removes_unsupported_glyphs_and_hashes(tmp_path: Path) -> None:
    ts = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="☐", start_ms=0, end_ms=100, probability=0.9),
            WordTimestamp(word="#", start_ms=100, end_ms=200, probability=0.9),
            WordTimestamp(word="Hola🔥", start_ms=200, end_ms=500, probability=0.99),
            WordTimestamp(word="¿listo?.", start_ms=500, end_ms=900, probability=0.99),
        ],
    )
    cleaned = sanitize_subtitle_timestamps(ts)
    words = [w.word for w in cleaned.words]
    assert words == ["Hola", "¿listo?"]

    ass_path = tmp_path / "clean.ass"
    srt_path = tmp_path / "clean.srt"
    compile_ass_subtitles(ts, {"karaoke": False}, ass_path, channel_mode="confesiones_venganza")
    compile_srt_captions(ts, srt_path, channel_mode="confesiones_venganza")
    for p in (ass_path, srt_path):
        content = p.read_text(encoding="utf-8")
        assert "☐" not in content
        assert "🔥" not in content
        assert "#" not in content
        assert "?." not in content


# ---------------------------------------------------------------------------
# 2. Componente visual `MENSAJE RECIBIDO` / `MENSAJE ENVIADO` + transición `fadeblack`
# ---------------------------------------------------------------------------


def test_confesiones_chat_card_only_renders_for_real_verbatim_quotes_and_respects_direction() -> None:
    # A) Escena con mensaje recibido citado -> muestra MENSAJE RECIBIDO con la cita literal
    badge_in, body_in, is_chat_in = extract_confession_chat_card_data(
        'El martes me llegó un WhatsApp de Sofía diciendo: "Ya cambié la cerradura, no vengas".',
        chapter_title="El aviso",
    )
    assert is_chat_in is True
    assert badge_in == "MENSAJE RECIBIDO"
    assert body_in == "«Ya cambié la cerradura, no vengas»"

    # B) Escena con mensaje enviado citado -> muestra MENSAJE ENVIADO
    badge_out, body_out, is_chat_out = extract_confession_chat_card_data(
        'Esa noche le escribí por WhatsApp: "El contrato está a mi nombre y ya notifiqué al consorcio".',
        chapter_title="Mi respuesta",
    )
    assert is_chat_out is True
    assert badge_out == "MENSAJE ENVIADO"
    assert body_out == "«El contrato está a mi nombre y ya notifiqué al consorcio»"

    # C) Escena que menciona WhatsApp pero SIN cita literal -> NUNCA muestra MENSAJE RECIBIDO ni la primera frase del narrador
    badge_noq, body_noq, is_chat_noq = extract_confession_chat_card_data(
        "El miércoles a las 18:30 revisé los mensajes de WhatsApp y guardé todas las capturas en una carpeta.",
        chapter_title="Las pruebas",
    )
    assert is_chat_noq is False
    assert badge_noq == "MIÉRCOLES · 18:30"
    assert body_noq is None

    # D) Segmento subsecuente de la misma escena (`suppress_chat_card=True`) -> oculta la caja de chat
    badge_sup, body_sup, is_chat_sup = extract_confession_chat_card_data(
        'Me llegó su mensaje de WhatsApp: "No hace falta que vengas mañana".',
        chapter_title="El aviso",
        suppress_chat_card=True,
    )
    assert is_chat_sup is False
    assert badge_sup == "EL AVISO"
    assert body_sup is None


def test_confesiones_render_uses_fadeblack_and_suppresses_repeated_chat_cards(tmp_path: Path) -> None:
    audio = _make_short_wav(tmp_path / "conf_long.wav", duration_sec=28.0)
    script = ScriptDocument(
        job_id="conf_fadeblack_01",
        channel_id="confesiones_venganza_es",
        title="Mi cuñada intentó quedarse con mi departamento",
        language="es",
        target_duration_sec=28,
        scenes=[
            Scene(
                scene_id=1,
                chapter_title="El mensaje",
                narration_text='El martes recibí un WhatsApp que decía: "Ya cambié la cerradura y no vas a entrar".',
                visual_prompt="Departamento nocturno",
                mood="tense",
            )
        ],
    )

    captured_transitions: list[str] = []
    captured_suppress_flags: list[bool] = []

    import src.video_render as vr

    orig_compose = vr._compose_crossfaded_segments
    orig_render_plate = vr.render_confesiones_scene_plate

    def _spy_compose(*args, **kwargs):
        captured_transitions.append(str(kwargs.get("xfade_transition", "fade")))
        return orig_compose(*args, **kwargs)

    def _spy_plate(*args, **kwargs):
        captured_suppress_flags.append(bool(kwargs.get("suppress_chat_card", False)))
        return orig_render_plate(*args, **kwargs)

    with (
        patch.object(vr, "_compose_crossfaded_segments", side_effect=_spy_compose),
        patch.object(vr, "render_confesiones_scene_plate", side_effect=_spy_plate),
    ):
        res = render_atmosphere_video(
            audio,
            tmp_path / "conf_out.mp4",
            loops_dir=tmp_path / "empty_loops",
            resolution="640x360",
            fps=15,
            test_mode=True,
            encoder="libx264",
            channel_mode="confesiones_venganza",
            script=script,
        )

    assert res.output_path.is_file()
    assert captured_transitions == ["fadeblack"]
    # Escena 1 tiene varios segmentos: solo el primero puede mostrar la tarjeta de chat, los siguientes la suprimen
    assert len(captured_suppress_flags) >= 2
    assert captured_suppress_flags[0] is False
    assert all(flag is True for flag in captured_suppress_flags[1:])

    # Además verificamos visualmente que una placa con chat difiere de la misma con `suppress_chat_card=True`
    p_chat = render_confesiones_scene_plate(
        tmp_path / "p_chat.png",
        scene_index=0,
        scene_text='El martes recibí un WhatsApp que decía: "Ya cambié la cerradura".',
        chapter_title="El mensaje",
        suppress_chat_card=False,
        width=640,
        height=360,
    )
    p_hdr = render_confesiones_scene_plate(
        tmp_path / "p_hdr.png",
        scene_index=0,
        scene_text='El martes recibí un WhatsApp que decía: "Ya cambié la cerradura".',
        chapter_title="El mensaje",
        suppress_chat_card=True,
        width=640,
        height=360,
    )
    with Image.open(p_chat) as ic, Image.open(p_hdr) as ih:
        assert ImageStat.Stat(ImageChops.difference(ic, ih)).mean[0] > 1.0


# ---------------------------------------------------------------------------
# 3. Prompts: línea causal estricta, sin emojis/hashtags/`#` ni cortes falsos
# ---------------------------------------------------------------------------


def test_confesiones_prompts_enforce_causal_chain_and_forbid_emojis_and_hashes() -> None:
    cast_bible_p = Path("prompts/01_cast_bible_confesiones_venganza.md").read_text(encoding="utf-8")
    outline_p = Path("prompts/01a_outline_confesiones_venganza.md").read_text(encoding="utf-8")
    writer_p = Path("prompts/01b_block_writer_confesiones_venganza.md").read_text(encoding="utf-8")
    qa_p = Path("prompts/01c_script_qa_confesiones_venganza.md").read_text(encoding="utf-8")

    assert "LÍNEA CAUSAL" in cast_bible_p
    assert "LÍNEA CAUSAL" in outline_p
    assert "LÍNEA CAUSAL" in writer_p
    assert "línea causal" in qa_p.lower()

    assert "emojis" in writer_p.lower()
    assert "hashtags" in writer_p.lower()
    assert "`#`" in writer_p
    assert "enumeraciones" in writer_p.lower()


# ---------------------------------------------------------------------------
# 4. Ritmo de pausas en audio (`channels/confesiones_venganza_es.yaml`)
# ---------------------------------------------------------------------------


def test_confesiones_audio_pause_ranges_are_snappy_for_reddit_story_pacing() -> None:
    cfg, _ = load_channel_config(Path("channels/confesiones_venganza_es.yaml"))
    assert cfg.tts.sentence_pause_ms_range == (250, 400)
    assert cfg.tts.scene_pause_ms_range == (700, 900)

    segments = segment_narration_for_pauses(
        "Abrí la puerta despacio. La caja seguía ahí en el pasillo. Saqué el teléfono y saqué una foto.",
        pacing_profile=cfg.tts.pacing_profile,
        sentence_pause_ms_range=cfg.tts.sentence_pause_ms_range,
        paragraph_pause_ms_range=cfg.tts.paragraph_pause_ms_range,
    )
    assert len(segments) == 3
    # Las pausas entre oraciones intra-escena deben ser ágiles (~0.20–0.42s, nunca pausas largas > 0.5s)
    for _, pause_ms in segments[:-1]:
        assert 180 <= pause_ms <= 420
