"""Tests unitarios para sanitización monotónica de cues `.ass`/`.srt` (patrón +150ms en confesiones)
y recuperación de huecos activos sin subtítulos (> 2.0s con audio > -35 dBFS).
"""

from __future__ import annotations

import math
import wave
from pathlib import Path

import numpy as np

from src.media_qa_gate import parse_subtitle_cues, run_subtitles_qa_gate
from src.models import Scene, SceneTiming, ScriptDocument, TimestampsDocument, WordTimestamp
from src.subtitles import (
    CONFESIONES_SUBTITLE_END_PADDING_MS,
    DOCUMENTARY_SUBTITLE_STYLE,
    _run_whisper_transcribe,
    compile_ass_subtitles,
    compile_srt_captions,
    find_active_audio_subtitle_gaps,
    normalize_subtitle_file,
    recover_active_audio_subtitle_gaps,
    sanitize_cue_timings_monotonic,
)


def _write_active_sine_wav(path: Path, duration_sec: float, *, amplitude: float = 0.15, sample_rate: int = 16000) -> Path:
    """Genera un WAV mono PCM 16-bit con señal activa (~ -19.5 dBFS > -35 dBFS)."""
    n_samples = int(round(duration_sec * sample_rate))
    t = np.arange(n_samples, dtype=np.float64) / float(sample_rate)
    signal = amplitude * np.sin(2.0 * math.pi * 220.0 * t)
    pcm = np.clip(np.round(signal * 32767.0), -32768, 32767).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())
    return path


def test_confesiones_150ms_padding_never_produces_overlapping_cues_in_ass_or_srt(tmp_path: Path) -> None:
    """Reproduce el caso exacto de confesiones (`665500ms` y `694760ms` con `+150ms` de padding):
    ni `.ass` (karaoke ni limpio) ni `.srt` deben emitir jamás cues solapados ni de duración <= 0."""
    assert CONFESIONES_SUBTITLE_END_PADDING_MS == 150

    # Palabras colapsadas exactamente en 665500ms y 694760ms (el escenario que disparaba +150ms -> 665650 / 694910)
    words = [
        WordTimestamp(word="Antes", start_ms=661000, end_ms=661300, probability=0.95),
        WordTimestamp(word="del", start_ms=661300, end_ms=661450, probability=0.95),
        WordTimestamp(word="cierre.", start_ms=661450, end_ms=661650, probability=0.95),
        # Dos grupos completos iniciando exactamente en 665500ms
        WordTimestamp(word="Cuando", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="abrí", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="el", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="correo", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="oficial.", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="Vi", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="su", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="firma", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="al", start_ms=665500, end_ms=665500, probability=0.8),
        WordTimestamp(word="pie.", start_ms=665500, end_ms=665500, probability=0.8),
        # Otro punto colapsado en 694760ms
        WordTimestamp(word="Nadie", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="esperaba", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="esa", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="respuesta.", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="Todo", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="cambió", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="esa", start_ms=694760, end_ms=694760, probability=0.8),
        WordTimestamp(word="noche.", start_ms=694760, end_ms=694760, probability=0.8),
    ]
    ts = TimestampsDocument(language="es", words=words)

    ass_clean = tmp_path / "04_subtitles_clean.ass"
    ass_karaoke = tmp_path / "04_subtitles_karaoke.ass"
    srt_path = tmp_path / "05_captions.srt"

    compile_ass_subtitles(ts, DOCUMENTARY_SUBTITLE_STYLE, ass_clean, channel_mode="confesiones_venganza")
    compile_ass_subtitles(ts, None, ass_karaoke, channel_mode="confesiones_venganza")
    compile_srt_captions(ts, srt_path, channel_mode="confesiones_venganza")

    for sub_file in (ass_clean, ass_karaoke, srt_path):
        cues = parse_subtitle_cues(sub_file)
        assert len(cues) >= 3
        for idx, cue in enumerate(cues):
            assert cue.end_ms > cue.start_ms, f"{sub_file.name} cue #{cue.index} duración <= 0"
            if idx > 0:
                prev = cues[idx - 1]
                assert cue.start_ms >= prev.end_ms, (
                    f"{sub_file.name} cue #{cue.index} solapado: {cue.start_ms}ms < {prev.end_ms}ms"
                )

    # Debe pasar el Subtitles QA Gate sin errores de solapamiento ni inversión
    report = run_subtitles_qa_gate(ass_clean, srt_path, check_audio_gaps=False)
    assert report.ok
    report_k = run_subtitles_qa_gate(ass_karaoke, check_audio_gaps=False)
    assert report_k.ok


def test_sanitize_cue_timings_monotonic_sorts_and_enforces_min_gap_and_positive_duration() -> None:
    """Ordena cues desordenados, elimina solapamientos y respeta margen mínimo sin duraciones <= 0."""
    raw = [
        (2000, 2150, "C"),
        (1000, 1400, "A"),
        (1350, 1350, "B"),  # solapado y duración 0
        (2000, 2000, "D"),  # empatado con C
    ]
    sanitized = sanitize_cue_timings_monotonic(raw, min_gap_ms=15, min_duration_ms=80, quantize_ms=1)
    assert [p for _, _, p in sanitized] == ["A", "B", "C", "D"]
    for i, (s, e, _) in enumerate(sanitized):
        assert e - s >= 80
        if i > 0:
            assert s >= sanitized[i - 1][1] + 15


def test_recover_active_audio_subtitle_gaps_via_slice_retranscription(tmp_path: Path) -> None:
    """Un hueco > 2.0s con audio activo (> -35 dBFS) dispara re-transcripción solo del rango
    del hueco, rellena los subtítulos y aprueba `run_subtitles_qa_gate(check_audio_gaps=True)`."""
    wav_path = _write_active_sine_wav(tmp_path / "03_voice_clean.wav", duration_sec=8.0)
    script = ScriptDocument(
        job_id="20261231_gap_retranscribe",
        channel_id="confesiones_venganza_es",
        title="La cláusula oculta",
        language="es",
        target_duration_sec=8,
        scenes=[
            Scene(
                scene_id=1,
                narration_text=(
                    "Abrí la carpeta azul sobre la mesa. "
                    "Dentro estaba el contrato firmado por mi cuñada el lunes. "
                    "Guardé una copia en mi teléfono."
                ),
                visual_prompt="Escritorio moderno",
                mood="tense",
            )
        ],
    )

    # Whisper omitió el segmento intermedio (1.6s -> 6.0s = 4.4s de hueco con audio activo)
    raw_with_gap = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="Abrí", start_ms=100, end_ms=350, probability=0.95),
            WordTimestamp(word="la", start_ms=360, end_ms=500, probability=0.95),
            WordTimestamp(word="carpeta", start_ms=510, end_ms=900, probability=0.95),
            WordTimestamp(word="azul", start_ms=910, end_ms=1150, probability=0.95),
            WordTimestamp(word="sobre", start_ms=1160, end_ms=1350, probability=0.95),
            WordTimestamp(word="la", start_ms=1360, end_ms=1450, probability=0.95),
            WordTimestamp(word="mesa.", start_ms=1460, end_ms=1600, probability=0.95),
            WordTimestamp(word="Guardé", start_ms=6000, end_ms=6350, probability=0.95),
            WordTimestamp(word="una", start_ms=6360, end_ms=6550, probability=0.95),
            WordTimestamp(word="copia", start_ms=6560, end_ms=6900, probability=0.95),
            WordTimestamp(word="en", start_ms=6910, end_ms=7050, probability=0.95),
            WordTimestamp(word="mi", start_ms=7060, end_ms=7250, probability=0.95),
            WordTimestamp(word="teléfono.", start_ms=7260, end_ms=7800, probability=0.95),
        ],
    )

    assert find_active_audio_subtitle_gaps(raw_with_gap.words, wav_path, min_gap_sec=2.0)

    slice_calls: list[tuple[float, float]] = []

    def _fake_slice_retranscribe(path: Path, s_sec: float, e_sec: float, lang: str) -> list[WordTimestamp]:
        slice_calls.append((s_sec, e_sec))
        return [
            WordTimestamp(word="Dentro", start_ms=1900, end_ms=2300, probability=0.92),
            WordTimestamp(word="estaba", start_ms=2350, end_ms=2750, probability=0.92),
            WordTimestamp(word="el", start_ms=2800, end_ms=2950, probability=0.92),
            WordTimestamp(word="contrato", start_ms=3000, end_ms=3600, probability=0.92),
            WordTimestamp(word="firmado", start_ms=3650, end_ms=4200, probability=0.92),
            WordTimestamp(word="por", start_ms=4250, end_ms=4450, probability=0.92),
            WordTimestamp(word="mi", start_ms=4500, end_ms=4650, probability=0.92),
            WordTimestamp(word="cuñada", start_ms=4700, end_ms=5200, probability=0.92),
            WordTimestamp(word="el", start_ms=5250, end_ms=5400, probability=0.92),
            WordTimestamp(word="lunes.", start_ms=5450, end_ms=5850, probability=0.92),
        ]

    recovered = recover_active_audio_subtitle_gaps(
        raw_with_gap,
        script,
        wav_path,
        "es",
        raw_timestamps=raw_with_gap,
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=8000)],
        retranscribe_slice_fn=_fake_slice_retranscribe,
    )

    assert len(slice_calls) == 1
    assert find_active_audio_subtitle_gaps(recovered.words, wav_path, min_gap_sec=2.0) == []

    ass_out = tmp_path / "04_subtitles.ass"
    srt_out = tmp_path / "05_captions.srt"
    compile_ass_subtitles(recovered, DOCUMENTARY_SUBTITLE_STYLE, ass_out, channel_mode="confesiones_venganza")
    compile_srt_captions(recovered, srt_out, channel_mode="confesiones_venganza")

    qa_report = run_subtitles_qa_gate(ass_out, srt_out, audio_path=wav_path, check_audio_gaps=True)
    assert qa_report.ok


def test_recover_active_audio_subtitle_gaps_fallback_redistributes_collapsed_boundary_words(tmp_path: Path) -> None:
    """Si las palabras quedaron colapsadas en el borde derecho de un hueco de 3.85s y la re-transcripción
    no devuelve palabras, el fallback redistribuye sobre el rango activo eliminando hueco y solapamiento."""
    wav_path = _write_active_sine_wav(tmp_path / "03_voice_clean.wav", duration_sec=7.0)
    script = ScriptDocument(
        job_id="20261231_gap_fallback",
        channel_id="confesiones_venganza_es",
        title="La transferencia",
        language="es",
        target_duration_sec=7,
        scenes=[
            Scene(
                scene_id=1,
                narration_text="Miré el recibo. Ella había cambiado el monto sin avisarme. Luego cerré la puerta.",
                visual_prompt="Oficina",
                mood="tense",
            )
        ],
    )
    collapsed = TimestampsDocument(
        language="es",
        words=[
            WordTimestamp(word="Miré", start_ms=100, end_ms=500, probability=0.95),
            WordTimestamp(word="el", start_ms=510, end_ms=700, probability=0.95),
            WordTimestamp(word="recibo.", start_ms=710, end_ms=1150, probability=0.95),
            # Hueco de 3.85s (1150 -> 5000) con palabras colapsadas en 5000ms
            WordTimestamp(word="Ella", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="había", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="cambiado", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="el", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="monto", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="sin", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="avisarme.", start_ms=5000, end_ms=5000, probability=0.8),
            WordTimestamp(word="Luego", start_ms=5300, end_ms=5700, probability=0.95),
            WordTimestamp(word="cerré", start_ms=5710, end_ms=6100, probability=0.95),
            WordTimestamp(word="la", start_ms=6110, end_ms=6300, probability=0.95),
            WordTimestamp(word="puerta.", start_ms=6310, end_ms=6800, probability=0.95),
        ],
    )

    recovered = recover_active_audio_subtitle_gaps(
        collapsed,
        script,
        wav_path,
        "es",
        scene_timings=[SceneTiming(scene_id=1, start_ms=0, end_ms=7000)],
        retranscribe_slice_fn=lambda *args: [],
    )
    assert find_active_audio_subtitle_gaps(recovered.words, wav_path, min_gap_sec=2.0) == []

    ass_out = tmp_path / "04_subtitles.ass"
    srt_out = tmp_path / "05_captions.srt"
    compile_ass_subtitles(recovered, DOCUMENTARY_SUBTITLE_STYLE, ass_out, channel_mode="confesiones_venganza")
    compile_srt_captions(recovered, srt_out, channel_mode="confesiones_venganza")
    qa_report = run_subtitles_qa_gate(ass_out, srt_out, audio_path=wav_path, check_audio_gaps=True)
    assert qa_report.ok


def test_whisper_transcribe_disables_condition_on_previous_text_and_relaxes_no_speech_threshold() -> None:
    """Verifica que `_run_whisper_transcribe` desactiva `condition_on_previous_text` y eleva
    `no_speech_threshold` para evitar saltos de frases habladas en audios largos."""
    captured: dict[str, object] = {}

    class _FakeModel:
        def __init__(self, model_size: str, **kwargs: object) -> None:
            pass

        def transcribe(
            self,
            audio: object,
            *,
            language: str,
            word_timestamps: bool,
            vad_filter: bool,
            condition_on_previous_text: bool = True,
            no_speech_threshold: float = 0.6,
        ):
            captured.update(
                {
                    "language": language,
                    "word_timestamps": word_timestamps,
                    "vad_filter": vad_filter,
                    "condition_on_previous_text": condition_on_previous_text,
                    "no_speech_threshold": no_speech_threshold,
                }
            )
            return [], object()

    class _FakeFW:
        WhisperModel = _FakeModel

    _run_whisper_transcribe(_FakeFW, "small", "cpu", "int8", np.zeros(1600, dtype=np.float32), "es")
    assert captured["vad_filter"] is False
    assert captured["word_timestamps"] is True
    assert captured["condition_on_previous_text"] is False
    assert captured["no_speech_threshold"] == 0.85


def test_normalize_subtitle_file_repairs_legacy_150ms_overlap_in_existing_ass_and_srt(tmp_path: Path) -> None:
    """Si en disco quedaron `04_subtitles.ass` y `05_captions.srt` con solapamiento de 150ms
    (`665500ms < 665650ms`), `normalize_subtitle_file` los repara atómicamente y pasan el QA gate."""
    ass_path = tmp_path / "04_subtitles.ass"
    ass_path.write_text(
        "[Script Info]\nScriptType: v4.00+\n\n"
        "[V4+ Styles]\n"
        "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding\n"
        "Style: Default,Liberation Sans,54,&H00F5F5F5,&H00F5F5F5,&H000B0F14,&H880A0E16,-1,0,0,0,100,100,0,0,1,2,2,2,140,140,96,1\n\n"
        "[Events]\n"
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text\n"
        "Dialogue: 0,0:11:05.50,0:11:05.65,Default,,0,0,0,,Cuando abrí el correo oficial.\n"
        "Dialogue: 0,0:11:05.50,0:11:06.20,Default,,0,0,0,,Vi su firma al pie.\n",
        encoding="utf-8",
    )
    srt_path = tmp_path / "05_captions.srt"
    srt_path.write_text(
        "1\n00:11:05,500 --> 00:11:05,650\nCuando abrí el correo oficial.\n\n"
        "2\n00:11:05,500 --> 00:11:06,200\nVi su firma al pie.\n",
        encoding="utf-8",
    )

    ass_mod, ass_cnt = normalize_subtitle_file(ass_path, repair_timing_overlaps=True)
    srt_mod, srt_cnt = normalize_subtitle_file(srt_path, repair_timing_overlaps=True)
    assert ass_mod and ass_cnt >= 1
    assert srt_mod and srt_cnt >= 1

    report = run_subtitles_qa_gate(ass_path, srt_path, check_audio_gaps=False)
    assert report.ok
