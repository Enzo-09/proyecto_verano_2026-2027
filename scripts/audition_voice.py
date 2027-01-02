#!/usr/bin/env python3
"""Audición A/B de la voz local (Kokoro ONNX) para un canal, sin renderizar nada.

Genera 4 muestras cortas del mismo fragmento con el mismo camino que la etapa `audio` (texto hablado, chunking,
pausas, segunda voz, EQ y sonoridad del canal), sin música:

- `preset_a`: voz local actual (`es_nocturno_grave`) con el ritmo y las pausas nuevas, a 1.06x
- `preset_b`: blend más grave y cálido, a 1.06x
- `preset_c`: blend equilibrado, a 1.08x y con las citas 3% más lentas
- `preset_d`: la voz de `preset_c` a 1.06x y 0.7 semitonos más grave

Uso:
    uv run python scripts/audition_voice.py
    uv run python scripts/audition_voice.py --job-id 20270101_003 --format mp3
"""

from __future__ import annotations

import argparse
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.audio_master import (  # noqa: E402
    _normalize_voice_wav,
    apply_voice_postprocess,
    resolve_pacing_profile,
    resolve_voice_postprocess_profile,
    synthesize_script_scenes,
)
from src.models import (  # noqa: E402
    ChannelConfig,
    KokoroVoiceConfig,
    Scene,
    ScriptDocument,
    load_json_model,
)
from src.providers.tts import (  # noqa: E402
    KokoroNarratorSettings,
    TTSProvider,
    build_tts_provider,
    get_audio_duration_sec,
    resolve_secondary_voice_for_provider,
)
from src.tts_text_normalizer import (  # noqa: E402
    build_spoken_script,
    split_sentences_safe,
    strip_dialogue_voice_tags,
)
from src.utils import get_logger, load_channel_config, run_cmd  # noqa: E402

DEFAULT_CHANNEL = "confesiones_venganza_es"
DEFAULT_OUT_DIR = Path("output/voice_audition")
SAMPLE_TEXT_PATH = ROOT_DIR / "prompts" / "audition_sample_confesiones_venganza.md"
DEFAULT_SECONDS = 23.0
# Ritmo neto de narración con pausas, para recortar el guion a `--seconds`
EXCERPT_WORDS_PER_SEC = 2.65


@dataclass(frozen=True, slots=True)
class AuditionPreset:
    name: str
    label: str
    voice: dict[str, Any]
    dialogue_speed_factor: float = 1.0


_BALANCED_BLEND = {"em_alex": 0.65, "im_nicola": 0.35}
AUDITION_PRESETS: tuple[AuditionPreset, ...] = (
    AuditionPreset("preset_a", "voz local actual + ritmo nuevo", {"voice": "es_nocturno_grave", "speed": 1.06}),
    AuditionPreset(
        "preset_b",
        "blend más grave y cálido",
        {"voice_blend": {"em_santa": 0.5, "im_nicola": 0.5}, "speed": 1.06},
    ),
    AuditionPreset(
        "preset_c", "blend equilibrado, citas -3%", {"voice_blend": _BALANCED_BLEND, "speed": 1.08}, 0.97
    ),
    AuditionPreset(
        "preset_d",
        "blend equilibrado, -0.7 semitonos",
        {"voice_blend": _BALANCED_BLEND, "speed": 1.06, "pitch_semitones": -0.7},
        0.97,
    ),
)


def build_preset_voice(preset: AuditionPreset, channel: ChannelConfig) -> KokoroVoiceConfig:
    """Voz validada del preset; el acento y las pronunciaciones salen del canal."""
    base = channel.tts.kokoro
    return KokoroVoiceConfig(
        **preset.voice,
        lang_variant=base.lang_variant if base else None,
        pronunciation_overrides=base.pronunciation_overrides if base else {},
    )


def select_excerpt(paragraphs: list[str], *, max_words: int) -> str:
    """Primeras oraciones del guion hasta unas `max_words` palabras; si no traen diálogo, suma la primera réplica que aparezca."""
    picked: list[list[str]] = []
    words = 0
    rest: list[str] = []
    for paragraph in paragraphs:
        current: list[str] = []
        for sentence in split_sentences_safe(paragraph):
            count = len(strip_dialogue_voice_tags(sentence).split())
            # La última oración entra solo si deja el total más cerca del objetivo que cortar antes
            if rest or (words and words + count - max_words > max_words - words):
                rest.append(sentence)
                continue
            current.append(sentence)
            words += count
        if current:
            picked.append(current)
    if not any('"' in sentence for group in picked for sentence in group):
        # Solo citas completas: una que se abre y no se cierra en la oración quedaría cortada
        quote = next((s for s in rest if s.count('"') >= 2 and s.count('"') % 2 == 0), None)
        if quote is not None:
            picked.append([quote])
    return "\n\n".join(" ".join(group) for group in picked)


def load_audition_script(*, text: str | None, script_path: Path | None, channel: ChannelConfig, seconds: float) -> ScriptDocument:
    """Guion de una sola escena con el fragmento a comparar, ya normalizado como en la etapa `audio`."""
    if script_path is not None:
        source = load_json_model(ScriptDocument, script_path)
        raw = "\n\n".join(scene.narration_text for scene in source.scenes)
    else:
        raw = text if text is not None else SAMPLE_TEXT_PATH.read_text(encoding="utf-8")

    def _document(narration: str) -> ScriptDocument:
        scene = Scene(scene_id=1, narration_text=narration, visual_prompt="audition", mood="neutral")
        return ScriptDocument(
            job_id="audition",
            channel_id=channel.channel_id,
            title="Audition",
            language=channel.language,
            target_duration_sec=max(1, round(seconds)),
            scenes=[scene],
        )

    spoken = build_spoken_script(_document(raw)).scenes[0].narration_text
    if script_path is None:
        return _document(spoken)
    return _document(
        select_excerpt(spoken.split("\n\n"), max_words=max(1, round(seconds * EXCERPT_WORDS_PER_SEC)))
    )


def format_preset_yaml(preset: AuditionPreset, channel: ChannelConfig) -> str:
    """Bloque `tts` para pegar en el YAML del canal si se elige este preset."""
    voice = build_preset_voice(preset, channel).model_dump(mode="json", exclude={"pronunciation_overrides"})
    return yaml.safe_dump(
        {"tts": {"dialogue_speed_factor": preset.dialogue_speed_factor, "kokoro": voice}},
        sort_keys=False,
        allow_unicode=True,
    )


def run_audition(
    *,
    script: ScriptDocument,
    channel: ChannelConfig,
    out_dir: Path,
    audio_format: str = "wav",
    presets: tuple[AuditionPreset, ...] = AUDITION_PRESETS,
    provider: TTSProvider | None = None,
    logger: Any = None,
) -> list[dict[str, Any]]:
    """Sintetiza `script` con cada preset y devuelve ruta, duración y WPM de cada muestra."""
    log = logger or get_logger("audition_voice")
    out_dir.mkdir(parents=True, exist_ok=True)
    tts_cfg, audio_cfg = channel.tts, channel.audio
    words = sum(len(strip_dialogue_voice_tags(s.narration_text).split()) for s in script.scenes)
    shared = provider or build_tts_provider(
        "kokoro", language=channel.language, pronunciation_overrides=tts_cfg.pronunciation_overrides or None
    )
    results: list[dict[str, Any]] = []
    for preset in presets:
        voice = build_preset_voice(preset, channel)
        # Un solo proveedor: el modelo ONNX se carga una vez para los 4 presets
        shared.narrator = KokoroNarratorSettings(  # type: ignore[attr-defined]
            voice=voice.voice_spec,
            pitch_semitones=voice.pitch_semitones,
            lang_variant=voice.lang_variant,
            pronunciation_overrides=dict(voice.pronunciation_overrides),
        )
        target = out_dir / f"{preset.name}.{audio_format}"
        with tempfile.TemporaryDirectory(prefix="audition_") as tmp:
            clip = synthesize_script_scenes(
                script.scenes,
                shared,
                voice.voice_spec,
                tmp,
                speed=voice.speed,
                secondary_voice=(
                    resolve_secondary_voice_for_provider(audio_cfg.secondary_voice, "kokoro")
                    if audio_cfg.dialogue_voice_shift
                    else None
                ),
                dialogue_voice_shift=audio_cfg.dialogue_voice_shift,
                pacing_profile=resolve_pacing_profile(tts_cfg.pacing_profile, channel.channel_mode),
                sentence_pause_ms_range=tts_cfg.sentence_pause_ms_range,
                paragraph_pause_ms_range=tts_cfg.paragraph_pause_ms_range,
                emphasis_pause_ms_range=tts_cfg.emphasis_pause_ms_range,
                update_pause_ms_range=tts_cfg.update_pause_ms_range,
                chunk_words_range=tts_cfg.chunk_words_range,
                dialogue_speed_factor=preset.dialogue_speed_factor,
                logger=log,
            )[0].wav_path
            processed = Path(tmp) / "processed.wav"
            profile = resolve_voice_postprocess_profile(audio_cfg.voice_postprocess_profile, channel.channel_mode)
            apply_voice_postprocess(clip, processed, profile=profile, logger=log)
            # Misma sonoridad en todas: si una suena más fuerte, parece mejor sin serlo
            leveled = Path(tmp) / "leveled.wav"
            _normalize_voice_wav(
                processed, leveled, target_lufs=audio_cfg.effective_voice_lufs, two_pass=True, logger=log
            )
            codec = ["-c:a", "libmp3lame", "-b:a", "192k"] if audio_format == "mp3" else ["-c:a", "pcm_s16le"]
            run_cmd(["ffmpeg", "-y", "-i", str(leveled), *codec, str(target)], logger=log)
        duration = get_audio_duration_sec(target, logger=log)
        results.append(
            {"preset": preset, "voice": voice, "path": target, "duration_sec": duration, "wpm": words / duration * 60}
        )
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Genera 4 muestras cortas para elegir la voz local del canal.")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--job-id", help="Usa el comienzo de runs/<job_id>/02_script.json.")
    source.add_argument("--script", type=Path, help="Usa el comienzo de otro 02_script.json.")
    source.add_argument("--text", help="Texto propio, sin recortar.")
    parser.add_argument("--channel", default=DEFAULT_CHANNEL)
    parser.add_argument("--seconds", type=float, default=DEFAULT_SECONDS, help="Duración aproximada del fragmento tomado de un guion.")
    parser.add_argument("--format", choices=("wav", "mp3"), default="wav")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = parser.parse_args()

    channel = load_channel_config(args.channel, channels_dir=ROOT_DIR / "channels")[0]
    script_path = ROOT_DIR / "runs" / args.job_id / "02_script.json" if args.job_id else args.script
    script = load_audition_script(text=args.text, script_path=script_path, channel=channel, seconds=args.seconds)
    print(f"Fragmento:\n{script.scenes[0].narration_text}\n")
    results = run_audition(script=script, channel=channel, out_dir=args.out_dir, audio_format=args.format)

    print("\n=== Audición de voz local ===")
    for item in results:
        preset, voice = item["preset"], item["voice"]
        print(
            f"- {preset.name}: {preset.label}\n"
            f"    {voice.voice_spec} @ {voice.speed:.2f}x | {item['duration_sec']:.1f}s | {item['wpm']:.0f} WPM\n"
            f"    {item['path']}"
        )
    print(
        f"\nPara usar uno, pasá estos valores a channels/{channel.channel_id}.yaml (sin borrar "
        "`kokoro.pronunciation_overrides`) y poné `tts_provider: kokoro`:"
    )
    for item in results:
        print(f"\n# {item['preset'].name}\n{format_preset_yaml(item['preset'], channel)}", end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
