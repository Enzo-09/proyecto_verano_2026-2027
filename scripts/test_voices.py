#!/usr/bin/env python3
"""Script de comparación rápida de voces Kokoro ONNX blended (con y sin EQ broadcast).

Genera un mismo párrafo documental (~15 segundos) con los 3 presets estilo Edge:
- `edge_like_doc_us` (0.60 * am_onyx + 0.40 * am_michael, speed 0.94)
- `edge_like_doc_uk` (0.65 * bm_george + 0.35 * bm_daniel, speed 0.93)
- `edge_like_calm`   (0.55 * am_michael + 0.45 * bm_lewis, speed 0.90)

Uso:
    uv run python scripts/test_voices.py
    uv run python scripts/test_voices.py --out-dir runs/voice_tests
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parents[1]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.audio_master import apply_edge_broadcast_voice_chain  # noqa: E402
from src.providers.tts import (  # noqa: E402
    KOKORO_VOICE_PRESETS,
    KokoroTTSProvider,
    get_audio_duration_sec,
)
from src.utils import get_logger  # noqa: E402

SAMPLE_PARAGRAPH = (
    "In November 1975, a massive freighter crossed Lake Superior as a sudden winter gale "
    "swept across the open water. By seven in the evening, the ship vanished from radar "
    "without a single distress call, leaving behind one of the most haunting mysteries of the Great Lakes."
)

PRESET_ORDER = ("edge_like_doc_us", "edge_like_doc_uk", "edge_like_calm")


def run_voice_comparison(
    *,
    out_dir: Path,
    text: str = SAMPLE_PARAGRAPH,
    presets: tuple[str, ...] = PRESET_ORDER,
) -> list[dict[str, object]]:
    """Genera pares `*_raw.wav` y `*_eq.wav` para cada preset en `out_dir`."""
    logger = get_logger("test_voices")
    out_dir.mkdir(parents=True, exist_ok=True)
    provider = KokoroTTSProvider(language="en")

    results: list[dict[str, object]] = []
    for preset_name in presets:
        preset = KOKORO_VOICE_PRESETS[preset_name]
        raw_wav = out_dir / f"{preset_name}_raw.wav"
        eq_wav = out_dir / f"{preset_name}_eq.wav"

        logger.info(
            "Generando `%s` (%s, speed=%.2f, lang=%s)...",
            preset.name,
            " + ".join(f"{w:.2f}*{v}" for v, w in preset.components),
            preset.default_speed,
            preset.lang,
        )
        raw_dur = provider.synthesize(
            text,
            preset.name,
            raw_wav,
            speed=preset.default_speed,
        )
        apply_edge_broadcast_voice_chain(
            raw_wav,
            eq_wav,
            target_lufs=-16.0,
            target_tp=-1.5,
            target_lra=11.0,
            include_loudnorm=True,
            logger=logger,
        )
        eq_dur = get_audio_duration_sec(eq_wav, logger=logger)
        results.append(
            {
                "preset": preset.name,
                "speed": preset.default_speed,
                "lang": preset.lang,
                "raw_path": raw_wav,
                "raw_duration_sec": raw_dur,
                "eq_path": eq_wav,
                "eq_duration_sec": eq_dur,
            }
        )

    return results


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Compara los 3 presets Kokoro blended estilo Edge con y sin EQ broadcast."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=Path("runs/voice_tests"),
        help="Carpeta de salida para los archivos WAV (default: runs/voice_tests).",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=SAMPLE_PARAGRAPH,
        help="Párrafo de prueba a sintetizar (~15 segundos recomendados).",
    )
    args = parser.parse_args()

    results = run_voice_comparison(out_dir=args.out_dir, text=args.text)

    print("\n=== Resultados de comparación de voces (Kokoro ONNX Blended) ===")
    for item in results:
        print(
            f"- {item['preset']} (speed={item['speed']:.2f}, lang={item['lang']}):\n"
            f"    RAW: {item['raw_path']} ({item['raw_duration_sec']:.2f}s)\n"
            f"    EQ : {item['eq_path']} ({item['eq_duration_sec']:.2f}s)"
        )
    print(f"\nArchivos listos para escuchar en: {args.out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
