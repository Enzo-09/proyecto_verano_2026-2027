"""Prueba manual de estrés de sincronía A/V (por defecto: 15 minutos, 30 escenas).

Genera un audio sintético con un beep de 880 Hz al inicio de cada escena,
renderiza 30 escenas en modo `scenes` mediante `run_video_stage` (usando
`MockPlaceholderImageProvider`) y verifica con `ffprobe` que las duraciones
de los streams de video y audio no presenten drift por encima de la tolerancia.

Uso manual:
    python tests/stress_sync_test.py
    python tests/stress_sync_test.py --duration-min 15 --scenes 30 --resolution 640x360 --fps 24
"""

from __future__ import annotations

import argparse
import importlib
import shutil
import sys
import tempfile
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.models import (  # noqa: E402
    AudioConfig,
    AudioManifest,
    ChannelConfig,
    LLMConfig,
    PackagingConfig,
    Scene,
    SceneTiming,
    ScriptDocument,
    SourceConfig,
    TTSConfig,
    VisualConfig,
    save_json_model,
)
from src.providers.image import MockPlaceholderImageProvider  # noqa: E402
from src.utils import run_cmd  # noqa: E402
from src.video_render import get_media_duration_sec  # noqa: E402


def _probe_stream_duration(media_path: Path, stream_selector: str) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        stream_selector,
        "-show_entries",
        "stream=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(media_path),
    ]
    res = run_cmd(cmd)
    return float(res.stdout.strip())


def _generate_beep_audio(output_wav: Path, duration_sec: float, interval_sec: float) -> Path:
    output_wav.parent.mkdir(parents=True, exist_ok=True)
    # Beep de 880 Hz durante 0.2s cada `interval_sec` segundos (silencio el resto).
    expr = f"if(lt(mod(t,{interval_sec:.3f}),0.2),0.5*sin(2*PI*880*t),0)"
    cmd = [
        "ffmpeg",
        "-y",
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "lavfi",
        "-i",
        f"aevalsrc='{expr}':s=24000:d={duration_sec:.3f}",
        "-c:a",
        "pcm_s16le",
        str(output_wav),
    ]
    run_cmd(cmd)
    return output_wav


def run_stress_sync(
    *,
    duration_sec: float = 900.0,
    num_scenes: int = 30,
    resolution: str = "640x360",
    fps: int = 24,
    tolerance_ms: float = 250.0,
    output_dir: Path | None = None,
    keep_files: bool = False,
) -> int:
    """Ejecuta el render de estrés y devuelve 0 si el drift está dentro de `tolerance_ms`."""
    stage_mod = importlib.import_module("src.stages.03_video")
    started = time.monotonic()

    owns_tmp = output_dir is None
    work_dir = output_dir if output_dir is not None else Path(tempfile.mkdtemp(prefix="yt_stress_sync_"))
    work_dir.mkdir(parents=True, exist_ok=True)

    try:
        runs_dir = work_dir / "runs"
        job_id = "stress_sync_001"
        run_dir = runs_dir / job_id
        run_dir.mkdir(parents=True, exist_ok=True)
        db_path = work_dir / "stress.db"

        scene_dur_sec = duration_sec / num_scenes
        total_ms = round(duration_sec * 1000)

        master_wav = run_dir / "03_master.wav"
        voice_wav = run_dir / "03_voice_clean.wav"
        print(f"[1/4] Generando audio sintético ({duration_sec:.1f}s, beep cada {scene_dur_sec:.1f}s)...")
        _generate_beep_audio(master_wav, duration_sec, scene_dur_sec)
        shutil.copy2(master_wav, voice_wav)

        scenes: list[Scene] = []
        timings: list[SceneTiming] = []
        for idx in range(num_scenes):
            sid = idx + 1
            start_ms = round((idx * total_ms) / num_scenes)
            end_ms = total_ms if sid == num_scenes else round(((idx + 1) * total_ms) / num_scenes)
            scenes.append(
                Scene(
                    scene_id=sid,
                    narration_text=f"Sync marker scene {sid} at {start_ms} ms.",
                    visual_prompt=f"Sync test scene {sid}",
                    mood="mysterious" if sid % 2 else "calm",
                )
            )
            timings.append(SceneTiming(scene_id=sid, start_ms=start_ms, end_ms=end_ms))

        save_json_model(
            ScriptDocument(
                job_id=job_id,
                channel_id="stress_test",
                title="Stress Sync Test",
                language="en",
                target_duration_sec=max(1, round(duration_sec)),
                scenes=scenes,
            ),
            run_dir / "02_script.json",
        )
        save_json_model(
            AudioManifest(
                voice_clean_path=str(voice_wav),
                master_audio_path=str(master_wav),
                duration_sec=get_media_duration_sec(master_wav),
                lufs_measured=-16.0,
                scene_timings=timings,
            ),
            run_dir / "03_audio_manifest.json",
        )

        channel_cfg = ChannelConfig(
            channel_id="stress_test",
            name="Stress Sync Channel",
            language="en",
            niche="test",
            source=SourceConfig(type="original"),
            llm=LLMConfig(provider="openai"),
            tts=TTSConfig(provider="edge", voice="en-US-AndrewNeural"),
            audio=AudioConfig(),
            visual=VisualConfig(
                mode="scenes",
                resolution=resolution,
                fps=fps,
                enable_subtitles=False,
                image_provider="mock",
            ),
            packaging=PackagingConfig(thumbnail_template="tpl.png", brand_colors=["#0F172A"]),
        )

        print(f"[2/4] Renderizando {num_scenes} escenas ({resolution} @ {fps}fps)...")
        result = stage_mod.run_video_stage(
            job_id,
            channel_cfg=channel_cfg,
            test_mode=True,
            force=True,
            runs_dir=runs_dir,
            db_path=db_path,
            image_provider=MockPlaceholderImageProvider(),
        )

        print("[3/4] Inspeccionando duraciones de streams con ffprobe...")
        src_audio_dur = get_media_duration_sec(master_wav)
        container_dur = get_media_duration_sec(result.output_path)
        video_stream_dur = _probe_stream_duration(result.output_path, "v:0")
        audio_stream_dur = _probe_stream_duration(result.output_path, "a:0")
        drift_av_ms = (video_stream_dur - audio_stream_dur) * 1000.0
        drift_src_ms = (container_dur - src_audio_dur) * 1000.0
        elapsed = time.monotonic() - started

        print("[4/4] Resumen:")
        print(f"  Archivo final:     {result.output_path}")
        print(f"  Encoder:           {result.manifest.encoder_used}")
        print(f"  Audio origen:      {src_audio_dur:.4f}s")
        print(f"  Contenedor final:  {container_dur:.4f}s (delta={drift_src_ms:+.1f}ms)")
        print(f"  Stream video:      {video_stream_dur:.4f}s")
        print(f"  Stream audio:      {audio_stream_dur:.4f}s")
        print(f"  Drift video-audio: {drift_av_ms:+.1f}ms (tolerancia ±{tolerance_ms:.1f}ms)")
        print(f"  Tiempo total:      {elapsed:.1f}s")

        if abs(drift_av_ms) <= tolerance_ms and abs(drift_src_ms) <= tolerance_ms:
            print("OK: sincronía A/V dentro de tolerancia.")
            return 0

        print("FAIL: drift A/V fuera de tolerancia.")
        return 1
    finally:
        if owns_tmp and not keep_files:
            shutil.rmtree(work_dir, ignore_errors=True)


def main() -> int:
    parser = argparse.ArgumentParser(description="Prueba de estrés de sincronía A/V (15 min / 30 escenas).")
    parser.add_argument("--duration-min", type=float, default=15.0, help="Duración total en minutos (default: 15).")
    parser.add_argument("--scenes", type=int, default=30, help="Cantidad de escenas (default: 30).")
    parser.add_argument("--resolution", default="640x360", help="Resolución WxH (default: 640x360).")
    parser.add_argument("--fps", type=int, default=24, help="FPS constantes (default: 24).")
    parser.add_argument("--tolerance-ms", type=float, default=250.0, help="Tolerancia máxima de drift en ms.")
    parser.add_argument("--output-dir", type=Path, default=None, help="Directorio de salida opcional.")
    parser.add_argument("--keep-files", action="store_true", help="Conservar archivos temporales al terminar.")
    args = parser.parse_args()

    return run_stress_sync(
        duration_sec=args.duration_min * 60.0,
        num_scenes=args.scenes,
        resolution=args.resolution,
        fps=args.fps,
        tolerance_ms=args.tolerance_ms,
        output_dir=args.output_dir,
        keep_files=args.keep_files,
    )


if __name__ == "__main__":
    raise SystemExit(main())
