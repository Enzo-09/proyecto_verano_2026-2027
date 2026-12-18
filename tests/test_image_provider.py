"""Tests para `src/providers/image.py` (conectores, dimensiones 1920x1080 e idempotencia)."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from unittest.mock import MagicMock, patch

import httpx
import pytest
from PIL import Image

from src.models import Scene, VisualConfig
from src.providers.image import (
    ImageProvider,
    ImageProviderConnectionError,
    LocalDiffusersOrComfyProvider,
    MockPlaceholderImageProvider,
    OpenAICompatibleImageProvider,
    build_image_provider,
    generate_scene_image,
    generate_scenes_images,
    scene_image_path,
)


def _make_png_bytes(width: int, height: int, color: tuple[int, int, int] = (40, 80, 120)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (width, height), color).save(buf, format="PNG")
    return buf.getvalue()


def _make_mock_response(
    *,
    json_data: dict | None = None,
    content: bytes = b"",
    status_code: int = 200,
) -> MagicMock:
    resp = MagicMock()
    resp.status_code = status_code
    resp.content = content
    resp.text = ""
    resp.json.return_value = json_data or {}
    resp.raise_for_status.return_value = None
    return resp


def _sample_scenes(count: int) -> list[Scene]:
    return [
        Scene(
            scene_id=i,
            narration_text=f"Line for scene {i}.",
            visual_prompt=f"Visual prompt for scene {i}",
            mood="mysterious" if i % 2 else "warm",
        )
        for i in range(1, count + 1)
    ]


# --- MockPlaceholderImageProvider ---


def test_mock_provider_generates_exact_1920x1080_png(tmp_path: Path) -> None:
    provider = MockPlaceholderImageProvider()
    out = tmp_path / "scenes" / "scene_0001.png"

    saved_path, cost = provider.generate("Foggy coastline at dusk", out)

    assert saved_path == out
    assert cost == 0.0
    assert out.is_file()
    with Image.open(out) as img:
        assert img.format == "PNG"
        assert img.mode == "RGB"
        assert img.size == (1920, 1080)


def test_mock_provider_mood_changes_palette_and_validates_args(tmp_path: Path) -> None:
    provider = MockPlaceholderImageProvider()
    out_mysterious = tmp_path / "scene_0001.png"
    out_warm = tmp_path / "scene_0002.png"

    provider.generate("Lighthouse", out_mysterious, width=320, height=180, mood="mysterious")
    provider.generate("Lighthouse", out_warm, width=320, height=180, mood="warm")

    with Image.open(out_mysterious) as img_a, Image.open(out_warm) as img_b:
        assert img_a.size == (320, 180)
        assert img_b.size == (320, 180)
        assert img_a.getpixel((0, 0)) != img_b.getpixel((0, 0))

    with pytest.raises(ValueError, match="prompt"):
        provider.generate("   ", tmp_path / "empty.png")
    with pytest.raises(ValueError, match="dimensiones"):
        provider.generate("Valid", tmp_path / "bad.png", width=0, height=1080)


# --- OpenAICompatibleImageProvider ---


def test_openai_compatible_b64_fits_to_exact_1920x1080(tmp_path: Path) -> None:
    # Devuelve una imagen cuadrada 1024x1024; debe recortarse/escalarse a 1920x1080 exacto.
    b64 = base64.b64encode(_make_png_bytes(1024, 1024, (90, 20, 20))).decode("ascii")
    mock_resp = _make_mock_response(json_data={"data": [{"b64_json": b64}]})

    provider = OpenAICompatibleImageProvider(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        model="gpt-image-1",
    )
    out = tmp_path / "out_b64.png"

    with patch("src.providers.image.httpx.post", return_value=mock_resp) as mock_post:
        saved, cost = provider.generate("A dark forest", out, width=1920, height=1080, seed=42)

    assert saved == out
    assert cost == pytest.approx(0.04)
    mock_post.assert_called_once()
    sent_payload = mock_post.call_args.kwargs["json"]
    assert sent_payload["model"] == "gpt-image-1"
    assert sent_payload["seed"] == 42
    with Image.open(out) as img:
        assert img.size == (1920, 1080)


def test_openai_compatible_url_downloads_and_fits_to_1920x1080(tmp_path: Path) -> None:
    post_resp = _make_mock_response(json_data={"data": [{"url": "https://cdn.example.com/img.png"}]})
    get_resp = _make_mock_response(content=_make_png_bytes(768, 1024, (20, 90, 40)))

    provider = OpenAICompatibleImageProvider(
        base_url="https://api.example.com/v1",
        api_key="test-key",
        model="flux-dev",
        cost_per_image_usd=0.015,
    )
    out = tmp_path / "out_url.png"

    with (
        patch("src.providers.image.httpx.post", return_value=post_resp),
        patch("src.providers.image.httpx.get", return_value=get_resp) as mock_get,
    ):
        saved, cost = provider.generate("A quiet room", out)

    assert saved == out
    assert cost == pytest.approx(0.015)
    mock_get.assert_called_once()
    with Image.open(out) as img:
        assert img.size == (1920, 1080)


def test_openai_compatible_requires_api_key_for_remote(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMAGE_API_KEY", raising=False)
    provider = OpenAICompatibleImageProvider(
        base_url="https://api.openai.com/v1",
        api_key="",
        model="gpt-image-1",
    )
    with pytest.raises(ValueError, match="IMAGE_API_KEY"):
        provider.generate("A lighthouse", tmp_path / "fail.png")


# --- LocalDiffusersOrComfyProvider ---


def test_local_a1111_generates_and_fits_1920x1080(tmp_path: Path) -> None:
    b64 = base64.b64encode(_make_png_bytes(1024, 576, (30, 30, 80))).decode("ascii")
    mock_resp = _make_mock_response(json_data={"images": [f"data:image/png;base64,{b64}"]})
    provider = LocalDiffusersOrComfyProvider(base_url="http://127.0.0.1:7860", backend="a1111")
    out = tmp_path / "local.png"

    with patch("src.providers.image.httpx.post", return_value=mock_resp):
        saved, cost = provider.generate("Misty valley", out, seed=7)

    assert saved == out
    assert cost == 0.0
    with Image.open(out) as img:
        assert img.size == (1920, 1080)


def test_local_provider_clear_error_when_unreachable(tmp_path: Path) -> None:
    provider = LocalDiffusersOrComfyProvider(
        base_url="http://127.0.0.1:7860",
        backend="a1111",
        timeout=5.0,
    )
    with patch("src.providers.image.httpx.post", side_effect=httpx.ConnectError("Connection refused")):
        with pytest.raises(ImageProviderConnectionError, match="no respondió.*127.0.0.1:7860.*mock"):
            provider.generate("Misty valley", tmp_path / "fail.png")


def test_local_comfyui_generates_1920x1080(tmp_path: Path) -> None:
    prompt_resp = _make_mock_response(json_data={"prompt_id": "abc-123"})
    hist_resp = _make_mock_response(
        json_data={
            "abc-123": {
                "outputs": {
                    "9": {"images": [{"filename": "yt_0001.png", "subfolder": "", "type": "output"}]}
                }
            }
        }
    )
    view_resp = _make_mock_response(content=_make_png_bytes(1280, 720, (50, 50, 60)))

    provider = LocalDiffusersOrComfyProvider(
        base_url="http://127.0.0.1:8188",
        backend="comfyui",
        poll_interval_sec=0.05,
    )
    out = tmp_path / "comfy.png"

    with (
        patch("src.providers.image.httpx.post", return_value=prompt_resp),
        patch("src.providers.image.httpx.get", side_effect=[hist_resp, view_resp]),
    ):
        saved, cost = provider.generate("Night harbor", out, seed=99)

    assert saved == out
    assert cost == 0.0
    with Image.open(out) as img:
        assert img.size == (1920, 1080)


# --- Factory ---


def test_build_image_provider_selection_and_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("IMAGE_API_KEY", raising=False)
    monkeypatch.delenv("IMAGE_BASE_URL", raising=False)
    monkeypatch.delenv("IMAGE_PROVIDER", raising=False)

    assert isinstance(build_image_provider("mock"), MockPlaceholderImageProvider)
    assert isinstance(build_image_provider(None), MockPlaceholderImageProvider)
    assert isinstance(build_image_provider("flux"), OpenAICompatibleImageProvider)
    assert isinstance(build_image_provider("flux", fallback_to_mock=True), MockPlaceholderImageProvider)

    local = build_image_provider("local")
    assert isinstance(local, LocalDiffusersOrComfyProvider)
    assert local.backend == "a1111"

    comfy = build_image_provider("comfyui")
    assert isinstance(comfy, LocalDiffusersOrComfyProvider)
    assert comfy.backend == "comfyui"

    visual = VisualConfig(mode="scenes", resolution="1920x1080", image_provider="mock")
    assert isinstance(build_image_provider(visual), MockPlaceholderImageProvider)

    with pytest.raises(ValueError, match="no soportado"):
        build_image_provider("unknown_backend")


# --- Idempotencia por imagen y reanudación ---


class _CountingMockProvider(ImageProvider):
    """Wrapper de prueba que cuenta invocaciones y opcionalmente falla en una escena."""

    def __init__(self, *, fail_once_on: int | None = None) -> None:
        self.calls: list[Path] = []
        self._fail_once_on = fail_once_on
        self._inner = MockPlaceholderImageProvider()

    def generate(
        self,
        prompt: str,
        output_path: Path,
        width: int = 1920,
        height: int = 1080,
        seed: int | None = None,
    ) -> tuple[Path, float]:
        if self._fail_once_on is not None and f"scene_{self._fail_once_on:04d}" in output_path.name:
            self._fail_once_on = None
            raise RuntimeError("Fallo simulado a mitad del lote")
        self.calls.append(output_path)
        saved, _ = self._inner.generate(prompt, output_path, width=width, height=height, seed=seed)
        return saved, 0.01


def test_generate_scene_image_idempotent_and_force(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "20261218_001"
    provider = _CountingMockProvider()

    first = generate_scene_image(provider, run_dir=run_dir, scene_id=1, prompt="Intro", width=1920, height=1080)
    assert first.path == scene_image_path(run_dir, 1)
    assert first.path.name == "scene_0001.png"
    assert first.skipped is False
    assert first.cost_usd == pytest.approx(0.01)
    assert len(provider.calls) == 1

    # Segunda ejecución sin force: no invoca al proveedor.
    second = generate_scene_image(provider, run_dir=run_dir, scene_id=1, prompt="Intro", width=1920, height=1080)
    assert second.skipped is True
    assert second.cost_usd == 0.0
    assert len(provider.calls) == 1

    # Con force=True: vuelve a generar.
    third = generate_scene_image(
        provider, run_dir=run_dir, scene_id=1, prompt="Intro", width=1920, height=1080, force=True
    )
    assert third.skipped is False
    assert third.cost_usd == pytest.approx(0.01)
    assert len(provider.calls) == 2


def test_generate_scene_image_regenerates_corrupt_file(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "20261218_002"
    corrupt = scene_image_path(run_dir, 3)
    corrupt.parent.mkdir(parents=True, exist_ok=True)
    corrupt.write_bytes(b"not-a-valid-png")

    provider = _CountingMockProvider()
    res = generate_scene_image(provider, run_dir=run_dir, scene_id=3, prompt="Recover", width=320, height=180)
    assert res.skipped is False
    assert len(provider.calls) == 1
    with Image.open(corrupt) as img:
        assert img.size == (320, 180)


def test_generate_scenes_images_resumes_after_mid_batch_failure(tmp_path: Path) -> None:
    run_dir = tmp_path / "runs" / "20261218_003"
    scenes = _sample_scenes(5)
    provider = _CountingMockProvider(fail_once_on=4)

    with pytest.raises(RuntimeError, match="Fallo simulado"):
        generate_scenes_images(provider, scenes, run_dir, width=320, height=180)

    # Se generaron las escenas 1, 2 y 3 antes de fallar en la 4.
    assert [p.name for p in provider.calls] == ["scene_0001.png", "scene_0002.png", "scene_0003.png"]

    # Al reanudar, reutiliza 1-3 y solo genera 4 y 5.
    results = generate_scenes_images(provider, scenes, run_dir, width=320, height=180)
    assert [r.skipped for r in results] == [True, True, True, False, False]
    assert [p.name for p in provider.calls] == [
        "scene_0001.png",
        "scene_0002.png",
        "scene_0003.png",
        "scene_0004.png",
        "scene_0005.png",
    ]
