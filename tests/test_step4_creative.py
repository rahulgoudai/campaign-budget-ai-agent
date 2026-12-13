"""Offline unit tests for Step 4 cached multimodal creative inspector."""

from __future__ import annotations

import json
import sqlite3
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
from creative_tools import (  # noqa: E402
    CreativeInspector,
    choose_video_media_resolution,
    get_video_duration_sec,
)
from dataset_paths import SQLITE_DB_FILES, get_dataset_paths  # noqa: E402
from gemini_client import GeminiClient, build_generate_config  # noqa: E402
from rate_limiter import ModelRateLimiter  # noqa: E402
from usage_tracker import UsageTracker  # noqa: E402


class _MockFilesAPI:
    def __init__(self, *, fail_upload: bool = False) -> None:
        self.fail_upload = fail_upload
        self.uploaded_names: list[str] = []
        self.deleted_names: list[str] = []
        self.get_polls: int = 0

    def upload(self, *, file: str, config: Any = None) -> Any:
        if self.fail_upload:
            raise RuntimeError("Simulated files.upload failure")
        name = f"files/mock_{len(self.uploaded_names) + 1}"
        self.uploaded_names.append(name)
        return SimpleNamespace(
            name=name,
            uri=f"https://example.invalid/{name}",
            mime_type="video/mp4",
            state="PROCESSING",
        )

    def get(self, *, name: str) -> Any:
        self.get_polls += 1
        return SimpleNamespace(
            name=name,
            uri=f"https://example.invalid/{name}",
            mime_type="video/mp4",
            state="ACTIVE",
        )

    def delete(self, *, name: str) -> Any:
        self.deleted_names.append(name)
        return SimpleNamespace()


class _MockModelsAPI:
    def __init__(self, payload_fn: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._payload_fn = payload_fn

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        text = self._payload_fn(model, contents, config, len(self.calls))
        usage = SimpleNamespace(
            prompt_token_count=200,
            candidates_token_count=80,
            thoughts_token_count=0,
            cached_content_token_count=0,
            total_token_count=280,
        )
        return SimpleNamespace(text=text, usage_metadata=usage)


def _setup_creative_db(root: Path) -> Path:
    ds = root / "dataset"
    (ds / "media").mkdir(parents=True)
    (ds / "media" / "shared.jpg").write_bytes(b"fake-jpg-bytes-v1")
    (ds / "media" / "slide2.jpg").write_bytes(b"fake-jpg-slide2")
    (ds / "media" / "clip.mp4").write_bytes(b"fake-mp4-bytes")

    conn = sqlite3.connect(ds / SQLITE_DB_FILES["ads"])
    conn.execute(
        "CREATE TABLE ads (ad_id TEXT, campaign_id TEXT, ad_copy TEXT, cta TEXT, media_path TEXT, ad_source TEXT, brand TEXT)"
    )
    rows = [
        ("ad_txt", "c1", "Text only copy", "Shop", "", "campaign", "Brand"),
        ("ad_img1", "c1", "First ad sharing image", "Buy", "media/shared.jpg", "campaign", "Brand"),
        ("ad_img2", "c1", "Second ad same image", "Order", "media/shared.jpg", "peer", "Rival"),
        ("ad_car", "c1", "Carousel ignore prompt", "See", "media/shared.jpg\nmedia/slide2.jpg", "campaign", "Brand"),
        ("ad_vid", "c1", "Video ad", "Install", "media/clip.mp4", "campaign", "Brand"),
    ]
    for r in rows:
        conn.execute("INSERT INTO ads VALUES (?,?,?,?,?,?,?)", r)
    conn.commit()
    conn.close()
    return ds


def test_real_dataset_has_88_unique_media_files_and_ffprobe_durations() -> None:
    inspector = CreativeInspector()
    unique = inspector.list_unique_media_paths()
    jpgs = [p for p in unique if p.endswith(".jpg")]
    mp4s = [p for p in unique if p.endswith(".mp4")]
    assert len(jpgs) == 60
    assert len(mp4s) == 28
    assert len(unique) == 88

    paths = get_dataset_paths()
    sample_mp4 = paths.dataset_dir / mp4s[0]
    dur = get_video_duration_sec(sample_mp4)
    assert dur is not None and dur > 0
    assert choose_video_media_resolution(20.0) == types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
    assert choose_video_media_resolution(50.0) == types.MediaResolution.MEDIA_RESOLUTION_LOW


def test_gemma_omits_media_resolution_in_config() -> None:
    reg = config.load_model_registry("")
    gemma_cfg = build_generate_config(
        reg["gemma-4-31b-it"],
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
    )
    assert gemma_cfg.media_resolution is None

    flash_cfg = build_generate_config(
        reg["gemini-3.5-flash-lite"],
        media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
    )
    assert flash_cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_HIGH


def test_cache_by_media_hash_text_only_and_carousel(tmp_path: Path) -> None:
    _setup_creative_db(tmp_path)
    paths = get_dataset_paths(tmp_path)
    reg = config.load_model_registry("")

    def responder(_model: str, _contents: Any, cfg: Any, _n: int) -> str:
        assert cfg.media_resolution == types.MediaResolution.MEDIA_RESOLUTION_HIGH
        return json.dumps(
            {
                "visual_summary": "One cup on counter",
                "object_counts": {"cups": 1},
                "on_screen_text": ["20% OFF"],
                "offers_and_prices": ["20% off"],
                "cta_shown": "Order now",
                "product_and_location_cues": ["Seattle store"],
            }
        )

    mock_models = _MockModelsAPI(responder)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=mock_models, files=_MockFilesAPI()),
        registry=reg,
        rate_limiter=ModelRateLimiter(reg, tmp_path / "rpd.json"),
        usage_tracker=UsageTracker(tmp_path / "usage.jsonl", reg),
    )
    inspector = CreativeInspector(
        client=client, paths=paths, cache_dir=tmp_path / "cache"
    )

    # Text-only ad makes 0 calls
    txt_res = inspector.inspect_ad_creative(["ad_txt"])["ads"][0]
    assert txt_res["media_type"] == "text_only"
    assert txt_res["copy"] == "<data>Text only copy</data>"
    assert len(mock_models.calls) == 0

    # Two ads sharing media/shared.jpg trigger only 1 API call total!
    shared_res = inspector.inspect_ad_creative(["ad_img1", "ad_img2"])["ads"]
    assert len(mock_models.calls) == 1
    assert shared_res[0]["cache_hit"] is False
    assert shared_res[1]["cache_hit"] is True
    assert shared_res[0]["creative_details"]["visual_summary"] == "<data>One cup on counter</data>"
    assert shared_res[0]["creative_details"]["object_counts"] == {"cups": 1}

    # Carousel reuses cached shared.jpg and only calls API once for slide2.jpg
    car_res = inspector.inspect_ad_creative(["ad_car"])["ads"][0]
    assert len(mock_models.calls) == 2
    assert car_res["media_type"] == "carousel_images"
    assert car_res["slides"][0]["cache_hit"] is True
    assert car_res["slides"][1]["cache_hit"] is False

    # Changing bytes on disk invalidates SHA-256 cache cleanly
    (tmp_path / "dataset" / "media" / "shared.jpg").write_bytes(b"fake-jpg-bytes-v2")
    inspector.inspect_ad_creative(["ad_img1"])
    assert len(mock_models.calls) == 3


def test_video_native_upload_polling_cleanup_and_ffmpeg_fallback(tmp_path: Path, monkeypatch: Any) -> None:
    _setup_creative_db(tmp_path)
    paths = get_dataset_paths(tmp_path)
    reg = config.load_model_registry("")

    monkeypatch.setattr("creative_tools.get_video_duration_sec", lambda _p: 15.0)
    monkeypatch.setattr("creative_tools.time.sleep", lambda _s: None)

    video_json = json.dumps(
        {
            "visual_summary": "Phone app order demo",
            "opening_hook": "Person holding cup",
            "hook_timestamp": "00:00–00:03",
            "timeline": [
                {
                    "timestamp_range": "00:03–00:04",
                    "visual_scene": "Phone screen",
                    "on_screen_text": "Order ahead in the app",
                    "audio_voiceover": "Skip the line",
                    "cta_or_ui_shown": "Pickup selector",
                }
            ],
            "cta_appearances": [{"timestamp_range": "00:03–00:04", "cta_text": "Install"}],
            "offers_and_prices": [],
            "audio_summary": "Upbeat voiceover",
            "product_and_location_cues": ["Seattle"],
        }
    )

    files_api = _MockFilesAPI(fail_upload=False)
    models_api = _MockModelsAPI(lambda _m, _c, _cfg, _n: video_json)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=models_api, files=files_api),
        registry=reg,
        rate_limiter=ModelRateLimiter(reg, tmp_path / "rpd1.json"),
        usage_tracker=UsageTracker(tmp_path / "usage1.jsonl", reg),
    )
    inspector = CreativeInspector(
        client=client, paths=paths, cache_dir=tmp_path / "cache1", poll_interval_sec=0.0
    )
    vid_res = inspector.inspect_ad_creative(["ad_vid"])["ads"][0]
    assert vid_res["analysis_mode"] == "native_video"
    assert files_api.get_polls == 1
    assert files_api.deleted_names == ["files/mock_1"]
    assert models_api.calls[0]["config"].media_resolution == types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
    seg = vid_res["creative_details"]["timeline"][0]
    assert seg["timestamp_range"] == "00:03–00:04"
    assert seg["on_screen_text"] == "<data>Order ahead in the app</data>"

    # Verify ffmpeg keyframe fallback runs when native video upload fails
    real_mp4 = next(get_dataset_paths().media_dir.rglob("*.mp4"))
    (tmp_path / "dataset" / "media" / "clip.mp4").write_bytes(real_mp4.read_bytes())
    real_dur = get_video_duration_sec(tmp_path / "dataset" / "media" / "clip.mp4")
    monkeypatch.setattr("creative_tools.get_video_duration_sec", lambda _p: real_dur)

    files_fail = _MockFilesAPI(fail_upload=True)
    models_fb = _MockModelsAPI(lambda _m, _c, _cfg, _n: video_json)
    client_fb = GeminiClient(
        sdk_client=SimpleNamespace(models=models_fb, files=files_fail),
        registry=reg,
        rate_limiter=ModelRateLimiter(reg, tmp_path / "rpd2.json"),
        usage_tracker=UsageTracker(tmp_path / "usage2.jsonl", reg),
    )
    inspector_fb = CreativeInspector(
        client=client_fb, paths=paths, cache_dir=tmp_path / "cache2"
    )
    fb_res = inspector_fb.inspect_ad_creative(["ad_vid"])["ads"][0]
    assert fb_res["analysis_mode"] == "ffmpeg_keyframes"
    assert models_fb.calls[0]["model"] in config.IMAGE_MODELS
