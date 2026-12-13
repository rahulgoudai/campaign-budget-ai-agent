"""Cached multimodal creative inspector for images, carousels, and videos."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Any

from google.genai import types

from config import IMAGE_MODELS, VIDEO_MODELS, get_runtime_paths
from dataset_paths import DatasetPaths, get_dataset_paths, open_sqlite_readonly
from evidence_tools import wrap_untrusted_text
from gemini_client import GeminiClient

CREATIVE_SCHEMA_VERSION = "v1"

NON_WRAPPED_KEYS: frozenset[str] = frozenset(
    {
        "ad_id",
        "ad_source",
        "brand",
        "media_type",
        "media_count",
        "rel_path",
        "file_sha256",
        "schema_version",
        "timestamp_range",
        "hook_timestamp",
        "duration_sec",
        "cache_hit",
        "model",
        "analysis_mode",
        "slide_index",
        "object_counts",
        "error",
    }
)

IMAGE_EXTRACTION_PROMPT = """Analyze this advertising creative image carefully as raw marketing data.
Return ONLY a single JSON object with these keys:
- "visual_summary": concise description of people, objects, setting, layout, and visual clarity/clutter
- "object_counts": object mapping notable countable items shown (e.g., {"cups": 1, "phones": 1})
- "on_screen_text": exact verbatim text, headlines, prices, promo dates, disclaimers, and badges visible in the image (list of strings)
- "offers_and_prices": any discounts, bundles, promo terms, deadlines, or prices shown (list of strings)
- "cta_shown": exact visible call-to-action button or badge text (string or null)
- "product_and_location_cues": specific product models, UI screens, store/city/language cues visible (list of strings)
Be precise and do not invent unreadable details."""

VIDEO_EXTRACTION_PROMPT = """Analyze this advertising video (visuals + audio) carefully as raw marketing data.
Return ONLY a single JSON object with these keys:
- "visual_summary": concise overview of the video concept, product/UI shown, and visual clarity
- "opening_hook": what happens in the opening 00:00–00:03 (visual, on-screen text, audio)
- "hook_timestamp": timestamp range of the opening hook, e.g. "00:00–00:03"
- "timeline": list of chronological segments, each an object with:
    {"timestamp_range": "mm:ss–mm:ss", "visual_scene": "...", "on_screen_text": "...", "audio_voiceover": "...", "cta_or_ui_shown": "..."}
- "cta_appearances": list of {"timestamp_range": "mm:ss–mm:ss", "cta_text": "..."}
- "offers_and_prices": any offers, discounts, prices, or deadlines shown/spoken (list of strings)
- "audio_summary": concise summary of spoken voiceover/narration and key audio cues
- "product_and_location_cues": specific product models, UI screens, or city/language cues shown (list of strings)
Use exact mm:ss timestamps measured from 00:00."""


def compute_file_sha256(file_path: Path) -> str:
    """Compute hex SHA-256 digest of a media file."""
    digest = hashlib.sha256()
    with file_path.open("rb") as handle:
        while chunk := handle.read(65536):
            digest.update(chunk)
    return digest.hexdigest()


def get_video_duration_sec(video_path: Path) -> float | None:
    """Return video duration in seconds via ffprobe, or None if unavailable."""
    try:
        out = subprocess.check_output(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "format=duration",
                "-of",
                "default=noprint_wrappers=1:nokey=1",
                str(video_path),
            ],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=15,
        ).strip()
        return round(float(out), 2) if out else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def choose_video_media_resolution(duration_sec: float | None) -> types.MediaResolution:
    """Use MEDIUM resolution for <=45s videos and LOW for longer videos."""
    if duration_sec is not None and duration_sec <= 45.0:
        return types.MediaResolution.MEDIA_RESOLUTION_MEDIUM
    return types.MediaResolution.MEDIA_RESOLUTION_LOW


def cache_path_for_media(cache_dir: Path, rel_path: str, file_sha256: str) -> Path:
    """Build deterministic cache path keyed by schema, relative path, and SHA-256."""
    composite = f"{CREATIVE_SCHEMA_VERSION}:{rel_path}:{file_sha256}".encode("utf-8")
    key_hash = hashlib.sha256(composite).hexdigest()[:16]
    safe_stem = re.sub(r"[^a-zA-Z0-9_-]+", "_", Path(rel_path).stem)[:40]
    return cache_dir / f"{safe_stem}_{key_hash}.json"


def parse_json_object(raw_text: str) -> dict[str, Any]:
    """Parse JSON object from model text, tolerating markdown code fences."""
    cleaned = raw_text.strip()
    if cleaned.startswith("```"):
        cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
        cleaned = re.sub(r"\s*```$", "", cleaned)
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, dict):
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
        if match:
            parsed = json.loads(match.group(0))
            if isinstance(parsed, dict):
                return parsed
    raise ValueError(f"Expected JSON object in creative extraction output, got: {raw_text[:200]!r}")


def wrap_untrusted_structure(value: Any, key_name: str = "") -> Any:
    """Recursively wrap descriptive/OCR/audio strings in <data> delimiters."""
    if isinstance(value, dict):
        return {k: wrap_untrusted_structure(v, k) for k, v in value.items()}
    if isinstance(value, list):
        return [wrap_untrusted_structure(item, key_name) for item in value]
    if isinstance(value, str):
        if key_name in NON_WRAPPED_KEYS or not value.strip():
            return value
        if value.startswith("<data"):
            return value
        return wrap_untrusted_text(value)
    return value


def extract_ffmpeg_keyframes(
    video_path: Path, output_dir: Path, duration_sec: float | None, max_frames: int = 10
) -> list[tuple[str, Path]]:
    """Extract evenly spaced JPEG keyframes via ffmpeg with mm:ss timestamp labels."""
    dur = duration_sec if (duration_sec and duration_sec > 0) else 20.0
    interval = max(1.0, dur / float(max_frames))
    fps_expr = f"1/{interval:.3f}"
    pattern = output_dir / "frame_%03d.jpg"
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            f"fps={fps_expr}",
            "-frames:v",
            str(max_frames),
            str(pattern),
        ],
        check=True,
        timeout=30,
    )
    frames = sorted(output_dir.glob("frame_*.jpg"))
    labeled: list[tuple[str, Path]] = []
    for idx, frame_path in enumerate(frames):
        sec = int(round(idx * interval))
        ts = f"{sec // 60:02d}:{sec % 60:02d}"
        labeled.append((ts, frame_path))
    return labeled


class CreativeInspector:
    """Disk-cached multimodal creative analyzer keyed by unique media file hash."""

    def __init__(
        self,
        *,
        client: GeminiClient | None = None,
        paths: DatasetPaths | None = None,
        cache_dir: Path | None = None,
        poll_interval_sec: float = 1.5,
        poll_timeout_sec: float = 90.0,
    ) -> None:
        self._paths = paths or get_dataset_paths()
        self._cache_dir = cache_dir or get_runtime_paths(self._paths.repo_root).creative_cache_dir
        self._client = client
        self._poll_interval = poll_interval_sec
        self._poll_timeout = poll_timeout_sec
        self._lock = threading.Lock()

    def _get_client(self) -> GeminiClient:
        with self._lock:
            if self._client is None:
                self._client = GeminiClient()
            return self._client

    def _resolve_media_path(self, rel_path: str) -> Path:
        candidate = self._paths.dataset_dir / rel_path
        if candidate.is_file():
            return candidate
        alt = self._paths.repo_root / rel_path
        if alt.is_file():
            return alt
        raise FileNotFoundError(f"Media file not found: {rel_path}")

    def _load_cache(self, cache_file: Path, rel_path: str, file_sha256: str) -> dict[str, Any] | None:
        if not cache_file.is_file():
            return None
        try:
            data = json.loads(cache_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if (
            data.get("schema_version") == CREATIVE_SCHEMA_VERSION
            and data.get("rel_path") == rel_path
            and data.get("file_sha256") == file_sha256
        ):
            return data
        return None

    def _save_cache(self, cache_file: Path, payload: dict[str, Any]) -> None:
        with self._lock:
            self._cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_file.with_name(f"{cache_file.name}.{threading.get_ident()}.tmp")
            tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
            os.replace(tmp, cache_file)

    def _analyze_image(self, abs_path: Path, rel_path: str) -> tuple[dict[str, Any], str, str]:
        img_bytes = abs_path.read_bytes()
        contents = [
            types.Part.from_text(text=IMAGE_EXTRACTION_PROMPT),
            types.Part.from_bytes(data=img_bytes, mime_type="image/jpeg"),
        ]
        res = self._get_client().generate_content(
            models=IMAGE_MODELS,
            contents=contents,
            purpose="creative_image",
            run_phase="media_cache",
            case_id=rel_path,
            media_resolution=types.MediaResolution.MEDIA_RESOLUTION_HIGH,
            response_mime_type="application/json",
            thinking_level="minimal",
        )
        return parse_json_object(res.text), res.model, "native_image"

    def _analyze_video_native(
        self, abs_path: Path, rel_path: str, duration_sec: float | None
    ) -> tuple[dict[str, Any], str, str]:
        client = self._get_client()
        sdk = client.sdk_client
        uploaded = sdk.files.upload(
            file=str(abs_path),
            config=types.UploadFileConfig(mime_type="video/mp4", display_name=abs_path.name),
        )
        try:
            deadline = time.monotonic() + self._poll_timeout
            while str(getattr(uploaded, "state", "")).endswith("PROCESSING"):
                if time.monotonic() > deadline:
                    raise TimeoutError(f"Timed out waiting for uploaded file {uploaded.name}")
                time.sleep(self._poll_interval)
                uploaded = sdk.files.get(name=uploaded.name)
            if str(getattr(uploaded, "state", "")).endswith("FAILED"):
                raise RuntimeError(f"Video processing failed for {rel_path}: {getattr(uploaded, 'error', '')}")

            media_res = choose_video_media_resolution(duration_sec)
            prompt = (
                f"{VIDEO_EXTRACTION_PROMPT}\n"
                f"Known video duration: {duration_sec} seconds."
                if duration_sec is not None
                else VIDEO_EXTRACTION_PROMPT
            )
            file_part = types.Part.from_uri(
                file_uri=uploaded.uri,
                mime_type=getattr(uploaded, "mime_type", None) or "video/mp4",
            )
            res = client.generate_content(
                models=VIDEO_MODELS,
                contents=[types.Part.from_text(text=prompt), file_part],
                purpose="creative_video",
                run_phase="media_cache",
                case_id=rel_path,
                media_resolution=media_res,
                response_mime_type="application/json",
                thinking_level="minimal",
            )
            return parse_json_object(res.text), res.model, "native_video"
        finally:
            try:
                sdk.files.delete(name=uploaded.name)
            except Exception:
                pass

    def _analyze_video_ffmpeg_fallback(
        self, abs_path: Path, rel_path: str, duration_sec: float | None
    ) -> tuple[dict[str, Any], str, str]:
        with tempfile.TemporaryDirectory() as tmp_dir:
            frames = extract_ffmpeg_keyframes(abs_path, Path(tmp_dir), duration_sec)
            if not frames:
                raise RuntimeError(f"ffmpeg extracted zero frames for {rel_path}")
            parts: list[Any] = [
                types.Part.from_text(
                    text=(
                        f"{VIDEO_EXTRACTION_PROMPT}\n"
                        f"Video duration: {duration_sec}s. Below are labeled keyframes in time order; "
                        "note audio is unavailable in keyframe fallback."
                    )
                )
            ]
            for ts, frame_path in frames:
                parts.append(types.Part.from_text(text=f"[Frame at {ts}]"))
                parts.append(types.Part.from_bytes(data=frame_path.read_bytes(), mime_type="image/jpeg"))

            res = self._get_client().generate_content(
                models=IMAGE_MODELS,
                contents=parts,
                purpose="creative_video_fallback",
                run_phase="media_cache",
                case_id=rel_path,
                media_resolution=types.MediaResolution.MEDIA_RESOLUTION_MEDIUM,
                response_mime_type="application/json",
                thinking_level="minimal",
            )
            return parse_json_object(res.text), res.model, "ffmpeg_keyframes"

    def inspect_media_file(self, rel_path: str) -> dict[str, Any]:
        """Inspect one unique media file by SHA-256 cache or multimodal call."""
        abs_path = self._resolve_media_path(rel_path)
        file_sha = compute_file_sha256(abs_path)
        cache_file = cache_path_for_media(self._cache_dir, rel_path, file_sha)
        cached = self._load_cache(cache_file, rel_path, file_sha)
        if cached is not None:
            return {**cached, "cache_hit": True}

        ext = abs_path.suffix.lower()
        if ext in (".jpg", ".jpeg", ".png", ".webp"):
            analysis, model_used, mode = self._analyze_image(abs_path, rel_path)
            duration_sec = None
            media_type = "image"
        elif ext == ".mp4":
            duration_sec = get_video_duration_sec(abs_path)
            media_type = "video"
            try:
                analysis, model_used, mode = self._analyze_video_native(
                    abs_path, rel_path, duration_sec
                )
            except Exception as exc:
                if "GEMINI_API_KEY" in str(exc):
                    raise
                analysis, model_used, mode = self._analyze_video_ffmpeg_fallback(
                    abs_path, rel_path, duration_sec
                )
        else:
            raise ValueError(f"Unsupported media file extension: {rel_path}")

        record = {
            "schema_version": CREATIVE_SCHEMA_VERSION,
            "rel_path": rel_path,
            "file_sha256": file_sha,
            "media_type": media_type,
            "duration_sec": duration_sec,
            "model": model_used,
            "analysis_mode": mode,
            "analysis": analysis,
        }
        self._save_cache(cache_file, record)
        return {**record, "cache_hit": False}

    def _load_ads_rows(self, ad_ids: list[str]) -> dict[str, dict[str, Any]]:
        if not ad_ids:
            return {}
        placeholders = ",".join("?" for _ in ad_ids)
        with open_sqlite_readonly(self._paths.sqlite_dbs["ads"]) as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    f"SELECT * FROM ads WHERE ad_id IN ({placeholders})", ad_ids
                ).fetchall()
            ]
        return {r["ad_id"]: r for r in rows}

    def inspect_ad_creative(self, ad_ids: list[str]) -> dict[str, Any]:
        """Coarse-grained tool inspecting text and cached visual/video details for ad_ids."""
        ads_by_id = self._load_ads_rows(ad_ids)
        results: list[dict[str, Any]] = []

        for aid in ad_ids:
            ad = ads_by_id.get(aid)
            if ad is None:
                results.append({"ad_id": aid, "error": f"Unknown ad_id: {aid}"})
                continue

            media_files = [
                line.strip()
                for line in (ad["media_path"] or "").splitlines()
                if line.strip()
            ]
            entry: dict[str, Any] = {
                "ad_id": aid,
                "ad_source": ad["ad_source"],
                "brand": ad["brand"],
                "copy": wrap_untrusted_text(ad["ad_copy"]),
                "cta": wrap_untrusted_text(ad["cta"]),
                "media_count": len(media_files),
            }
            if not media_files:
                entry["media_type"] = "text_only"
            elif len(media_files) == 1 and media_files[0].lower().endswith(".mp4"):
                media_rec = self.inspect_media_file(media_files[0])
                entry["media_type"] = "video"
                entry["rel_path"] = media_rec["rel_path"]
                entry["duration_sec"] = media_rec["duration_sec"]
                entry["analysis_mode"] = media_rec["analysis_mode"]
                entry["cache_hit"] = media_rec["cache_hit"]
                entry["creative_details"] = wrap_untrusted_structure(media_rec["analysis"])
            elif len(media_files) == 1:
                media_rec = self.inspect_media_file(media_files[0])
                entry["media_type"] = "image"
                entry["rel_path"] = media_rec["rel_path"]
                entry["analysis_mode"] = media_rec["analysis_mode"]
                entry["cache_hit"] = media_rec["cache_hit"]
                entry["creative_details"] = wrap_untrusted_structure(media_rec["analysis"])
            else:
                slides = []
                for idx, mp in enumerate(media_files, start=1):
                    media_rec = self.inspect_media_file(mp)
                    slides.append(
                        {
                            "slide_index": idx,
                            "rel_path": mp,
                            "cache_hit": media_rec["cache_hit"],
                            "creative_details": wrap_untrusted_structure(media_rec["analysis"]),
                        }
                    )
                entry["media_type"] = "carousel_images"
                entry["slides"] = slides
            results.append(entry)

        return {"ads": results}

    def list_unique_media_paths(self) -> list[str]:
        """Return sorted unique media relative paths referenced in ads.sqlite."""
        with open_sqlite_readonly(self._paths.sqlite_dbs["ads"]) as conn:
            rows = conn.execute("SELECT media_path FROM ads").fetchall()
        unique: set[str] = set()
        for r in rows:
            for line in (r["media_path"] or "").splitlines():
                if line.strip():
                    unique.add(line.strip())
        return sorted(unique)

    def warm_cache_all(self) -> dict[str, Any]:
        """Inspect and cache every unique media file in ads.sqlite once."""
        paths = self.list_unique_media_paths()
        hits = 0
        analyzed = 0
        for rel_path in paths:
            res = self.inspect_media_file(rel_path)
            if res["cache_hit"]:
                hits += 1
            else:
                analyzed += 1
        return {"total_unique_media": len(paths), "cache_hits": hits, "newly_analyzed": analyzed}


_DEFAULT_INSPECTOR: CreativeInspector | None = None


def inspect_ad_creative(ad_ids: list[str]) -> dict[str, Any]:
    """Tool entrypoint returning text and cached media details for ad_ids."""
    global _DEFAULT_INSPECTOR
    if _DEFAULT_INSPECTOR is None:
        _DEFAULT_INSPECTOR = CreativeInspector()
    return _DEFAULT_INSPECTOR.inspect_ad_creative(ad_ids)


def _run_cli() -> None:
    parser = argparse.ArgumentParser(description="Cached multimodal creative inspector CLI.")
    parser.add_argument("--smoke", action="store_true", help="Inspect 1 sample jpg and 1 sample mp4 if GEMINI_API_KEY is set.")
    parser.add_argument("--warm-cache", action="store_true", help="Analyze and cache all 88 unique media files once.")
    parser.add_argument("--ads", nargs="+", help="Inspect one or more ad_ids.")
    args = parser.parse_args()

    inspector = CreativeInspector()
    if args.smoke:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            print("GEMINI_API_KEY is not set; skipping live creative smoke check.")
            return
        unique = inspector.list_unique_media_paths()
        sample_jpg = next(p for p in unique if p.endswith(".jpg"))
        sample_mp4 = next(p for p in unique if p.endswith(".mp4"))
        print("1) Live JPG check:", sample_jpg)
        jpg_res = inspector.inspect_media_file(sample_jpg)
        print("   mode=", jpg_res["analysis_mode"], "model=", jpg_res["model"], "cache_hit=", jpg_res["cache_hit"])
        print("2) Live MP4 check:", sample_mp4)
        mp4_res = inspector.inspect_media_file(sample_mp4)
        print("   mode=", mp4_res["analysis_mode"], "model=", mp4_res["model"], "dur=", mp4_res["duration_sec"], "cache_hit=", mp4_res["cache_hit"])
    elif args.warm_cache:
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            print("GEMINI_API_KEY is not set; cannot run --warm-cache.")
            return
        print(json.dumps(inspector.warm_cache_all(), indent=2))
    elif args.ads:
        print(json.dumps(inspector.inspect_ad_creative(args.ads), indent=2, ensure_ascii=False))
    else:
        parser.print_help()


if __name__ == "__main__":
    _run_cli()
