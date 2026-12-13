"""Configuration, model rate-limit registry, routing chains, and runtime paths."""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, replace
from pathlib import Path

DEFAULT_RPM_SAFETY_FACTOR: float = 0.85
DEFAULT_TPM_SAFETY_FACTOR: float = 0.85

VIDEO_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
)

IMAGE_MODELS: tuple[str, ...] = (
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
)

AGENT_MODELS: tuple[str, ...] = (
    "gemini-3.5-flash-lite",
    "gemini-3.1-flash-lite",
    "gemma-4-31b-it",
)

ESCALATION_MODELS: tuple[str, ...] = (
    "gemini-4-hydrogen",
    "gemini-3.8-flash",
    "gemini-3.6-flash",
    "gemini-3-flash-preview",
    "gemini-2.5-flash-lite",
)

EVAL_MODELS: tuple[str, ...] = (
    "gemma-4-31b-it",
    "gemma-4-26b-a4b-it",
    "gemini-3.1-flash-lite",
    "gemini-3.5-flash-lite",
)


@dataclass(frozen=True)
class ModelSpec:
    """Rate limits, capabilities, and thinking configuration for one model."""

    name: str
    family: str
    rpm: int
    tpm: int
    rpd: int
    capabilities: tuple[str, ...]
    supported_thinking_levels: tuple[str, ...]
    default_thinking_level: str | None = None
    supports_media_resolution: bool = True
    is_escalation: bool = False
    ref_input_per_1m_usd: float = 0.0
    ref_output_per_1m_usd: float = 0.0


@dataclass(frozen=True)
class RuntimePaths:
    """Locations for mutable runtime state (kept under .runtime/, outside code/)."""

    repo_root: Path
    runtime_dir: Path
    rpd_state_file: Path
    usage_log_file: Path
    creative_cache_dir: Path
    checkpoints_dir: Path
    code_traces_dir: Path
    evaluation_dir: Path


DEFAULT_MODEL_REGISTRY: dict[str, ModelSpec] = {
    "gemini-3.5-flash-lite": ModelSpec(
        name="gemini-3.5-flash-lite",
        family="flash-lite",
        rpm=15,
        tpm=250_000,
        rpd=500,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="low",
        is_escalation=False,
        ref_input_per_1m_usd=0.10,
        ref_output_per_1m_usd=0.40,
    ),
    "gemini-3.1-flash-lite": ModelSpec(
        name="gemini-3.1-flash-lite",
        family="flash-lite",
        rpm=15,
        tpm=250_000,
        rpd=500,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="low",
        is_escalation=False,
        ref_input_per_1m_usd=0.10,
        ref_output_per_1m_usd=0.40,
    ),
    "gemma-4-31b-it": ModelSpec(
        name="gemma-4-31b-it",
        family="gemma-4",
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        capabilities=("text", "image", "tools"),
        supported_thinking_levels=("minimal", "high"),
        default_thinking_level="minimal",
        supports_media_resolution=False,
        is_escalation=False,
        ref_input_per_1m_usd=0.0,
        ref_output_per_1m_usd=0.0,
    ),
    "gemma-4-26b-a4b-it": ModelSpec(
        name="gemma-4-26b-a4b-it",
        family="gemma-4",
        rpm=30,
        tpm=16_000,
        rpd=14_400,
        capabilities=("text", "image", "tools"),
        supported_thinking_levels=("minimal", "high"),
        default_thinking_level="minimal",
        supports_media_resolution=False,
        is_escalation=False,
        ref_input_per_1m_usd=0.0,
        ref_output_per_1m_usd=0.0,
    ),
    "gemini-4-hydrogen": ModelSpec(
        name="gemini-4-hydrogen",
        family="escalation",
        rpm=5,
        tpm=250_000,
        rpd=20,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=("low", "medium", "high", "xhigh"),
        default_thinking_level="high",
        is_escalation=True,
        ref_input_per_1m_usd=1.25,
        ref_output_per_1m_usd=10.00,
    ),
    "gemini-3.8-flash": ModelSpec(
        name="gemini-3.8-flash",
        family="escalation",
        rpm=5,
        tpm=250_000,
        rpd=20,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=("low", "medium", "high"),
        default_thinking_level="high",
        is_escalation=True,
        ref_input_per_1m_usd=0.30,
        ref_output_per_1m_usd=2.50,
    ),
    "gemini-3.6-flash": ModelSpec(
        name="gemini-3.6-flash",
        family="escalation",
        rpm=5,
        tpm=250_000,
        rpd=20,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="high",
        is_escalation=True,
        ref_input_per_1m_usd=0.30,
        ref_output_per_1m_usd=2.50,
    ),
    "gemini-3-flash-preview": ModelSpec(
        name="gemini-3-flash-preview",
        family="escalation",
        rpm=5,
        tpm=250_000,
        rpd=20,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=("minimal", "low", "medium", "high"),
        default_thinking_level="high",
        is_escalation=True,
        ref_input_per_1m_usd=0.30,
        ref_output_per_1m_usd=2.50,
    ),
    "gemini-2.5-flash-lite": ModelSpec(
        name="gemini-2.5-flash-lite",
        family="escalation",
        rpm=10,
        tpm=250_000,
        rpd=20,
        capabilities=("text", "image", "video", "audio", "tools"),
        supported_thinking_levels=(),
        default_thinking_level=None,
        supports_media_resolution=False,
        is_escalation=True,
        ref_input_per_1m_usd=0.10,
        ref_output_per_1m_usd=0.40,
    ),
}


def get_runtime_paths(repo_root: Path | None = None) -> RuntimePaths:
    """Resolve runtime and evaluation directories relative to repository root."""
    root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    runtime_dir = root / ".runtime"
    return RuntimePaths(
        repo_root=root,
        runtime_dir=runtime_dir,
        rpd_state_file=runtime_dir / "rpd_state.json",
        usage_log_file=runtime_dir / "usage.jsonl",
        creative_cache_dir=runtime_dir / "creative_cache",
        checkpoints_dir=runtime_dir / "checkpoints",
        code_traces_dir=root / "code" / "traces",
        evaluation_dir=root / "code" / "evaluation",
    )


def load_model_registry(override_json: str | None = None) -> dict[str, ModelSpec]:
    """Return the model registry, applying optional env JSON limit overrides."""
    registry = dict(DEFAULT_MODEL_REGISTRY)
    raw = (
        override_json
        if override_json is not None
        else os.environ.get("ORCHESTRATE_MODEL_LIMITS_JSON", "").strip()
    )
    if not raw:
        return registry

    overrides = json.loads(raw)
    if not isinstance(overrides, dict):
        raise ValueError("ORCHESTRATE_MODEL_LIMITS_JSON must be a JSON object")

    for model_name, patch in overrides.items():
        if model_name not in registry or not isinstance(patch, dict):
            continue
        spec = registry[model_name]
        registry[model_name] = replace(
            spec,
            rpm=int(patch.get("rpm", spec.rpm)),
            tpm=int(patch.get("tpm", spec.tpm)),
            rpd=int(patch.get("rpd", spec.rpd)),
        )
    return registry


def resolve_thinking_level(spec: ModelSpec, requested: str | None) -> str | None:
    """Return a model-supported thinking_level, or None if unsupported."""
    supported = spec.supported_thinking_levels
    if not supported:
        return None
    if requested is None:
        return spec.default_thinking_level

    level = requested.strip().lower()
    if level in supported:
        return level

    fallback_order = {
        "minimal": ("minimal", "low", "medium", "high"),
        "low": ("low", "minimal", "medium", "high"),
        "medium": ("medium", "high", "low", "minimal"),
        "high": ("high", "xhigh", "medium", "low"),
        "xhigh": ("xhigh", "high", "medium"),
    }
    for candidate in fallback_order.get(level, ()):
        if candidate in supported:
            return candidate
    return spec.default_thinking_level


def get_gemini_api_key() -> str:
    """Load GEMINI_API_KEY strictly from environment variables."""
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not set in the environment. Export it before running live calls."
        )
    return api_key
