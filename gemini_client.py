"""Rate-limited Google Gemini Developer API client with model rotation and tool loop."""

from __future__ import annotations

import json
import random
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from google import genai
from google.genai import errors, types

from config import (
    ModelSpec,
    get_gemini_api_key,
    get_runtime_paths,
    load_model_registry,
    resolve_thinking_level,
)
from rate_limiter import ModelRateLimiter
from usage_tracker import UsageTracker

FORBIDDEN_CONFIG_FIELDS: frozenset[str] = frozenset({"temperature", "top_p", "top_k"})


@dataclass(frozen=True)
class GeminiCallResult:
    """Result and token metrics for a single generate_content call."""

    model: str
    response: Any
    text: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cached_tokens: int
    total_tokens: int
    latency_ms: float


@dataclass(frozen=True)
class ToolLoopResult:
    """Final output and trace from a bounded multi-turn tool-calling run."""

    final_text: str
    models_used: tuple[str, ...]
    iterations: int
    tool_events: tuple[dict[str, Any], ...]
    total_tokens: int
    short_circuited_plan: dict[str, Any] | None = None


def build_generate_config(
    spec: ModelSpec,
    *,
    system_instruction: str | None = None,
    tools: Sequence[Any] | None = None,
    disable_afc: bool = False,
    thinking_level: str | None = None,
    media_resolution: types.MediaResolution | str | None = None,
    response_mime_type: str | None = None,
    response_schema: Any = None,
    max_output_tokens: int | None = None,
) -> types.GenerateContentConfig:
    """Build GenerateContentConfig safely without deprecated sampling fields."""
    kwargs: dict[str, Any] = {}
    if system_instruction is not None:
        kwargs["system_instruction"] = system_instruction
    if tools is not None:
        kwargs["tools"] = list(tools)
    if disable_afc:
        kwargs["automatic_function_calling"] = types.AutomaticFunctionCallingConfig(
            disable=True
        )
    resolved_thinking = resolve_thinking_level(spec, thinking_level)
    if resolved_thinking is not None:
        kwargs["thinking_config"] = types.ThinkingConfig(
            thinking_level=resolved_thinking
        )
    if media_resolution is not None and spec.supports_media_resolution:
        kwargs["media_resolution"] = media_resolution
    if response_mime_type is not None:
        kwargs["response_mime_type"] = response_mime_type
    if response_schema is not None:
        kwargs["response_schema"] = response_schema
    if max_output_tokens is not None:
        kwargs["max_output_tokens"] = max_output_tokens

    assert not (FORBIDDEN_CONFIG_FIELDS & set(kwargs)), (
        "Deprecated sampling parameters must never be passed"
    )
    return types.GenerateContentConfig(**kwargs)


def estimate_request_tokens(
    contents: Any, system_instruction: str | None = None
) -> int:
    """Estimate input tokens conservatively to enforce client-side TPM buckets."""
    char_count = len(system_instruction) if system_instruction else 0
    media_overhead = 0

    def _walk(item: Any) -> None:
        nonlocal char_count, media_overhead
        if isinstance(item, str):
            char_count += len(item)
        elif isinstance(item, (list, tuple)):
            for sub in item:
                _walk(sub)
        elif hasattr(item, "parts") and getattr(item, "parts"):
            for part in item.parts:
                _walk(part)
        elif hasattr(item, "text") and getattr(item, "text"):
            char_count += len(str(item.text))
        elif hasattr(item, "function_call") and getattr(item, "function_call"):
            char_count += len(str(item.function_call))
        elif hasattr(item, "function_response") and getattr(item, "function_response"):
            char_count += len(str(item.function_response))
        else:
            media_overhead += 512

    _walk(contents)
    return max(1, (char_count // 4) + media_overhead + 128)


def classify_api_error(exc: Exception) -> tuple[str, int | None, str]:
    """Classify an API/network exception into rotation/retry/fatal categories."""
    if isinstance(exc, errors.APIError):
        code = getattr(exc, "code", None)
        status = str(getattr(exc, "status", "") or "").upper()
        message = str(getattr(exc, "message", "") or str(exc))
        msg_lower = message.lower()

        if code == 404 or "NOT_FOUND" in status or "not found" in msg_lower or "not supported" in msg_lower:
            return "not_found", code, message
        if code == 429 or "RESOURCE_EXHAUSTED" in status:
            daily_markers = ("perday", "per_day", "requestsperday", "daily", "limit: 0")
            if any(marker in msg_lower.replace(" ", "") for marker in daily_markers) or "daily" in msg_lower:
                return "daily_quota", code, message
            return "transient", code, message
        if code in (408, 500, 502, 503, 504):
            return "transient", code, message
        return "fatal", code, message

    if isinstance(exc, (TimeoutError, ConnectionError, OSError)):
        return "transient", None, str(exc)
    return "fatal", None, str(exc)


def _extract_usage(response: Any) -> tuple[int, int, int, int, int]:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return 0, 0, 0, 0, 0
    in_tok = int(getattr(meta, "prompt_token_count", 0) or 0)
    out_tok = int(getattr(meta, "candidates_token_count", 0) or 0)
    think_tok = int(getattr(meta, "thoughts_token_count", 0) or 0)
    cached_tok = int(getattr(meta, "cached_content_token_count", 0) or 0)
    total_tok = int(
        getattr(meta, "total_token_count", 0) or (in_tok + out_tok + think_tok)
    )
    return in_tok, out_tok, think_tok, cached_tok, total_tok


def _safe_response_text(response: Any) -> str:
    candidates = list(getattr(response, "candidates", None) or [])
    if candidates and getattr(candidates[0], "content", None) is not None:
        parts = list(getattr(candidates[0].content, "parts", None) or [])
        text_chunks = [
            str(p.text)
            for p in parts
            if getattr(p, "text", None) and not getattr(p, "thought", False)
        ]
        return "".join(text_chunks)
    try:
        return str(getattr(response, "text", None) or "")
    except ValueError:
        return ""


def _compact_trace_args(fn_name: str, fn_args: dict[str, Any]) -> dict[str, Any]:
    """Keep tool trace args readable and avoid duplicating full plan JSON in events."""
    if fn_name == "validate_plan" and "plan_json" in fn_args:
        return {
            "case_id": fn_args.get("case_id"),
            "plan_json": "<validated_plan_omitted_for_brevity>",
        }
    return fn_args


class GeminiClient:
    """Shared Gemini wrapper enforcing rate limits, rotation, backoff, and logging."""

    def __init__(
        self,
        *,
        sdk_client: Any = None,
        registry: dict[str, ModelSpec] | None = None,
        rate_limiter: ModelRateLimiter | None = None,
        usage_tracker: UsageTracker | None = None,
        sleeper: Callable[[float], None] = time.sleep,
        max_retries_per_model: int = 2,
        base_backoff_sec: float = 1.5,
    ) -> None:
        paths = get_runtime_paths()
        self._registry = registry or load_model_registry()
        self._limiter = rate_limiter or ModelRateLimiter(
            self._registry, paths.rpd_state_file, sleeper=sleeper
        )
        self._tracker = usage_tracker or UsageTracker(
            paths.usage_log_file, self._registry
        )
        self._sdk_client = sdk_client
        self._sdk_lock = threading.Lock()
        self._sleep = sleeper
        self._max_retries = max_retries_per_model
        self._base_backoff = base_backoff_sec

    def _get_sdk_client(self) -> Any:
        with self._sdk_lock:
            if self._sdk_client is None:
                self._sdk_client = genai.Client(api_key=get_gemini_api_key())
            return self._sdk_client

    @property
    def sdk_client(self) -> Any:
        return self._get_sdk_client()

    @property
    def rate_limiter(self) -> ModelRateLimiter:
        return self._limiter

    @property
    def usage_tracker(self) -> UsageTracker:
        return self._tracker

    def _select_candidate_models(
        self, models: Sequence[str], estimated_tokens: int
    ) -> list[str]:
        available = [m for m in models if self._limiter.is_model_available(m)]
        fitting = [
            m for m in available if self._limiter.fits_single_call_tpm(m, estimated_tokens)
        ]
        pool = fitting if fitting else available

        # Preserve family-tier priority (e.g., Flash-Lite before Gemma 4 in AGENT_MODELS),
        # rotating with 0s-wait within the active family tier before sleeping or spilling.
        family_order: dict[str, int] = {}
        for m in pool:
            fam = self._registry[m].family
            if fam not in family_order:
                family_order[fam] = len(family_order)

        indexed = list(enumerate(pool))
        indexed.sort(
            key=lambda item: (
                family_order[self._registry[item[1]].family],
                0 if self._limiter.peek_wait_seconds(item[1], estimated_tokens) <= 0.0 else 1,
                self._limiter.peek_wait_seconds(item[1], estimated_tokens),
                item[0],
            )
        )
        return [m for _, m in indexed]

    def set_run_phase(self, run_phase: str) -> None:
        """Set the usage tracker run_phase tag for subsequent API calls."""
        self._tracker.set_run_phase(run_phase)

    def generate_content(
        self,
        *,
        models: Sequence[str],
        contents: Any,
        purpose: str,
        run_phase: str | None = None,
        case_id: str | None = None,
        system_instruction: str | None = None,
        tools: Sequence[Any] | None = None,
        disable_afc: bool = False,
        thinking_level: str | None = None,
        media_resolution: types.MediaResolution | str | None = None,
        response_mime_type: str | None = None,
        response_schema: Any = None,
        max_output_tokens: int | None = None,
    ) -> GeminiCallResult:
        """Call generate_content with rate limiting, model rotation, and error handling."""
        est_tokens = estimate_request_tokens(contents, system_instruction)
        candidates = self._select_candidate_models(models, est_tokens)
        if not candidates:
            raise RuntimeError(
                f"No available models remaining in chain: {list(models)}"
            )

        client = self._get_sdk_client()
        last_error: Exception | None = None

        for model_name in candidates:
            if not self._limiter.is_model_available(model_name):
                continue
            spec = self._registry[model_name]
            config = build_generate_config(
                spec,
                system_instruction=system_instruction,
                tools=tools,
                disable_afc=disable_afc,
                thinking_level=thinking_level,
                media_resolution=media_resolution,
                response_mime_type=response_mime_type,
                response_schema=response_schema,
                max_output_tokens=max_output_tokens,
            )

            for attempt in range(self._max_retries + 1):
                if not self._limiter.is_model_available(model_name):
                    break
                self._limiter.reserve(model_name, est_tokens)
                start_mono = time.monotonic()
                try:
                    response = client.models.generate_content(
                        model=model_name,
                        contents=contents,
                        config=config,
                    )
                    latency_ms = (time.monotonic() - start_mono) * 1000.0
                    in_tok, out_tok, think_tok, cached_tok, total_tok = _extract_usage(
                        response
                    )
                    self._limiter.reconcile_tokens(model_name, est_tokens, total_tok)
                    self._tracker.record_call(
                        purpose=purpose,
                        model=model_name,
                        status="ok",
                        run_phase=run_phase,
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        thinking_tokens=think_tok,
                        cached_tokens=cached_tok,
                        total_tokens=total_tok,
                        latency_ms=latency_ms,
                        case_id=case_id,
                    )
                    return GeminiCallResult(
                        model=model_name,
                        response=response,
                        text=_safe_response_text(response),
                        input_tokens=in_tok,
                        output_tokens=out_tok,
                        thinking_tokens=think_tok,
                        cached_tokens=cached_tok,
                        total_tokens=total_tok,
                        latency_ms=latency_ms,
                    )
                except Exception as exc:
                    latency_ms = (time.monotonic() - start_mono) * 1000.0
                    last_error = exc
                    kind, err_code, err_msg = classify_api_error(exc)
                    self._tracker.record_call(
                        purpose=purpose,
                        model=model_name,
                        status="error",
                        run_phase=run_phase,
                        latency_ms=latency_ms,
                        case_id=case_id,
                        error_code=err_code,
                        error_message=err_msg,
                    )
                    if kind == "not_found":
                        self._limiter.disable_model(model_name, err_msg)
                        break
                    if kind == "daily_quota":
                        self._limiter.mark_daily_exhausted(model_name)
                        break
                    if kind == "transient" and attempt < self._max_retries:
                        jitter = random.uniform(0.0, 0.4)
                        self._sleep(self._base_backoff * (2**attempt) + jitter)
                        continue
                    if kind == "transient":
                        self._limiter.set_temporary_cooldown(model_name, 60.0)
                        break
                    raise

        raise RuntimeError(
            f"All models failed for {list(models)}; last error: {last_error}"
        ) from last_error

    def run_tool_loop(
        self,
        *,
        models: Sequence[str],
        initial_prompt: str,
        tool_declarations: Sequence[types.Tool | Callable[..., Any]],
        tool_handlers: dict[str, Callable[..., Any]],
        purpose: str,
        run_phase: str | None = None,
        case_id: str | None = None,
        system_instruction: str | None = None,
        thinking_level: str | None = None,
        max_iterations: int = 8,
        stop_when_tool_returns: Callable[[str, dict[str, Any], dict[str, Any]], dict[str, Any] | None] | None = None,
        trace_sink: dict[str, Any] | None = None,
    ) -> ToolLoopResult:
        """Run a bounded multi-turn tool loop preserving raw candidate Content objects."""
        contents: list[Any] = [
            types.Content(
                role="user",
                parts=[types.Part.from_text(text=initial_prompt)],
            )
        ]
        models_used: list[str] = []
        tool_events: list[dict[str, Any]] = []
        total_tokens = 0
        if trace_sink is not None:
            trace_sink.setdefault("models_used", [])
            trace_sink.setdefault("tool_calls", [])
            trace_sink.setdefault("iterations", 0)
            trace_sink.setdefault("total_tokens", 0)

        for iteration in range(1, max_iterations + 1):
            call_res = self.generate_content(
                models=models,
                contents=contents,
                purpose=purpose,
                run_phase=run_phase,
                case_id=case_id,
                system_instruction=system_instruction,
                tools=tool_declarations,
                disable_afc=True,
                thinking_level=thinking_level,
            )
            models_used.append(call_res.model)
            total_tokens += call_res.total_tokens
            if trace_sink is not None:
                trace_sink["models_used"].append(call_res.model)
                trace_sink["total_tokens"] += call_res.total_tokens
                trace_sink["iterations"] = iteration

            response = call_res.response
            function_calls = list(getattr(response, "function_calls", None) or [])
            if not function_calls:
                return ToolLoopResult(
                    final_text=call_res.text,
                    models_used=tuple(models_used),
                    iterations=iteration,
                    tool_events=tuple(tool_events),
                    total_tokens=total_tokens,
                )

            candidates = list(getattr(response, "candidates", None) or [])
            if not candidates or getattr(candidates[0], "content", None) is None:
                raise RuntimeError(
                    "Model returned function_calls without candidates[0].content"
                )
            # Preserve raw Content object intact so thought signatures are retained.
            contents.append(candidates[0].content)

            response_parts: list[types.Part] = []
            for fc in function_calls:
                fn_name = str(fc.name)
                fn_args = dict(getattr(fc, "args", None) or {})
                handler = tool_handlers.get(fn_name)
                if handler is None:
                    payload: dict[str, Any] = {
                        "error": f"Unknown tool: {fn_name}"
                    }
                else:
                    try:
                        raw_out = handler(**fn_args)
                        payload = (
                            raw_out
                            if isinstance(raw_out, dict)
                            else {"result": raw_out}
                        )
                    except Exception as tool_exc:
                        payload = {"error": str(tool_exc)}

                event = {
                    "iteration": iteration,
                    "tool": fn_name,
                    "args": _compact_trace_args(fn_name, fn_args),
                    "result_preview": json.dumps(payload, default=str)[:300],
                }
                tool_events.append(event)
                if trace_sink is not None:
                    trace_sink["tool_calls"].append(event)
                if stop_when_tool_returns is not None:
                    accepted = stop_when_tool_returns(fn_name, fn_args, payload)
                    if accepted is not None:
                        return ToolLoopResult(
                            final_text=json.dumps(accepted, ensure_ascii=False),
                            models_used=tuple(models_used),
                            iterations=iteration,
                            tool_events=tuple(tool_events),
                            total_tokens=total_tokens,
                            short_circuited_plan=accepted,
                        )
                part_kwargs: dict[str, Any] = {
                    "name": fn_name,
                    "response": payload,
                }
                fc_id = getattr(fc, "id", None)
                if fc_id is not None:
                    part_kwargs["id"] = fc_id
                response_parts.append(types.Part.from_function_response(**part_kwargs))

            contents.append(types.Content(role="user", parts=response_parts))

        raise RuntimeError(
            f"Tool loop reached max_iterations={max_iterations} without final answer"
        )
