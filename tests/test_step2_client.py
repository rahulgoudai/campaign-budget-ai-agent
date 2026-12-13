"""Offline unit tests for Step 2 config, rate limiter, usage tracker, and Gemini client."""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import errors, types

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
from gemini_client import GeminiClient, build_generate_config  # noqa: E402
from rate_limiter import ModelRateLimiter, current_pacific_date  # noqa: E402
from usage_tracker import UsageTracker, write_usage_report  # noqa: E402


class _FakeClock:
    def __init__(self, start_mono: float = 1000.0) -> None:
        self.now = start_mono
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _MockModelsAPI:
    def __init__(self, responder: Any) -> None:
        self._responder = responder
        self.calls: list[dict[str, Any]] = []

    def generate_content(
        self, *, model: str, contents: Any, config: Any
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responder(model, contents, config, len(self.calls))


def _make_fake_response(
    *,
    text: str = "ok",
    in_tok: int = 100,
    out_tok: int = 20,
    think_tok: int = 5,
    function_calls: list[Any] | None = None,
    candidate_content: Any = None,
) -> Any:
    usage = SimpleNamespace(
        prompt_token_count=in_tok,
        candidates_token_count=out_tok,
        thoughts_token_count=think_tok,
        cached_content_token_count=0,
        total_token_count=in_tok + out_tok + think_tok,
    )
    candidates = (
        [SimpleNamespace(content=candidate_content)]
        if candidate_content is not None
        else []
    )
    return SimpleNamespace(
        text=text,
        usage_metadata=usage,
        function_calls=function_calls or [],
        candidates=candidates,
    )


def test_registry_exact_quotas_and_runtime_paths() -> None:
    reg = config.load_model_registry("")
    assert set(reg) == {
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
        "gemma-4-26b-a4b-it",
        "gemini-4-hydrogen",
        "gemini-3.8-flash",
        "gemini-3.6-flash",
        "gemini-3-flash-preview",
        "gemini-2.5-flash-lite",
    }
    assert (reg["gemini-3.5-flash-lite"].rpm, reg["gemini-3.5-flash-lite"].tpm, reg["gemini-3.5-flash-lite"].rpd) == (15, 250_000, 500)
    assert (reg["gemma-4-31b-it"].rpm, reg["gemma-4-31b-it"].tpm, reg["gemma-4-31b-it"].rpd) == (30, 16_000, 14_400)
    assert (reg["gemini-4-hydrogen"].rpm, reg["gemini-4-hydrogen"].tpm, reg["gemini-4-hydrogen"].rpd) == (5, 250_000, 20)
    assert (reg["gemini-2.5-flash-lite"].rpm, reg["gemini-2.5-flash-lite"].tpm, reg["gemini-2.5-flash-lite"].rpd) == (10, 250_000, 20)

    assert config.VIDEO_MODELS == ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
    assert config.AGENT_MODELS == (
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite",
        "gemma-4-31b-it",
    )
    assert "gemini-4-hydrogen" in config.ESCALATION_MODELS
    assert config.EVAL_MODELS[0] == "gemma-4-31b-it"

    rt = config.get_runtime_paths()
    assert rt.runtime_dir.name == ".runtime"
    assert rt.rpd_state_file.parent == rt.runtime_dir
    assert rt.usage_log_file.parent == rt.runtime_dir


def test_build_config_omits_deprecated_sampling_and_respects_thinking_levels() -> None:
    reg = config.load_model_registry("")
    for spec in reg.values():
        cfg = build_generate_config(spec, thinking_level="minimal")
        assert cfg.temperature is None
        assert cfg.top_p is None
        assert cfg.top_k is None

    gemma_cfg = build_generate_config(reg["gemma-4-31b-it"], thinking_level="medium")
    assert gemma_cfg.thinking_config is not None
    assert str(gemma_cfg.thinking_config.thinking_level).lower().endswith("high")

    h2_cfg = build_generate_config(reg["gemini-4-hydrogen"], thinking_level="minimal")
    assert h2_cfg.thinking_config is not None
    assert str(h2_cfg.thinking_config.thinking_level).lower().endswith("low")

    lite25_cfg = build_generate_config(reg["gemini-2.5-flash-lite"], thinking_level="minimal")
    assert lite25_cfg.thinking_config is None


def test_pacific_midnight_rpd_reset_and_persistence(tmp_path: Path) -> None:
    # 2026-12-13 07:59:59 UTC == 2026-12-12 23:59:59 PST (1:29:59 PM IST)
    before_pt_midnight = datetime(2026, 12, 13, 7, 59, 59, tzinfo=timezone.utc)
    # 2026-12-13 08:00:00 UTC == 2026-12-13 00:00:00 PST (1:30:00 PM IST)
    at_pt_midnight = datetime(2026, 12, 13, 8, 0, 0, tzinfo=timezone.utc)
    assert current_pacific_date(before_pt_midnight) == "2026-12-12"
    assert current_pacific_date(at_pt_midnight) == "2026-12-13"

    current_utc = before_pt_midnight
    reg = config.load_model_registry("")
    state_file = tmp_path / "rpd_state.json"

    limiter1 = ModelRateLimiter(reg, state_file, utc_now=lambda: current_utc)
    limiter1.reserve("gemini-3.5-flash-lite", 500)
    limiter1.reserve("gemini-3.5-flash-lite", 500)
    assert limiter1.get_rpd_used("gemini-3.5-flash-lite") == 2

    # Reload from disk on same PT day
    limiter2 = ModelRateLimiter(reg, state_file, utc_now=lambda: current_utc)
    assert limiter2.get_rpd_used("gemini-3.5-flash-lite") == 2

    # Advance past midnight PT -> counter resets cleanly
    current_utc = at_pt_midnight
    assert limiter2.get_rpd_used("gemini-3.5-flash-lite") == 0


def test_rpm_and_tpm_throttling_with_fake_clock(tmp_path: Path) -> None:
    reg = config.load_model_registry("")
    clock = _FakeClock()
    limiter = ModelRateLimiter(
        reg,
        tmp_path / "rpd_state.json",
        rpm_safety_factor=0.85,
        tpm_safety_factor=0.85,
        clock=clock.monotonic,
        sleeper=clock.sleep,
    )

    # gemini-3.5-flash-lite: floor(15 * 0.85) = 12 RPM
    for _ in range(12):
        waited = limiter.reserve("gemini-3.5-flash-lite", 1_000)
        assert waited == 0.0
    waited_13th = limiter.reserve("gemini-3.5-flash-lite", 1_000)
    assert waited_13th > 59.0

    # gemma-4-31b-it: floor(16000 * 0.85) = 13600 TPM
    clock2 = _FakeClock()
    limiter2 = ModelRateLimiter(
        reg,
        tmp_path / "rpd_state_tpm.json",
        rpm_safety_factor=0.85,
        tpm_safety_factor=0.85,
        clock=clock2.monotonic,
        sleeper=clock2.sleep,
    )
    assert limiter2.reserve("gemma-4-31b-it", 5_000) == 0.0
    assert limiter2.reserve("gemma-4-31b-it", 5_000) == 0.0
    # Next 5,000 would exceed 13,600 safe TPM -> waits ~60s
    assert limiter2.reserve("gemma-4-31b-it", 5_000) > 59.0


def test_rotation_on_404_daily_quota_and_transient_retry(tmp_path: Path) -> None:
    reg = config.load_model_registry("")
    clock = _FakeClock()
    limiter = ModelRateLimiter(
        reg, tmp_path / "rpd.json", clock=clock.monotonic, sleeper=clock.sleep
    )
    tracker = UsageTracker(tmp_path / "usage.jsonl", reg)

    def responder(model: str, _contents: Any, _cfg: Any, call_num: int) -> Any:
        if model == "gemini-3.5-flash-lite":
            raise errors.APIError(
                404,
                {"error": {"code": 404, "message": "Model not found", "status": "NOT_FOUND"}},
            )
        if model == "gemini-3.1-flash-lite":
            raise errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Quota exceeded for RequestsPerDay",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        if model == "gemma-4-31b-it" and call_num == 3:
            raise errors.APIError(
                429,
                {
                    "error": {
                        "code": 429,
                        "message": "Per minute token rate limit",
                        "status": "RESOURCE_EXHAUSTED",
                    }
                },
            )
        return _make_fake_response(text="recovered on gemma", in_tok=300, out_tok=40, think_tok=0)

    mock_api = _MockModelsAPI(responder)
    sdk_client = SimpleNamespace(models=mock_api)
    client = GeminiClient(
        sdk_client=sdk_client,
        registry=reg,
        rate_limiter=limiter,
        usage_tracker=tracker,
        sleeper=clock.sleep,
        max_retries_per_model=2,
        base_backoff_sec=0.5,
    )

    res = client.generate_content(
        models=config.AGENT_MODELS,
        contents="hello",
        purpose="agent",
        case_id="case_test",
    )
    assert res.model == "gemma-4-31b-it"
    assert res.text == "recovered on gemma"
    assert limiter.disabled_reason("gemini-3.5-flash-lite") is not None
    assert not limiter.is_model_available("gemini-3.1-flash-lite")

    # Next call skips both disabled and daily-exhausted models immediately
    res2 = client.generate_content(
        models=config.AGENT_MODELS,
        contents="hello again",
        purpose="agent",
    )
    assert res2.model == "gemma-4-31b-it"
    assert [c["model"] for c in mock_api.calls][-1] == "gemma-4-31b-it"


def test_tool_loop_preserves_raw_candidate_content_and_thought_signature(tmp_path: Path) -> None:
    reg = config.load_model_registry("")
    clock = _FakeClock()
    limiter = ModelRateLimiter(
        reg, tmp_path / "rpd.json", clock=clock.monotonic, sleeper=clock.sleep
    )
    tracker = UsageTracker(tmp_path / "usage.jsonl", reg)

    fc = types.FunctionCall(name="add_numbers", args={"a": 2, "b": 3}, id="call_1")
    raw_model_content = types.Content(
        role="model",
        parts=[
            types.Part(function_call=fc, thought_signature=b"sig_xyz_123")
        ],
    )

    def responder(_model: str, contents: Any, _cfg: Any, call_num: int) -> Any:
        if call_num == 1:
            return _make_fake_response(
                text="",
                function_calls=[fc],
                candidate_content=raw_model_content,
            )
        assert len(contents) == 3
        assert contents[1] is raw_model_content
        assert contents[1].parts[0].thought_signature == b"sig_xyz_123"
        assert contents[2].role == "user"
        assert contents[2].parts[0].function_response.response == {"sum": 5}
        return _make_fake_response(text='{"answer": 5}')

    mock_api = _MockModelsAPI(responder)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=mock_api),
        registry=reg,
        rate_limiter=limiter,
        usage_tracker=tracker,
        sleeper=clock.sleep,
    )

    tool_decl = types.Tool(
        function_declarations=[
            types.FunctionDeclaration(
                name="add_numbers",
                description="Add two integers.",
                parameters_json_schema={
                    "type": "object",
                    "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}},
                    "required": ["a", "b"],
                },
            )
        ]
    )
    result = client.run_tool_loop(
        models=("gemini-3.5-flash-lite",),
        initial_prompt="Compute 2 + 3 using the tool.",
        tool_declarations=[tool_decl],
        tool_handlers={"add_numbers": lambda a, b: {"sum": a + b}},
        purpose="agent",
        case_id="case_loop",
    )
    assert result.final_text == '{"answer": 5}'
    assert result.iterations == 2
    assert result.tool_events[0]["tool"] == "add_numbers"


def test_usage_tracker_and_report_markdown(tmp_path: Path) -> None:
    reg = config.load_model_registry("")
    log_path = tmp_path / "usage.jsonl"
    tracker = UsageTracker(log_path, reg)
    tracker.record_call(
        purpose="agent",
        model="gemini-3.5-flash-lite",
        status="ok",
        input_tokens=1_000,
        output_tokens=200,
        thinking_tokens=50,
        latency_ms=420.5,
        case_id="case_01",
    )
    tracker.record_call(
        purpose="eval",
        model="gemma-4-31b-it",
        status="ok",
        input_tokens=800,
        output_tokens=100,
        thinking_tokens=0,
        latency_ms=310.0,
        case_id="case_01",
    )
    lines = log_path.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[0])["actual_cost_usd"] == 0.0

    report_path = tmp_path / "usage_report.md"
    write_usage_report(log_path, report_path, num_requests=2)
    md = report_path.read_text(encoding="utf-8")
    assert "gemini-3.5-flash-lite" in md
    assert "gemma-4-31b-it" in md
    assert "2,150" in md
    assert "$0.0000" in md
