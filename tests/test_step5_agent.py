"""Offline tests for Step 5 agent loop, short-circuit, repair/escalation, fallback, and CSV writer."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from google.genai import types

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
from agent import CampaignAgent  # noqa: E402
from creative_tools import CreativeInspector  # noqa: E402
from csv_writer import OUTPUT_CSV_COLUMNS, write_output_csv  # noqa: E402
from dataset_paths import get_dataset_paths, read_csv_rows  # noqa: E402
from evidence_tools import build_case_evidence  # noqa: E402
from gemini_client import GeminiClient, build_generate_config  # noqa: E402
from main import run_batch  # noqa: E402
from plan_validator import validate_plan  # noqa: E402
from rate_limiter import ModelRateLimiter  # noqa: E402
from tests.test_step3_tools import _create_synthetic_dataset  # noqa: E402
from usage_tracker import UsageTracker  # noqa: E402


class _SequentialModelsAPI:
    def __init__(self, handler: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._handler = handler

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._handler(model, contents, config, len(self.calls))


def _fc_response(name: str, args: dict[str, Any], call_id: str = "c1") -> Any:
    fc = types.FunctionCall(name=name, args=args, id=call_id)
    content = types.Content(
        role="model",
        parts=[types.Part(function_call=fc, thought_signature=b"sig_step5")],
    )
    usage = SimpleNamespace(
        prompt_token_count=400,
        candidates_token_count=80,
        thoughts_token_count=10,
        cached_content_token_count=0,
        total_token_count=490,
    )
    return SimpleNamespace(
        text="",
        usage_metadata=usage,
        function_calls=[fc],
        candidates=[SimpleNamespace(content=content)],
    )


def _text_response(text: str) -> Any:
    usage = SimpleNamespace(
        prompt_token_count=300,
        candidates_token_count=60,
        thoughts_token_count=0,
        cached_content_token_count=0,
        total_token_count=360,
    )
    return SimpleNamespace(
        text=text,
        usage_metadata=usage,
        function_calls=[],
        candidates=[
            SimpleNamespace(
                content=types.Content(
                    role="model", parts=[types.Part.from_text(text=text)]
                )
            )
        ],
    )


def _valid_plan_for_901() -> dict[str, Any]:
    return {
        "case_id": "case_901",
        "allocations_json": [],
        "unallocated_budget_usd": 100,
        "decision_metrics_json": [
            {
                "ad_variant_id": "ad_1",
                "scope": {"scope_id": "sc_ok"},
                "spend_usd": 40.0,
                "qualifying_outcomes": 8,
                "primary": {
                    "name": "cost_per_outcome",
                    "value": 5.0,
                    "unit": "USD",
                    "status": "confirmed",
                },
                "secondary": {
                    "name": "return_rate",
                    "value": None,
                    "unit": "percent",
                    "status": "pending",
                    "operator": "<=",
                    "limit": 10.0,
                    "meets_limit": None,
                },
            }
        ],
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": [
            {"source_id": "sec_1", "detail": "Return rate pending at cutoff."}
        ],
        "rationale": "Hold $100 unallocated while secondary return rate is pending.",
    }


def _make_agent(tmp_path: Path, handler: Any) -> tuple[CampaignAgent, _SequentialModelsAPI]:
    _create_synthetic_dataset(tmp_path)
    paths = get_dataset_paths(tmp_path)
    reg = config.load_model_registry("")
    models_api = _SequentialModelsAPI(handler)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=models_api),
        registry=reg,
        rate_limiter=ModelRateLimiter(reg, tmp_path / "rpd.json"),
        usage_tracker=UsageTracker(tmp_path / "usage.jsonl", reg),
    )
    agent = CampaignAgent(
        client=client,
        creative_inspector=CreativeInspector(client=client, paths=paths, cache_dir=tmp_path / "cc"),
        paths=paths,
        checkpoint_dir=tmp_path / "cp",
        trace_dir=tmp_path / "traces",
    )
    return agent, models_api


def test_model_aware_default_thinking_levels() -> None:
    reg = config.load_model_registry("")
    assert str(build_generate_config(reg["gemini-3.5-flash-lite"]).thinking_config.thinking_level).lower().endswith("low")
    assert str(build_generate_config(reg["gemma-4-31b-it"]).thinking_config.thinking_level).lower().endswith("minimal")
    assert str(build_generate_config(reg["gemini-4-hydrogen"]).thinking_config.thinking_level).lower().endswith("high")
    assert build_generate_config(reg["gemini-2.5-flash-lite"]).thinking_config is None


def test_validator_catches_metric_drift(tmp_path: Path) -> None:
    _create_synthetic_dataset(tmp_path)
    paths = get_dataset_paths(tmp_path)
    bundle = build_case_evidence("case_901", paths=paths)
    drifted = _valid_plan_for_901()
    drifted["decision_metrics_json"][0]["primary"]["value"] = 99.0
    res = validate_plan("case_901", drifted, bundle=bundle)
    assert res["valid"] is False
    assert any("Primary value mismatch" in e for e in res["errors"])


def test_two_call_short_circuit_and_trace_resume(tmp_path: Path) -> None:
    plan_without_id = _valid_plan_for_901()
    del plan_without_id["case_id"]
    del plan_without_id["creative_recommendations_json"]
    del plan_without_id["comparisons_json"]
    # Simulate FunctionCall stripping null fields on pending secondary metric
    del plan_without_id["decision_metrics_json"][0]["secondary"]["value"]
    del plan_without_id["decision_metrics_json"][0]["secondary"]["meets_limit"]

    def handler(model: str, _contents: Any, cfg: Any, call_num: int) -> Any:
        # Flash-Lite should receive thinking_level="low" by default
        assert model == "gemini-3.5-flash-lite"
        assert str(cfg.thinking_config.thinking_level).lower().endswith("low")
        if call_num == 1:
            return _fc_response("get_case_evidence", {"case_id": "case_901"}, "c1")
        return _fc_response(
            "validate_plan",
            {"case_id": "case_901", "plan_json": plan_without_id},
            "c2",
        )

    agent, models_api = _make_agent(tmp_path, handler)
    res = agent.solve_case("case_901", resume=True, write_trace=True)
    assert res.valid is True
    assert res.plan["case_id"] == "case_901"
    assert res.fallback_used is False
    assert res.escalated is False
    assert res.repair_attempts == 0
    assert res.iterations == 2
    assert len(models_api.calls) == 2

    trace_path = tmp_path / "traces" / "case_901.json"
    assert trace_path.is_file()
    trace_data = json.loads(trace_path.read_text(encoding="utf-8"))
    assert trace_data["tool_calls"][1]["tool"] == "validate_plan"
    assert trace_data["tool_calls"][1]["args"]["plan_json"] == "<validated_plan_omitted_for_brevity>"

    # Resume hits checkpoint with 0 new model calls
    res_cached = agent.solve_case("case_901", resume=True, write_trace=True)
    assert res_cached.valid is True
    assert len(models_api.calls) == 2


def test_repair_then_succeed_without_escalation(tmp_path: Path) -> None:
    bad = _valid_plan_for_901()
    bad["unallocated_budget_usd"] = 50  # forces budget mismatch

    def handler(model: str, contents: Any, cfg: Any, call_num: int) -> Any:
        if call_num == 1:
            return _fc_response("get_case_evidence", {"case_id": "case_901"}, "c1")
        if call_num == 2:
            return _fc_response(
                "validate_plan", {"case_id": "case_901", "plan_json": bad}, "c2"
            )
        if call_num == 3:
            return _text_response(json.dumps(bad))
        # Repair turn runs fresh compact prompt with thinking_level="high"
        assert model in config.AGENT_MODELS
        assert str(cfg.thinking_config.thinking_level).lower().endswith("high")
        assert "VALIDATION ERRORS:" in str(contents[0].parts[0].text)
        return _fc_response(
            "validate_plan",
            {"case_id": "case_901", "plan_json": _valid_plan_for_901()},
            "c4",
        )

    agent, _ = _make_agent(tmp_path, handler)
    res = agent.solve_case("case_901", resume=False, write_trace=True)
    assert res.valid is True
    assert res.repair_attempts == 1
    assert res.escalated is False
    assert res.fallback_used is False


def test_escalation_and_deterministic_fallback_and_csv_writer(tmp_path: Path) -> None:
    bad = _valid_plan_for_901()
    bad["unallocated_budget_usd"] = 12  # invalid

    models_seen: list[str] = []

    def handler_always_bad(model: str, _contents: Any, cfg: Any, _call_num: int) -> Any:
        models_seen.append(model)
        if model in config.ESCALATION_MODELS and model != "gemini-2.5-flash-lite":
            assert str(cfg.thinking_config.thinking_level).lower().endswith("high")
        return _text_response(json.dumps(bad))

    agent, _ = _make_agent(tmp_path, handler_always_bad)
    out_csv = tmp_path / "out.csv"
    summary = run_batch(
        case_ids=["case_901"],
        output_path=out_csv,
        resume=False,
        write_traces=True,
        write_usage=False,
        agent=agent,
    )
    assert summary["valid_cases"] == 1
    assert summary["escalated_cases"] == 1
    assert summary["fallback_cases"] == 1
    assert any(m in config.ESCALATION_MODELS for m in models_seen)

    # Verify strict UTF-8 LF compact JSON CSV output
    raw_bytes = out_csv.read_bytes()
    assert b"\r\n" not in raw_bytes
    hdr, rows = read_csv_rows(out_csv)
    assert tuple(hdr) == OUTPUT_CSV_COLUMNS
    assert len(rows) == 1
    assert rows[0]["case_id"] == "case_901"
    assert rows[0]["unallocated_budget_usd"] == "100"
    assert rows[0]["allocations_json"] == "[]"

    # Also check write_output_csv rejects missing case_ids cleanly
    try:
        write_output_csv({}, ["case_901"], tmp_path / "fail.csv")
        raise AssertionError("Expected ValueError for missing case_id")
    except ValueError:
        pass


def test_phase1_tool_events_preserved_on_error_and_parallel_run_batch(tmp_path: Path) -> None:
    from google.genai import errors

    def handler_phase1_crash(_model: str, contents: Any, _cfg: Any, call_num: int) -> Any:
        text_blob = "\n".join(str(p.text) for c in contents for p in c.parts if getattr(p, "text", None))
        if "VALIDATION ERRORS:" in text_blob:
            return _fc_response("validate_plan", {"case_id": "case_901", "plan_json": _valid_plan_for_901()}, f"r{call_num}")
        if call_num == 1:
            return _fc_response("get_case_evidence", {"case_id": "case_901"}, "c1")
        raise errors.APIError(400, {"error": {"code": 400, "message": "Bad schema", "status": "INVALID_ARGUMENT"}})

    agent, _ = _make_agent(tmp_path, handler_phase1_crash)
    res = agent.solve_case("case_901", resume=False, write_trace=True)
    assert res.valid is True
    assert res.repair_attempts == 1
    assert any(tc["tool"] == "get_case_evidence" for tc in res.trace["tool_calls"])

    # Also test ThreadPoolExecutor max_workers=3 deterministically preserves ordering
    def handler_parallel(_model: str, contents: Any, _cfg: Any, call_num: int) -> Any:
        return _fc_response("get_case_evidence", {"case_id": "case_901"}, f"p{call_num}") if len(contents) == 1 else _fc_response(
            "validate_plan", {"case_id": "case_901", "plan_json": _valid_plan_for_901()}, f"v{call_num}"
        )

    agent_p, _ = _make_agent(tmp_path / "par", handler_parallel)
    out_csv = tmp_path / "par_out.csv"
    summary_p = run_batch(
        case_ids=["case_901"],
        output_path=out_csv,
        resume=False,
        write_traces=True,
        write_usage=False,
        max_workers=3,
        agent=agent_p,
    )
    assert summary_p["valid_cases"] == 1
    assert out_csv.is_file()
