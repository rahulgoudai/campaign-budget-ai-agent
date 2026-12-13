"""Offline unit tests for Step 6 phase usage, 0s-wait routing, two-layer evaluator, and sample scorer."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

import config  # noqa: E402
from csv_writer import write_output_csv  # noqa: E402
from dataset_paths import get_dataset_paths, read_csv_rows  # noqa: E402
from evaluation.evaluator import (  # noqa: E402
    MAX_JUDGE_PROMPT_CHARS,
    build_judge_prompt,
    evaluate_case_layer1,
    evaluate_dataset,
)
from evidence_tools import build_case_evidence  # noqa: E402
from gemini_client import GeminiClient  # noqa: E402
from rate_limiter import ModelRateLimiter  # noqa: E402
from score_samples import score_samples  # noqa: E402
from tests.test_step3_tools import _create_synthetic_dataset  # noqa: E402
from tests.test_step5_agent import _valid_plan_for_901  # noqa: E402
from usage_tracker import UsageTracker, write_usage_report  # noqa: E402


class _FakeClock:
    def __init__(self, start: float = 1000.0) -> None:
        self.now = start
        self.sleeps: list[float] = []

    def monotonic(self) -> float:
        return self.now

    def sleep(self, sec: float) -> None:
        self.sleeps.append(sec)
        self.now += sec


class _MockModelsAPI:
    def __init__(self, responder: Any) -> None:
        self.calls: list[dict[str, Any]] = []
        self._responder = responder

    def generate_content(self, *, model: str, contents: Any, config: Any) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        return self._responder(model, contents, config, len(self.calls))


def test_run_phase_filtering_in_usage_report(tmp_path: Path) -> None:
    reg = config.load_model_registry("")
    log_path = tmp_path / "usage.jsonl"
    tracker = UsageTracker(log_path, reg, default_run_phase="samples")
    tracker.record_call(purpose="agent", model="gemini-3.5-flash-lite", status="ok", input_tokens=500, output_tokens=100)
    tracker.record_call(purpose="smoke", model="gemma-4-31b-it", status="ok", run_phase="smoke", input_tokens=100, output_tokens=20)
    tracker.record_call(purpose="creative_image", model="gemini-3.1-flash-lite", status="ok", run_phase="media_cache", input_tokens=800, output_tokens=150)
    tracker.set_run_phase("scored_agent")
    tracker.record_call(purpose="agent", model="gemini-3.5-flash-lite", status="ok", input_tokens=2000, output_tokens=300)
    tracker.record_call(purpose="eval_judge", model="gemma-4-31b-it", status="ok", run_phase="scored_eval", input_tokens=1500, output_tokens=100)

    out_md = tmp_path / "usage_report.md"
    write_usage_report(
        log_path,
        out_md,
        num_requests=1,
        run_phases={"scored_agent", "scored_eval", "media_cache"},
    )
    md = out_md.read_text(encoding="utf-8")
    assert "scored_agent" in md and "scored_eval" in md and "media_cache" in md
    assert "samples" not in md and "smoke" not in md
    # 950 + 2300 + 1600 = 4,850 tokens (samples=600 and smoke=120 excluded)
    assert "4,850" in md


def test_throughput_smart_zero_wait_model_selection(tmp_path: Path) -> None:
    reg = config.load_model_registry("")
    clock = _FakeClock()
    limiter = ModelRateLimiter(reg, tmp_path / "rpd.json", clock=clock.monotonic, sleeper=clock.sleep)

    def ok_resp(_model: str, _contents: Any, _cfg: Any, _n: int) -> Any:
        usage = SimpleNamespace(
            prompt_token_count=200,
            candidates_token_count=50,
            thoughts_token_count=0,
            cached_content_token_count=0,
            total_token_count=250,
        )
        return SimpleNamespace(text="ok", usage_metadata=usage)

    mock_api = _MockModelsAPI(ok_resp)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=mock_api),
        registry=reg,
        rate_limiter=limiter,
        usage_tracker=UsageTracker(tmp_path / "u.jsonl", reg),
        sleeper=clock.sleep,
    )

    # First 12 calls fit gemini-3.5-flash-lite safe RPM (floor(15*0.85)=12)
    for _ in range(12):
        res = client.generate_content(models=config.AGENT_MODELS, contents="hi", purpose="agent")
        assert res.model == "gemini-3.5-flash-lite"

    # Call 13 rotates immediately to gemini-3.1-flash-lite with ZERO sleep!
    res13 = client.generate_content(models=config.AGENT_MODELS, contents="hi", purpose="agent")
    assert res13.model == "gemini-3.1-flash-lite"
    assert clock.sleeps == []

    # Exhaust gemini-3.1-flash-lite safe RPM (12 calls) as well -> call 25 must SLEEP briefly
    # on Flash-Lite rather than spilling onto Gemma 4 while Flash-Lite still has daily RPD!
    for _ in range(11):
        res_fl = client.generate_content(models=config.AGENT_MODELS, contents="hi", purpose="agent")
        assert res_fl.model == "gemini-3.1-flash-lite"
    res25 = client.generate_content(models=config.AGENT_MODELS, contents="hi", purpose="agent")
    assert res25.model in ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite")
    assert len(clock.sleeps) == 1

    # Once BOTH Flash-Lite models exhaust daily RPD, AGENT_MODELS spills cleanly onto Gemma 4
    limiter.mark_daily_exhausted("gemini-3.5-flash-lite")
    limiter.mark_daily_exhausted("gemini-3.1-flash-lite")
    res_gemma = client.generate_content(models=config.AGENT_MODELS, contents="hi", purpose="agent")
    assert res_gemma.model == "gemma-4-31b-it"


def test_503_cooldown_fails_over_within_same_family(tmp_path: Path) -> None:
    from google.genai import errors

    reg = config.load_model_registry("")
    clock = _FakeClock()
    limiter = ModelRateLimiter(reg, tmp_path / "rpd503.json", clock=clock.monotonic, sleeper=clock.sleep)

    def resp(model: str, _contents: Any, _cfg: Any, _n: int) -> Any:
        if model == "gemma-4-31b-it":
            raise errors.APIError(
                503, {"error": {"code": 503, "message": "Service unavailable", "status": "UNAVAILABLE"}}
            )
        usage = SimpleNamespace(
            prompt_token_count=100, candidates_token_count=20, thoughts_token_count=0,
            cached_content_token_count=0, total_token_count=120,
        )
        return SimpleNamespace(text="ok from 26b", usage_metadata=usage)

    mock_api = _MockModelsAPI(resp)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=mock_api),
        registry=reg,
        rate_limiter=limiter,
        usage_tracker=UsageTracker(tmp_path / "u503.jsonl", reg),
        sleeper=clock.sleep,
        max_retries_per_model=1,
        base_backoff_sec=0.1,
    )
    res1 = client.generate_content(models=config.EVAL_MODELS, contents="hi", purpose="eval_judge")
    assert res1.model == "gemma-4-26b-a4b-it"
    # Second call skips cooling-down 31b immediately!
    calls_before = len(mock_api.calls)
    res2 = client.generate_content(models=config.EVAL_MODELS, contents="hi", purpose="eval_judge")
    assert res2.model == "gemma-4-26b-a4b-it"
    assert len(mock_api.calls) == calls_before + 1


def test_layer1_trace_checks_and_fallback_marked_fail(tmp_path: Path) -> None:
    _create_synthetic_dataset(tmp_path)
    paths = get_dataset_paths(tmp_path)
    bundle = build_case_evidence("case_901", paths=paths)
    plan = _valid_plan_for_901()

    # 1. Missing get_case_evidence in trace fails Layer 1
    bad_trace_no_ev = {"tool_calls": [{"iteration": 1, "tool": "validate_plan"}], "fallback_used": False}
    l1_no_ev = evaluate_case_layer1("case_901", plan, bad_trace_no_ev, bundle)
    assert l1_no_ev.passed is False
    assert l1_no_ev.evidence_verdict == "FAIL"

    # 2. Visual/timestamp creative claim without inspect_ad_creative or video_segment fails Layer 1
    plan_vis = dict(plan)
    plan_vis["creative_recommendations_json"] = [
        {
            "ad_variant_id": "ad_1",
            "element": "video opening",
            "proposed_change": "Cut straight to product.",
            "reference": "00:02–00:04",
        }
    ]
    trace_no_creative = {
        "tool_calls": [{"iteration": 1, "tool": "get_case_evidence"}, {"iteration": 2, "tool": "validate_plan"}],
        "fallback_used": False,
    }
    l1_vis = evaluate_case_layer1("case_901", plan_vis, trace_no_creative, bundle)
    assert l1_vis.passed is False
    assert l1_vis.evidence_verdict == "FAIL"

    # 3. fallback_used=True MUST mark verdict FAIL
    trace_fb = {
        "tool_calls": [{"iteration": 1, "tool": "get_case_evidence"}],
        "fallback_used": True,
    }
    l1_fb = evaluate_case_layer1("case_901", plan, trace_fb, bundle)
    assert l1_fb.passed is False
    assert l1_fb.reasoning_verdict == "FAIL"


def test_layer2_judge_prompt_checkpoint_resume_and_eval_md(tmp_path: Path) -> None:
    _create_synthetic_dataset(tmp_path)
    paths = get_dataset_paths(tmp_path)
    bundle = build_case_evidence("case_901", paths=paths)
    plan = _valid_plan_for_901()

    out_csv = tmp_path / "output.csv"
    write_output_csv({"case_901": plan}, ["case_901"], out_csv)

    trace_dir = tmp_path / "traces"
    trace_dir.mkdir()
    trace_obj = {
        "case_id": "case_901",
        "models_used": ["gemini-3.5-flash-lite"],
        "iterations": 2,
        "repair_attempts": 0,
        "escalated": False,
        "fallback_used": False,
        "tool_calls": [
            {"iteration": 1, "tool": "get_case_evidence"},
            {"iteration": 2, "tool": "validate_plan"},
        ],
    }
    (trace_dir / "case_901.json").write_text(json.dumps(trace_obj), encoding="utf-8")

    # Verify prompt compactness and <data> delimiters
    prompt_str = build_judge_prompt("case_901", plan, trace_obj, bundle)
    assert len(prompt_str) <= MAX_JUDGE_PROMPT_CHARS
    assert "<data" in prompt_str

    reg = config.load_model_registry("")

    def judge_resp(model: str, _contents: Any, cfg: Any, _n: int) -> Any:
        assert model == "gemma-4-31b-it"
        assert str(cfg.thinking_config.thinking_level).lower().endswith("minimal")
        usage = SimpleNamespace(
            prompt_token_count=900,
            candidates_token_count=60,
            thoughts_token_count=0,
            cached_content_token_count=0,
            total_token_count=960,
        )
        return SimpleNamespace(
            text=json.dumps(
                {
                    "evidence_verdict": "PASS",
                    "reasoning_verdict": "PASS",
                    "decision_verdict": "PASS",
                    "overall_verdict": "PASS",
                    "reason": "Evidence retrieved cleanly and pending return rate respected.",
                }
            ),
            usage_metadata=usage,
        )

    mock_api = _MockModelsAPI(judge_resp)
    client = GeminiClient(
        sdk_client=SimpleNamespace(models=mock_api),
        registry=reg,
        rate_limiter=ModelRateLimiter(reg, tmp_path / "eval_rpd.json"),
        usage_tracker=UsageTracker(tmp_path / "eval_usage.jsonl", reg),
    )

    eval_md = tmp_path / "evaluation.md"
    eval_cp = tmp_path / "eval_cp"
    results1, summary1 = evaluate_dataset(
        csv_path=out_csv,
        requests_csv=paths.marketing_requests_csv,
        trace_dir=trace_dir,
        output_md_path=eval_md,
        skip_judge=False,
        resume=True,
        client=client,
        paths=paths,
        eval_checkpoint_dir=eval_cp,
    )
    assert summary1 == {"total": 1, "pass": 1, "warn": 0, "fail": 0, "layer1_pass": 1, "fallback_cases": []}
    assert len(mock_api.calls) == 1
    assert "`case_901` | PASS" in eval_md.read_text(encoding="utf-8")

    # Second run with resume=True hits checkpoint with 0 new judge calls
    results2, _ = evaluate_dataset(
        csv_path=out_csv,
        requests_csv=paths.marketing_requests_csv,
        trace_dir=trace_dir,
        output_md_path=eval_md,
        skip_judge=False,
        resume=True,
        client=client,
        paths=paths,
        eval_checkpoint_dir=eval_cp,
    )
    assert len(results2) == 1
    assert len(mock_api.calls) == 1


def test_score_samples_self_check_and_perturbation_diff(tmp_path: Path) -> None:
    ds_paths = get_dataset_paths()
    self_card = score_samples(ds_paths.sample_output_csv, paths=ds_paths)
    assert self_card["layer1_valid"] == "37/37"
    assert self_card["budget_reconciled"] == "37/37"
    assert self_card["unallocated_exact_match"] == "37/37"
    assert self_card["alloc_usd_exact_match"] == "37/37"
    assert self_card["avg_alloc_pair_f1"] == 1.0
    assert self_card["decision_metrics_match"] == "270/270"
    assert self_card["comparisons_match"] == "37/37"
    assert self_card["creative_recs_match"] == "37/37"
    assert self_card["valid_citations"] == "37/37"
    assert self_card["top_diffs"] == []

    # Perturb case_01 and verify score_samples flags it in top_diffs
    hdr, rows = read_csv_rows(ds_paths.sample_output_csv)
    rows[0]["allocations_json"] = "[]"
    rows[0]["unallocated_budget_usd"] = "999"
    perturbed_csv = tmp_path / "perturbed.csv"
    with perturbed_csv.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=hdr, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)

    diff_card = score_samples(perturbed_csv, paths=ds_paths)
    assert diff_card["layer1_valid"] == "36/37"
    assert diff_card["top_diffs"][0]["case_id"] == rows[0]["case_id"]


def test_creative_text_or_limit_exemptions_and_judge_context() -> None:
    ds_paths = get_dataset_paths()
    bundle = build_case_evidence("case_162", paths=ds_paths)
    base_row = {
        "case_id": "case_162",
        "allocations_json": json.dumps([{"ad_variant_id": "ad_75", "scope": {"scope_id": "scope_1146"}, "allocation_usd": 155}]),
        "unallocated_budget_usd": "0",
        "decision_metrics_json": json.dumps(
            [
                {
                    "ad_variant_id": m["ad_variant_id"],
                    "scope": m["scope"],
                    "spend_usd": m["spend_usd"],
                    "qualifying_outcomes": m["qualifying_outcomes"],
                    "primary": m["primary"],
                    "secondary": m["secondary"],
                }
                for m in bundle.compact_payload["eligible_decision_metrics"]
            ]
        ),
        "creative_recommendations_json": json.dumps(
            [
                {"ad_variant_id": "ad_75", "element": "caption opening hook", "proposed_change": "Keep caption", "reference": "ad_75 copy"},
                {"ad_variant_id": "ad_75", "element": "image_crop", "proposed_change": "Follow ad-limit_686", "reference": "ad-limit_686"},
            ]
        ),
        "comparisons_json": "[]",
        "evidence_refs_json": json.dumps([{"source_id": "ad-limit_686", "detail": "Signed clearance"}]),
        "rationale": "Allocate $155 to ad_75 per ad-limit_686.",
    }
    trace = {"tool_calls": [{"iteration": 1, "tool": "get_case_evidence"}, {"iteration": 2, "tool": "validate_plan"}], "fallback_used": False}
    l1 = evaluate_case_layer1("case_162", base_row, trace, bundle)
    assert l1.passed is True, l1.errors

    prompt_str = build_judge_prompt("case_162", base_row, trace, bundle)
    assert len(prompt_str) <= MAX_JUDGE_PROMPT_CHARS
    assert "ad-limit_686" in prompt_str
    assert "scope_1146" in prompt_str
    assert "scope_caps" in prompt_str
    assert "active_ad_limits" in prompt_str
    assert "never add historical" in prompt_str

    # Verify "opening caption line" copy recommendation does not trigger visual check
    copy_row = dict(base_row)
    copy_row["creative_recommendations_json"] = json.dumps(
        [{"ad_variant_id": "ad_75", "element": "opening caption line", "proposed_change": "Keep text.", "reference": "ab-test_1"}]
    )
    l1_copy = evaluate_case_layer1("case_162", copy_row, trace, bundle)
    assert l1_copy.passed is True, l1_copy.errors


def test_thread_safe_rate_limiter_usage_and_parallel_eval(tmp_path: Path) -> None:
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from dataclasses import replace

    reg = config.load_model_registry("")
    # Fire 10 parallel reservations across 4 threads and confirm RPD & JSONL integrity
    small_reg = dict(reg)
    small_reg["gemma-4-31b-it"] = replace(reg["gemma-4-31b-it"], rpd=20)
    limiter = ModelRateLimiter(small_reg, tmp_path / "rpd_mt.json", sleeper=lambda _s: None)
    tracker = UsageTracker(tmp_path / "usage_mt.jsonl", small_reg, default_run_phase="scored_eval")

    def worker(i: int) -> None:
        limiter.reserve("gemma-4-31b-it", 500)
        tracker.record_call(purpose="eval_judge", model="gemma-4-31b-it", status="ok", case_id=f"c_{i}", input_tokens=100, output_tokens=20)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(worker, range(10)))

    assert limiter.get_rpd_used("gemma-4-31b-it") == 10
    lines = (tmp_path / "usage_mt.jsonl").read_text(encoding="utf-8").splitlines()
    assert len(lines) == 10
    assert all(json.loads(line)["model"] == "gemma-4-31b-it" for line in lines)

    # Also test evaluate_dataset(..., max_workers=2)
    _create_synthetic_dataset(tmp_path)
    paths = get_dataset_paths(tmp_path)
    plan = _valid_plan_for_901()
    out_csv = tmp_path / "par_eval_out.csv"
    write_output_csv({"case_901": plan}, ["case_901"], out_csv)
    trace_dir = tmp_path / "par_traces"
    trace_dir.mkdir()
    (trace_dir / "case_901.json").write_text(
        json.dumps({"case_id": "case_901", "models_used": ["gemini-3.5-flash-lite"], "iterations": 2, "tool_calls": [{"iteration": 1, "tool": "get_case_evidence"}]}),
        encoding="utf-8",
    )
    lock = threading.Lock()
    def eval_resp(_m: str, _c: Any, _cfg: Any, _n: int) -> Any:
        with lock:
            usage = SimpleNamespace(prompt_token_count=400, candidates_token_count=40, thoughts_token_count=0, cached_content_token_count=0, total_token_count=440)
            return SimpleNamespace(text='{"evidence_verdict":"PASS","reasoning_verdict":"PASS","decision_verdict":"PASS","overall_verdict":"PASS","reason":"ok"}', usage_metadata=usage)

    client = GeminiClient(
        sdk_client=SimpleNamespace(models=_MockModelsAPI(eval_resp)),
        registry=reg,
        rate_limiter=ModelRateLimiter(reg, tmp_path / "ev_rpd.json"),
        usage_tracker=UsageTracker(tmp_path / "ev_u.jsonl", reg),
    )
    res_list, summary = evaluate_dataset(
        csv_path=out_csv,
        requests_csv=paths.marketing_requests_csv,
        trace_dir=trace_dir,
        output_md_path=tmp_path / "par_eval.md",
        max_workers=2,
        client=client,
        paths=paths,
        eval_checkpoint_dir=tmp_path / "par_eval_cp",
    )
    assert summary["pass"] == 1 and len(res_list) == 1
