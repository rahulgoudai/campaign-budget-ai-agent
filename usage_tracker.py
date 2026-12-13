"""Per-call LLM usage logging and Markdown report generation."""

from __future__ import annotations

import json
import threading
from collections import defaultdict
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from config import ModelSpec


@dataclass(frozen=True)
class UsageRecord:
    """Single API call telemetry record written to usage.jsonl."""

    timestamp_utc: str
    purpose: str
    run_phase: str
    case_id: str | None
    provider: str
    model: str
    status: str
    input_tokens: int
    output_tokens: int
    thinking_tokens: int
    cached_tokens: int
    total_tokens: int
    latency_ms: float
    actual_cost_usd: float
    ref_paid_cost_usd: float
    error_code: int | None = None
    error_message: str | None = None


def estimate_ref_paid_cost(
    spec: ModelSpec, input_tokens: int, output_tokens: int, thinking_tokens: int
) -> float:
    """Compute reference paid-tier USD equivalent (actual free-tier spend is $0)."""
    billable_out = output_tokens + thinking_tokens
    in_cost = (input_tokens / 1_000_000.0) * spec.ref_input_per_1m_usd
    out_cost = (billable_out / 1_000_000.0) * spec.ref_output_per_1m_usd
    return round(in_cost + out_cost, 8)


class UsageTracker:
    """Thread-safe JSONL usage logger and usage report builder."""

    def __init__(
        self,
        log_path: Path,
        registry: dict[str, ModelSpec],
        default_run_phase: str = "default",
    ) -> None:
        self._log_path = log_path
        self._registry = registry
        self._default_run_phase = default_run_phase
        self._lock = threading.Lock()

    def set_run_phase(self, run_phase: str) -> None:
        """Update the default run_phase tag applied to subsequent records."""
        with self._lock:
            self._default_run_phase = run_phase

    @property
    def run_phase(self) -> str:
        with self._lock:
            return self._default_run_phase

    def record_call(
        self,
        *,
        purpose: str,
        model: str,
        status: str,
        run_phase: str | None = None,
        input_tokens: int = 0,
        output_tokens: int = 0,
        thinking_tokens: int = 0,
        cached_tokens: int = 0,
        total_tokens: int | None = None,
        latency_ms: float = 0.0,
        case_id: str | None = None,
        error_code: int | None = None,
        error_message: str | None = None,
    ) -> UsageRecord:
        """Append one API call record to usage.jsonl and return it."""
        spec = self._registry.get(model)
        ref_cost = (
            estimate_ref_paid_cost(spec, input_tokens, output_tokens, thinking_tokens)
            if spec is not None
            else 0.0
        )
        computed_total = (
            total_tokens
            if total_tokens is not None
            else input_tokens + output_tokens + thinking_tokens
        )
        phase = run_phase if run_phase is not None else self.run_phase
        rec = UsageRecord(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            purpose=purpose,
            run_phase=phase,
            case_id=case_id,
            provider="google-gemini-developer",
            model=model,
            status=status,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            thinking_tokens=thinking_tokens,
            cached_tokens=cached_tokens,
            total_tokens=computed_total,
            latency_ms=round(latency_ms, 2),
            actual_cost_usd=0.0,
            ref_paid_cost_usd=ref_cost,
            error_code=error_code,
            error_message=error_message,
        )
        line = json.dumps(asdict(rec), ensure_ascii=False)
        with self._lock:
            self._log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._log_path.open("a", encoding="utf-8", newline="\n") as handle:
                handle.write(line + "\n")
        return rec


def summarize_usage(
    log_path: Path,
    num_requests: int,
    purposes: set[str] | None = None,
    run_phases: set[str] | None = None,
) -> dict[str, Any]:
    """Aggregate token counts, call counts, and costs across usage.jsonl."""
    records: list[dict[str, Any]] = []
    if log_path.is_file():
        with log_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                stripped = line.strip()
                if not stripped:
                    continue
                row = json.loads(stripped)
                if purposes is not None and row.get("purpose") not in purposes:
                    continue
                if run_phases is not None and row.get("run_phase") not in run_phases:
                    continue
                records.append(row)

    by_model: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "provider": "google-gemini-developer",
            "model": "",
            "calls": 0,
            "ok_calls": 0,
            "error_calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "thinking_tokens": 0,
            "cached_tokens": 0,
            "total_tokens": 0,
            "actual_cost_usd": 0.0,
            "ref_paid_cost_usd": 0.0,
        }
    )

    totals = {
        "calls": 0,
        "ok_calls": 0,
        "error_calls": 0,
        "input_tokens": 0,
        "output_tokens": 0,
        "thinking_tokens": 0,
        "cached_tokens": 0,
        "total_tokens": 0,
        "actual_cost_usd": 0.0,
        "ref_paid_cost_usd": 0.0,
    }

    for rec in records:
        model = str(rec["model"])
        bucket = by_model[model]
        bucket["model"] = model
        bucket["provider"] = str(rec.get("provider", "google-gemini-developer"))
        bucket["calls"] += 1
        totals["calls"] += 1
        if rec.get("status") == "ok":
            bucket["ok_calls"] += 1
            totals["ok_calls"] += 1
        else:
            bucket["error_calls"] += 1
            totals["error_calls"] += 1

        for key in (
            "input_tokens",
            "output_tokens",
            "thinking_tokens",
            "cached_tokens",
            "total_tokens",
        ):
            val = int(rec.get(key) or 0)
            bucket[key] += val
            totals[key] += val

        for cost_key in ("actual_cost_usd", "ref_paid_cost_usd"):
            cval = float(rec.get(cost_key) or 0.0)
            bucket[cost_key] += cval
            totals[cost_key] += cval

    phases_seen = sorted({str(r.get("run_phase", "default")) for r in records})
    denom = max(1, num_requests)
    return {
        "num_requests": num_requests,
        "run_phases": phases_seen,
        "avg_tokens_per_request": round(totals["total_tokens"] / denom, 2),
        "avg_actual_cost_per_request_usd": round(totals["actual_cost_usd"] / denom, 6),
        "avg_ref_paid_cost_per_request_usd": round(
            totals["ref_paid_cost_usd"] / denom, 6
        ),
        "totals": totals,
        "models": [by_model[m] for m in sorted(by_model)],
    }


def render_usage_report_markdown(summary: dict[str, Any]) -> str:
    """Render evaluation/usage_report.md from an aggregated usage summary."""
    t = summary["totals"]
    phases = ", ".join(summary.get("run_phases") or []) or "none"
    lines = [
        "# Token Usage and Cost Analysis",
        "",
        f"- **Run phases included:** {phases}",
        f"- **Requests in run:** {summary['num_requests']}",
        f"- **Total model calls:** {t['calls']} (succeeded: {t['ok_calls']}, errors: {t['error_calls']})",
        f"- **Total input tokens:** {t['input_tokens']:,}",
        f"- **Total output tokens:** {t['output_tokens']:,} (thinking tokens: {t['thinking_tokens']:,})",
        f"- **Total tokens:** {t['total_tokens']:,}",
        f"- **Average tokens per request:** {summary['avg_tokens_per_request']:,.2f}",
        f"- **Estimated total cost (Google AI Studio Free Tier):** ${t['actual_cost_usd']:.4f}",
        f"- **Estimated cost per request (Free Tier):** ${summary['avg_actual_cost_per_request_usd']:.6f}",
        f"- **Reference paid-tier equivalent (total / per request):** ${t['ref_paid_cost_usd']:.4f} / ${summary['avg_ref_paid_cost_per_request_usd']:.6f}",
        "",
        "## Per-Model Breakdown",
        "",
        "| Provider | Model | Calls | Input Tokens | Output Tokens | Thinking Tokens | Total Tokens | Free Tier Cost (USD) | Paid Ref Cost (USD) |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for m in summary["models"]:
        lines.append(
            f"| {m['provider']} | `{m['model']}` | {m['calls']} | "
            f"{m['input_tokens']:,} | {m['output_tokens']:,} | {m['thinking_tokens']:,} | "
            f"{m['total_tokens']:,} | ${m['actual_cost_usd']:.4f} | ${m['ref_paid_cost_usd']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_usage_report(
    log_path: Path,
    output_path: Path,
    num_requests: int,
    purposes: set[str] | None = None,
    run_phases: set[str] | None = None,
) -> Path:
    """Aggregate usage.jsonl and write Markdown to output_path."""
    summary = summarize_usage(
        log_path, num_requests=num_requests, purposes=purposes, run_phases=run_phases
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(render_usage_report_markdown(summary), encoding="utf-8")
    return output_path
