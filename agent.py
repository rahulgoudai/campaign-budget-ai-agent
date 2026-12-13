"""Bounded single-agent orchestrator with repair, escalation, and deterministic safety net."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from google.genai import types

from config import AGENT_MODELS, ESCALATION_MODELS, get_runtime_paths
from creative_tools import CreativeInspector, parse_json_object
from dataset_paths import DatasetPaths, get_dataset_paths
from evidence_tools import EvidenceBundle, build_case_evidence
from gemini_client import GeminiClient, ToolLoopResult
from math_tools import compute_budget_and_test_math, round_usd
from plan_validator import validate_plan
from prompts import (
    AGENT_SYSTEM_INSTRUCTION,
    build_initial_case_prompt,
    build_repair_prompt,
)


@dataclass(frozen=True)
class CaseSolveResult:
    """Solved plan, validation metadata, and auditable execution trace for one case."""

    case_id: str
    plan: dict[str, Any]
    valid: bool
    fallback_used: bool
    escalated: bool
    repair_attempts: int
    iterations: int
    models_used: tuple[str, ...]
    total_tokens: int
    trace: dict[str, Any]


def build_tool_declarations() -> list[types.Tool]:
    """Declare the 4 coarse-grained tools for Gemini / Gemma function calling."""
    decls = [
        types.FunctionDeclaration(
            name="get_case_evidence",
            description="Retrieve the client brief, request rules, strictly as_of-filtered scopes, limits, deliveries, outcomes, secondary metrics, A/B tests, video segments, and peer benchmarks for case_id.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string", "description": "Target case_id (e.g. case_36)."}
                },
                "required": ["case_id"],
            },
        ),
        types.FunctionDeclaration(
            name="inspect_ad_creative",
            description="Inspect ad copy, CTA, and cached visual/video details (including mm:ss video timeline and OCR text) for one or more ad_ids.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "ad_ids": {
                        "type": "array",
                        "items": {"type": "string"},
                        "description": "List of ad_id values to inspect.",
                    }
                },
                "required": ["ad_ids"],
            },
        ),
        types.FunctionDeclaration(
            name="compute_budget_and_test_math",
            description="Compute exact allocation totals, unallocated budget, net_value with explicit unit overrides, pooled A/B arm metrics, and proposed test cost/deadline feasibility.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "budget_usd": {"type": "number"},
                    "objective": {"type": "string"},
                    "allocations": {"type": "array", "items": {"type": "object"}},
                    "outcome_value_usd": {"type": "number"},
                    "incentive_cost_usd": {"type": "number"},
                    "arm_summaries": {"type": "array", "items": {"type": "object"}},
                    "secondary_metric": {"type": "string"},
                    "secondary_operator": {"type": "string"},
                    "secondary_limit_pct": {"type": "number"},
                    "proposed_test": {"type": "object"},
                },
                "required": ["budget_usd"],
            },
        ),
        types.FunctionDeclaration(
            name="validate_plan",
            description="Deterministically validate the complete candidate plan_json against schema, eligibility, spend/ad limits, budget reconciliation, cutoff rules, and citation IDs.",
            parameters_json_schema={
                "type": "object",
                "properties": {
                    "case_id": {"type": "string"},
                    "plan_json": {"type": "object"},
                },
                "required": ["case_id", "plan_json"],
            },
        ),
    ]
    return [types.Tool(function_declarations=decls)]


def build_deterministic_fallback_plan(bundle: EvidenceBundle) -> dict[str, Any]:
    """Build a conservative, guaranteed-valid plan if all model repair/escalation fails."""
    budget = round_usd(bundle.request["budget_usd"])
    metrics_rows: list[dict[str, Any]] = []
    evidence_refs: list[dict[str, str]] = [
        {
            "source_id": bundle.case_id,
            "detail": f"Request budget ${budget} with {bundle.request['objective']} objective and {bundle.request['secondary_metric']} {bundle.request['secondary_operator']} {bundle.request['secondary_limit_pct']}%.",
        }
    ]
    seen_refs: set[str] = {bundle.case_id}

    for (_, _), m in sorted(bundle.ad_scope_metrics.items()):
        metrics_rows.append(
            {
                "ad_variant_id": m["ad_variant_id"],
                "scope": {"scope_id": m["scope_id"]},
                "spend_usd": m["spend_usd"],
                "qualifying_outcomes": m["qualifying_outcomes"],
                "primary": m["primary"],
                "secondary": m["secondary"],
            }
        )
        for rid in m["outcome_report_ids"][:1] + m["secondary_report_ids"][:1]:
            if rid not in seen_refs:
                seen_refs.add(rid)
                evidence_refs.append(
                    {
                        "source_id": rid,
                        "detail": f"Observed report for {m['ad_variant_id']} in {m['scope_id']}.",
                    }
                )

    return {
        "case_id": bundle.case_id,
        "allocations_json": [],
        "unallocated_budget_usd": budget,
        "decision_metrics_json": metrics_rows,
        "creative_recommendations_json": [],
        "comparisons_json": [],
        "evidence_refs_json": evidence_refs,
        "rationale": (
            f"Conservative deterministic fallback for {bundle.case_id}: leaving ${budget} "
            "unallocated because automated model planning did not produce a validated allocation."
        ),
    }


_HELPER_METRIC_KEYS: frozenset[str] = frozenset(
    {
        "effective_new_spend_cap_usd",
        "fundable",
        "block_reason",
        "out_ids",
        "sec_ids",
        "signed_contribution_per_unit_usd",
        "net_contribution_per_unit_after_incentive_usd",
        "historical_contribution_total_usd",
        "historical_net_contribution_usd",
        "projected_whole_outcomes_for_eff_cap",
        "projected_net_value_for_eff_cap_usd",
        "net_value_per_dollar_spent",
    }
)


def _normalize_tool_plan(plan: dict[str, Any], bundle: EvidenceBundle) -> dict[str, Any]:
    """Restore keys stripped by FunctionCall serialization (missing [] or null on pending metrics)."""
    norm = dict(plan)
    norm.setdefault("case_id", bundle.case_id)
    for arr_key in (
        "allocations_json",
        "decision_metrics_json",
        "creative_recommendations_json",
        "comparisons_json",
        "evidence_refs_json",
    ):
        if arr_key not in norm or norm[arr_key] is None:
            norm[arr_key] = []

    raw_dm = norm.get("decision_metrics_json")
    if isinstance(raw_dm, list):
        fixed_dm: list[Any] = []
        for item in raw_dm:
            if not isinstance(item, dict):
                fixed_dm.append(item)
                continue
            item_copy = {k: v for k, v in item.items() if k not in _HELPER_METRIC_KEYS}
            pri = item_copy.get("primary")
            if isinstance(pri, dict):
                pri_c = dict(pri)
                if pri_c.get("status") in ("pending", "unavailable") and "value" not in pri_c:
                    pri_c["value"] = None
                item_copy["primary"] = pri_c
            sec = item_copy.get("secondary")
            if isinstance(sec, dict):
                sec_c = dict(sec)
                if sec_c.get("status") in ("pending", "unavailable"):
                    if "value" not in sec_c:
                        sec_c["value"] = None
                    if "meets_limit" not in sec_c:
                        sec_c["meets_limit"] = None
                if "operator" not in sec_c or sec_c.get("operator") in (None, "none"):
                    sec_c["operator"] = bundle.request["secondary_operator"]
                if "limit" not in sec_c:
                    sec_c["limit"] = bundle.request["secondary_limit_pct"]
                item_copy["secondary"] = sec_c
            fixed_dm.append(item_copy)
        norm["decision_metrics_json"] = fixed_dm
    return norm
def _try_parse_plan_text(raw_text: str) -> dict[str, Any] | None:
    if not raw_text or not raw_text.strip():
        return None
    try:
        return parse_json_object(raw_text)
    except ValueError:
        return None


class CampaignAgent:
    """Solves individual marketing requests using bounded tool calling, repair, and escalation."""

    def __init__(
        self,
        *,
        client: GeminiClient | None = None,
        creative_inspector: CreativeInspector | None = None,
        paths: DatasetPaths | None = None,
        checkpoint_dir: Path | None = None,
        trace_dir: Path | None = None,
        max_iterations: int = 8,
        max_repair_attempts: int = 2,
    ) -> None:
        self._paths = paths or get_dataset_paths()
        rt_paths = get_runtime_paths(self._paths.repo_root)
        self._client = client or GeminiClient()
        self._creative = creative_inspector or CreativeInspector(
            client=self._client, paths=self._paths
        )
        self._checkpoint_dir = checkpoint_dir or (rt_paths.checkpoints_dir / "cases")
        self._trace_dir = trace_dir or rt_paths.code_traces_dir
        self._max_iterations = max_iterations
        self._max_repairs = max_repair_attempts
        self._tools = build_tool_declarations()

    def _checkpoint_path(self, case_id: str) -> Path:
        return self._checkpoint_dir / f"{case_id}.json"

    def _trace_path(self, case_id: str) -> Path:
        return self._trace_dir / f"{case_id}.json"

    @staticmethod
    def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{threading.get_ident()}.tmp")
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        os.replace(tmp, path)

    def load_checkpoint(self, case_id: str) -> CaseSolveResult | None:
        """Load a previously validated checkpoint for case_id if present."""
        cp_path = self._checkpoint_path(case_id)
        if not cp_path.is_file():
            return None
        try:
            data = json.loads(cp_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return None
        if not data.get("valid") or not isinstance(data.get("plan"), dict):
            return None
        plan = dict(data["plan"])
        plan.setdefault("case_id", case_id)
        return CaseSolveResult(
            case_id=case_id,
            plan=plan,
            valid=bool(data["valid"]),
            fallback_used=bool(data.get("fallback_used", False)),
            escalated=bool(data.get("escalated", False)),
            repair_attempts=int(data.get("repair_attempts", 0)),
            iterations=int(data.get("trace", {}).get("iterations", 0)),
            models_used=tuple(data.get("models_used", ())),
            total_tokens=int(data.get("total_tokens", 0)),
            trace=data.get("trace", {}),
        )

    def _make_handlers(
        self,
        bundle: EvidenceBundle,
        state: dict[str, Any],
    ) -> dict[str, Any]:
        def _get_case_evidence(case_id: str) -> dict[str, Any]:
            if case_id != bundle.case_id:
                return build_case_evidence(case_id, paths=self._paths).compact_payload
            return bundle.compact_payload

        def _inspect_ad_creative(ad_ids: list[str]) -> dict[str, Any]:
            out = self._creative.inspect_ad_creative(ad_ids)
            for ad_entry in out.get("ads", []):
                aid = ad_entry.get("ad_id")
                if aid:
                    state["creative_notes"][aid] = ad_entry
            return out

        def _validate_plan(case_id: str, plan_json: dict[str, Any]) -> dict[str, Any]:
            if isinstance(plan_json, str):
                plan_json = json.loads(plan_json)
            normalized = _normalize_tool_plan(plan_json, bundle)
            state["last_draft"] = normalized
            res = validate_plan(case_id, normalized, bundle=bundle)
            state["validation_history"].append(
                {
                    "valid": res["valid"],
                    "errors": res["errors"],
                    "warnings": res["warnings"],
                }
            )
            state["last_errors"] = list(res["errors"])
            return res

        return {
            "get_case_evidence": _get_case_evidence,
            "inspect_ad_creative": _inspect_ad_creative,
            "compute_budget_and_test_math": compute_budget_and_test_math,
            "validate_plan": _validate_plan,
        }

    def _short_circuit_on_valid(
        self, fn_name: str, fn_args: dict[str, Any], payload: dict[str, Any]
    ) -> dict[str, Any] | None:
        if fn_name == "validate_plan" and payload.get("valid") is True:
            plan = fn_args.get("plan_json")
            if isinstance(plan, str):
                plan = json.loads(plan)
            if isinstance(plan, dict):
                return plan
        return None

    def _run_phase(
        self,
        *,
        models: tuple[str, ...],
        prompt: str,
        bundle: EvidenceBundle,
        state: dict[str, Any],
        thinking_level: str | None,
        max_iterations: int,
        purpose: str,
    ) -> dict[str, Any] | None:
        handlers = self._make_handlers(bundle, state)
        phase_trace: dict[str, Any] = {
            "models_used": [],
            "tool_calls": [],
            "iterations": 0,
            "total_tokens": 0,
        }
        try:
            loop_res: ToolLoopResult = self._client.run_tool_loop(
                models=models,
                initial_prompt=prompt,
                tool_declarations=self._tools,
                tool_handlers=handlers,
                purpose=purpose,
                case_id=bundle.case_id,
                system_instruction=AGENT_SYSTEM_INSTRUCTION,
                thinking_level=thinking_level,
                max_iterations=max_iterations,
                stop_when_tool_returns=self._short_circuit_on_valid,
                trace_sink=phase_trace,
            )
            if loop_res.short_circuited_plan is not None:
                return _normalize_tool_plan(loop_res.short_circuited_plan, bundle)

            parsed = _try_parse_plan_text(loop_res.final_text)
            if parsed is not None:
                parsed = _normalize_tool_plan(parsed, bundle)
                state["last_draft"] = parsed
                val = validate_plan(bundle.case_id, parsed, bundle=bundle)
                state["validation_history"].append(
                    {"valid": val["valid"], "errors": val["errors"], "warnings": val["warnings"]}
                )
                state["last_errors"] = list(val["errors"])
                if val["valid"]:
                    return parsed
            elif not state["last_errors"]:
                state["last_errors"] = ["Model returned non-JSON final output without calling validate_plan."]
        except Exception as exc:
            state["last_errors"] = [f"Loop error: {exc}"]
        finally:
            state["models_used"].extend(phase_trace["models_used"])
            state["iterations"] += int(phase_trace["iterations"])
            state["total_tokens"] += int(phase_trace["total_tokens"])
            state["tool_calls"].extend(phase_trace["tool_calls"])
        return None

    def solve_case(
        self,
        case_id: str,
        *,
        resume: bool = True,
        write_trace: bool = False,
    ) -> CaseSolveResult:
        """Solve one case with bounded agent loop, compact repair, escalation, and fallback."""
        if resume:
            existing = self.load_checkpoint(case_id)
            if existing is not None:
                if write_trace and not self._trace_path(case_id).is_file():
                    self._write_json_atomic(self._trace_path(case_id), existing.trace)
                return existing

        bundle = build_case_evidence(case_id, paths=self._paths)
        state: dict[str, Any] = {
            "models_used": [],
            "iterations": 0,
            "total_tokens": 0,
            "tool_calls": [],
            "validation_history": [],
            "creative_notes": {},
            "last_draft": None,
            "last_errors": [],
        }

        # Phase 1: Standard AGENT_MODELS (Flash-Lite uses "low", Gemma 4 uses "minimal")
        validated_plan = self._run_phase(
            models=AGENT_MODELS,
            prompt=build_initial_case_prompt(case_id),
            bundle=bundle,
            state=state,
            thinking_level=None,
            max_iterations=self._max_iterations,
            purpose="agent",
        )

        # Phase 2: Up to 2 TPM-safe compact repair attempts on AGENT_MODELS (thinking_level="high")
        repair_attempts = 0
        while validated_plan is None and repair_attempts < self._max_repairs:
            repair_attempts += 1
            repair_prompt = build_repair_prompt(
                case_id=case_id,
                compact_evidence=bundle.compact_payload,
                creative_notes=state["creative_notes"] or None,
                draft_plan=state["last_draft"],
                validation_errors=state["last_errors"] or ["Draft failed validation."],
            )
            validated_plan = self._run_phase(
                models=AGENT_MODELS,
                prompt=repair_prompt,
                bundle=bundle,
                state=state,
                thinking_level="high",
                max_iterations=4,
                purpose="agent_repair",
            )

        # Phase 3: Escalation reserve (20 RPD models) only after 2 failed repairs
        escalated = False
        if validated_plan is None:
            escalated = True
            esc_prompt = build_repair_prompt(
                case_id=case_id,
                compact_evidence=bundle.compact_payload,
                creative_notes=state["creative_notes"] or None,
                draft_plan=state["last_draft"],
                validation_errors=state["last_errors"] or ["Draft failed validation."],
            )
            validated_plan = self._run_phase(
                models=ESCALATION_MODELS,
                prompt=esc_prompt,
                bundle=bundle,
                state=state,
                thinking_level="high",
                max_iterations=4,
                purpose="agent_escalation",
            )

        # Phase 4: Conservative deterministic fallback if all model paths failed
        fallback_used = False
        if validated_plan is None:
            fallback_used = True
            validated_plan = build_deterministic_fallback_plan(bundle)

        validated_plan = dict(validated_plan)
        validated_plan.setdefault("case_id", case_id)
        final_check = validate_plan(case_id, validated_plan, bundle=bundle)
        trace = {
            "case_id": case_id,
            "models_used": state["models_used"],
            "iterations": state["iterations"],
            "repair_attempts": repair_attempts,
            "escalated": escalated,
            "fallback_used": fallback_used,
            "valid": final_check["valid"],
            "total_tokens": state["total_tokens"],
            "tool_calls": state["tool_calls"],
            "validation_history": state["validation_history"],
            "final_plan": validated_plan,
        }
        checkpoint_payload = {
            "case_id": case_id,
            "plan": validated_plan,
            "valid": final_check["valid"],
            "fallback_used": fallback_used,
            "escalated": escalated,
            "repair_attempts": repair_attempts,
            "models_used": state["models_used"],
            "total_tokens": state["total_tokens"],
            "trace": trace,
        }
        self._write_json_atomic(self._checkpoint_path(case_id), checkpoint_payload)
        if write_trace:
            self._write_json_atomic(self._trace_path(case_id), trace)

        return CaseSolveResult(
            case_id=case_id,
            plan=validated_plan,
            valid=bool(final_check["valid"]),
            fallback_used=fallback_used,
            escalated=escalated,
            repair_attempts=repair_attempts,
            iterations=state["iterations"],
            models_used=tuple(state["models_used"]),
            total_tokens=state["total_tokens"],
            trace=trace,
        )
