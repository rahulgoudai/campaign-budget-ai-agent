"""Deterministic verifier for candidate campaign plans against output contract & evidence."""

from __future__ import annotations

import json
from collections import defaultdict
from decimal import Decimal, InvalidOperation
from typing import Any

from evidence_tools import EvidenceBundle, build_case_evidence
from math_tools import to_decimal

VALID_METRIC_STATUSES: frozenset[str] = frozenset(
    {"confirmed", "pending", "unavailable", "partial_window", "projected"}
)
VALID_OPERATORS: frozenset[str] = frozenset({"<=", "<", ">=", ">"})


def _parse_json_list(value: Any, field_name: str, errors: list[str]) -> list[dict[str, Any]]:
    if isinstance(value, str):
        try:
            value = json.loads(value)
        except json.JSONDecodeError as exc:
            errors.append(f"{field_name} is not valid JSON: {exc}")
            return []
    if not isinstance(value, list):
        errors.append(f"{field_name} must be a JSON array")
        return []
    out: list[dict[str, Any]] = []
    for idx, item in enumerate(value):
        if not isinstance(item, dict):
            errors.append(f"{field_name}[{idx}] must be a JSON object")
        else:
            out.append(item)
    return out


def _validate_allocations_and_budget(
    allocs: list[dict[str, Any]],
    unallocated_raw: Any,
    bundle: EvidenceBundle,
    errors: list[str],
) -> None:
    try:
        unalloc = to_decimal(unallocated_raw)
    except (InvalidOperation, TypeError, ValueError):
        errors.append(f"unallocated_budget_usd must be numeric, got {unallocated_raw!r}")
        return

    if unalloc < Decimal("0"):
        errors.append(f"unallocated_budget_usd must be >= 0, got {unalloc}")

    budget = to_decimal(bundle.request["budget_usd"])
    total_alloc = Decimal("0")
    spend_by_scope: dict[str, Decimal] = defaultdict(Decimal)
    seen_pairs: set[tuple[str, str]] = set()

    for idx, item in enumerate(allocs):
        aid = item.get("ad_variant_id")
        scope_obj = item.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        amt_raw = item.get("allocation_usd")

        if not isinstance(aid, str) or not aid:
            errors.append(f"allocations_json[{idx}] missing ad_variant_id")
            continue
        if not isinstance(sid, str) or not sid:
            errors.append(f"allocations_json[{idx}] missing scope.scope_id")
            continue
        if aid in bundle.peer_ad_ids:
            errors.append(f"allocations_json[{idx}] attempts to fund peer ad {aid}")
        elif aid not in bundle.campaign_ad_ids:
            errors.append(f"allocations_json[{idx}] unknown ad_variant_id {aid}")

        if sid in bundle.ineligible_scope_ids:
            errors.append(f"allocations_json[{idx}] allocates to ineligible scope {sid}")
        elif sid not in bundle.eligible_scope_ids:
            errors.append(f"allocations_json[{idx}] unknown scope_id {sid}")

        if (aid, sid) in seen_pairs:
            errors.append(f"Duplicate allocation for ({aid}, {sid})")
        seen_pairs.add((aid, sid))

        try:
            amt = to_decimal(amt_raw)
        except (InvalidOperation, TypeError, ValueError):
            errors.append(f"allocations_json[{idx}] non-numeric allocation_usd {amt_raw!r}")
            continue
        if amt <= Decimal("0"):
            errors.append(f"allocations_json[{idx}] allocation_usd must be > 0, got {amt}")

        total_alloc += amt
        spend_by_scope[sid] += amt

        active_limit = bundle.active_ad_limits.get((sid, aid))
        if active_limit is not None:
            lim_max = active_limit.get("max_spend_usd")
            if lim_max is not None and amt > to_decimal(lim_max) + Decimal("1e-6"):
                errors.append(
                    f"Allocation ({aid}, {sid})=${amt} exceeds ad_limit {active_limit['limit_id']} cap=${lim_max}"
                )
            rem_cap = active_limit.get("remaining_capacity")
            if rem_cap is not None and int(rem_cap) == 0 and amt > Decimal("0"):
                errors.append(
                    f"Allocation ({aid}, {sid})=${amt} violates remaining_capacity=0 in {active_limit['limit_id']}"
                )

    for sid, scope_spend in spend_by_scope.items():
        cap = bundle.scope_max_spend.get(sid)
        if cap is not None and scope_spend > to_decimal(cap) + Decimal("1e-6"):
            errors.append(
                f"Scope {sid} total allocated ${scope_spend} exceeds scope max_spend_usd=${cap}"
            )

    if abs((total_alloc + unalloc) - budget) > Decimal("1e-6"):
        errors.append(
            f"Budget mismatch: allocations(${total_alloc}) + unallocated(${unalloc}) != budget(${budget})"
        )


def _validate_decision_metrics(
    metrics: list[dict[str, Any]],
    allocs: list[dict[str, Any]],
    bundle: EvidenceBundle,
    errors: list[str],
) -> None:
    plan_dm_by_pair: dict[tuple[str, str], dict[str, Any]] = {}

    for idx, dm in enumerate(metrics):
        aid = dm.get("ad_variant_id")
        scope_obj = dm.get("scope")
        sid = scope_obj.get("scope_id") if isinstance(scope_obj, dict) else None
        if not isinstance(aid, str) or not isinstance(sid, str):
            errors.append(f"decision_metrics_json[{idx}] missing ad_variant_id or scope.scope_id")
            continue
        plan_dm_by_pair[(aid, sid)] = dm

        pri = dm.get("primary")
        sec = dm.get("secondary")
        if not isinstance(pri, dict) or not isinstance(sec, dict):
            errors.append(f"decision_metrics_json[{idx}] must contain primary and secondary dicts")
            continue

        for label, block in (("primary", pri), ("secondary", sec)):
            for req_key in ("name", "value", "unit", "status"):
                if req_key not in block:
                    errors.append(f"decision_metrics_json[{idx}].{label} missing {req_key}")
            st = block.get("status")
            if st not in VALID_METRIC_STATUSES:
                errors.append(f"decision_metrics_json[{idx}].{label} invalid status {st!r}")
            val = block.get("value")
            if st in ("pending", "unavailable") and val is not None:
                errors.append(
                    f"decision_metrics_json[{idx}].{label} has status={st} so value must be null, got {val!r}"
                )
            if st == "confirmed" and val is None:
                errors.append(
                    f"decision_metrics_json[{idx}].{label} has status=confirmed so value cannot be null (use 0 for measured zero)"
                )

        op = sec.get("operator")
        if op not in VALID_OPERATORS:
            errors.append(f"decision_metrics_json[{idx}].secondary invalid operator {op!r}")
        if "limit" not in sec or "meets_limit" not in sec:
            errors.append(f"decision_metrics_json[{idx}].secondary missing limit or meets_limit")
        sec_st = sec.get("status")
        meets = sec.get("meets_limit")
        if sec_st in ("pending", "unavailable") and meets is not None:
            errors.append(
                f"decision_metrics_json[{idx}].secondary status={sec_st} requires meets_limit=null"
            )
        if sec_st == "confirmed" and not isinstance(meets, bool):
            errors.append(
                f"decision_metrics_json[{idx}].secondary status=confirmed requires boolean meets_limit"
            )

        observed = bundle.ad_scope_metrics.get((aid, sid))
        if observed is not None:
            obs_pri = observed["primary"]
            obs_sec = observed["secondary"]
            net_value_override = (
                bundle.request["objective"] == "net_value"
                and bundle.request["outcome_value_usd"] is None
                and observed["qualifying_outcomes"] is not None
            )

            if pri.get("status") == "confirmed" and obs_pri["status"] != "confirmed":
                if not net_value_override:
                    errors.append(
                        f"Cutoff violation: ({aid}, {sid}) primary reported confirmed, but evidence status is {obs_pri['status']}"
                    )
            elif pri.get("status") != obs_pri["status"] and not net_value_override:
                errors.append(
                    f"Primary status mismatch for ({aid}, {sid}): got {pri.get('status')!r}, expected {obs_pri['status']!r}"
                )

            if obs_pri["status"] == "confirmed" and pri.get("status") == "confirmed" and not net_value_override:
                try:
                    if abs(float(pri.get("value")) - float(obs_pri["value"])) > 0.02:
                        errors.append(
                            f"Primary value mismatch for ({aid}, {sid}): got {pri.get('value')!r}, expected {obs_pri['value']!r}"
                        )
                except (TypeError, ValueError):
                    errors.append(
                        f"Primary value mismatch for ({aid}, {sid}): non-numeric {pri.get('value')!r}"
                    )

            if sec.get("status") == "confirmed" and obs_sec["status"] != "confirmed":
                errors.append(
                    f"Cutoff violation: ({aid}, {sid}) secondary reported confirmed, but evidence status is {obs_sec['status']}"
                )
            elif sec.get("status") != obs_sec["status"]:
                errors.append(
                    f"Secondary status mismatch for ({aid}, {sid}): got {sec.get('status')!r}, expected {obs_sec['status']!r}"
                )

            if obs_sec["status"] == "confirmed" and sec.get("status") == "confirmed":
                try:
                    if abs(float(sec.get("value")) - float(obs_sec["value"])) > 0.02:
                        errors.append(
                            f"Secondary value mismatch for ({aid}, {sid}): got {sec.get('value')!r}, expected {obs_sec['value']!r}"
                        )
                except (TypeError, ValueError):
                    errors.append(
                        f"Secondary value mismatch for ({aid}, {sid}): non-numeric {sec.get('value')!r}"
                    )
                if sec.get("meets_limit") != obs_sec["meets_limit"]:
                    errors.append(
                        f"Secondary meets_limit mismatch for ({aid}, {sid}): got {sec.get('meets_limit')!r}, expected {obs_sec['meets_limit']!r}"
                    )

            if "spend_usd" in dm and dm["spend_usd"] is not None:
                try:
                    if abs(float(dm["spend_usd"]) - float(observed["spend_usd"])) > 0.02:
                        errors.append(
                            f"spend_usd mismatch for ({aid}, {sid}): got {dm['spend_usd']!r}, expected {observed['spend_usd']!r}"
                        )
                except (TypeError, ValueError):
                    errors.append(f"spend_usd for ({aid}, {sid}) must be numeric")

            if "qualifying_outcomes" in dm and dm["qualifying_outcomes"] != observed["qualifying_outcomes"]:
                errors.append(
                    f"qualifying_outcomes mismatch for ({aid}, {sid}): got {dm['qualifying_outcomes']!r}, expected {observed['qualifying_outcomes']!r}"
                )

    expected_eligible_pairs = {
        pair for pair in bundle.ad_scope_metrics if pair[1] in bundle.eligible_scope_ids
    }
    missing_eligible = sorted(expected_eligible_pairs - set(plan_dm_by_pair))
    if missing_eligible:
        errors.append(
            "decision_metrics_json must include every eligible (ad_variant_id, scope_id) pair from eligible_decision_metrics; missing: "
            + ", ".join(f"({a}, {s})" for a, s in missing_eligible[:6])
        )

    for idx, alloc in enumerate(allocs):
        aid = alloc.get("ad_variant_id")
        sid = (alloc.get("scope") or {}).get("scope_id")
        if not isinstance(aid, str) or not isinstance(sid, str):
            continue
        dm = plan_dm_by_pair.get((aid, sid))
        if dm is not None:
            sec = dm.get("secondary", {})
            pri = dm.get("primary", {})
            if pri.get("status") in ("pending", "unavailable"):
                errors.append(
                    f"allocations_json[{idx}] funds ({aid}, {sid}) while primary status is {pri.get('status')}"
                )
            if sec.get("status") in ("pending", "unavailable"):
                errors.append(
                    f"allocations_json[{idx}] funds ({aid}, {sid}) while secondary status is {sec.get('status')}"
                )
            if sec.get("meets_limit") is False:
                errors.append(
                    f"allocations_json[{idx}] funds ({aid}, {sid}) which fails secondary limit"
                )


def _validate_creatives_comparisons_and_refs(
    creatives: list[dict[str, Any]],
    comparisons: list[dict[str, Any]],
    refs: list[dict[str, Any]],
    bundle: EvidenceBundle,
    unallocated_raw: Any,
    errors: list[str],
    warnings: list[str],
) -> None:
    budget = to_decimal(bundle.request["budget_usd"])
    try:
        unalloc_dec: Decimal | None = to_decimal(unallocated_raw)
    except (InvalidOperation, TypeError, ValueError):
        unalloc_dec = None

    for idx, rec in enumerate(creatives):
        for req_key in ("ad_variant_id", "element", "proposed_change"):
            if req_key not in rec:
                errors.append(f"creative_recommendations_json[{idx}] missing {req_key}")
        aid = rec.get("ad_variant_id")
        if aid is not None and aid not in bundle.campaign_ad_ids and aid not in bundle.peer_ad_ids:
            errors.append(f"creative_recommendations_json[{idx}] unknown ad_variant_id {aid!r}")
        src = rec.get("source_id")
        if src is not None and src not in bundle.valid_source_ids:
            errors.append(f"creative_recommendations_json[{idx}] unknown source_id {src!r}")

    for idx, cmp_obj in enumerate(comparisons):
        status = cmp_obj.get("status")
        if status not in ("analyzed", "proposed"):
            errors.append(f"comparisons_json[{idx}] invalid status {status!r}")
            continue
        for key in ("arms", "varied", "held_fixed"):
            val = cmp_obj.get(key)
            if not isinstance(val, list) or not all(isinstance(x, str) for x in val):
                errors.append(
                    f"comparisons_json[{idx}].{key} must be a JSON array of strings (e.g. [\"arm_01\", \"arm_02\"])"
                )
        cid = cmp_obj.get("comparison_id")
        if status == "analyzed":
            if not isinstance(cid, str) or cid not in bundle.valid_source_ids:
                errors.append(
                    f"comparisons_json[{idx}] analyzed comparison_id {cid!r} not in retrieved evidence (use status='proposed' with comparison_id=null for future tests)"
                )
            if not cmp_obj.get("finding"):
                errors.append(f"comparisons_json[{idx}] analyzed entry missing finding")
        else:
            if cid is not None:
                errors.append(f"comparisons_json[{idx}] proposed comparison_id must be null")
            if not cmp_obj.get("decision_rule"):
                errors.append(f"comparisons_json[{idx}] proposed entry missing decision_rule")

            avail_raw = cmp_obj.get("available_for_test_usd")
            avail_dec: Decimal | None = None
            if avail_raw is not None:
                try:
                    avail_dec = to_decimal(avail_raw)
                except (InvalidOperation, TypeError, ValueError):
                    errors.append(
                        f"comparisons_json[{idx}].available_for_test_usd must be numeric, got {avail_raw!r}"
                    )
                else:
                    if unalloc_dec is not None and avail_dec > unalloc_dec + Decimal("1e-6"):
                        errors.append(
                            f"comparisons_json[{idx}].available_for_test_usd (${avail_dec}) exceeds unallocated_budget_usd (${unalloc_dec})"
                        )
                    elif avail_dec > budget + Decimal("1e-6"):
                        errors.append(
                            f"comparisons_json[{idx}].available_for_test_usd (${avail_dec}) exceeds budget_usd (${budget})"
                        )

            est_raw = cmp_obj.get("estimated_cost_usd")
            if est_raw is None:
                est_raw = cmp_obj.get("required_budget_usd")
            fits_budget = cmp_obj.get("fits_budget")
            if fits_budget is True and est_raw is not None:
                try:
                    est_dec = to_decimal(est_raw)
                except (InvalidOperation, TypeError, ValueError):
                    errors.append(
                        f"comparisons_json[{idx}] non-numeric estimated_cost_usd {est_raw!r}"
                    )
                else:
                    ceil_dec = unalloc_dec if unalloc_dec is not None else budget
                    if est_dec > budget + Decimal("1e-6") or est_dec > ceil_dec + Decimal("1e-6"):
                        errors.append(
                            f"comparisons_json[{idx}] sets fits_budget=true, but required test cost (${est_dec}) exceeds unallocated_budget_usd (${ceil_dec}) — set fits_budget=false or adjust allocations if eligible"
                        )

    if not refs:
        errors.append("evidence_refs_json must contain at least one valid citation")
    for idx, ref in enumerate(refs):
        sid = ref.get("source_id")
        detail = ref.get("detail")
        if not isinstance(sid, str) or not sid:
            errors.append(f"evidence_refs_json[{idx}] missing source_id")
        elif sid not in bundle.valid_source_ids:
            errors.append(
                f"evidence_refs_json[{idx}] source_id {sid!r} not found in <=as_of evidence"
            )
        if not isinstance(detail, str) or not detail.strip():
            errors.append(f"evidence_refs_json[{idx}] missing detail")


def validate_plan(
    case_id: str,
    plan: dict[str, Any],
    bundle: EvidenceBundle | None = None,
) -> dict[str, Any]:
    """Deterministically validate a candidate plan against schema, limits, and cutoff."""
    ev = bundle or build_case_evidence(case_id)
    errors: list[str] = []
    warnings: list[str] = []

    if str(plan.get("case_id", case_id)) != case_id:
        errors.append(f"case_id mismatch: expected {case_id}, got {plan.get('case_id')!r}")

    allocs = _parse_json_list(plan.get("allocations_json"), "allocations_json", errors)
    metrics = _parse_json_list(
        plan.get("decision_metrics_json"), "decision_metrics_json", errors
    )
    creatives = _parse_json_list(
        plan.get("creative_recommendations_json"), "creative_recommendations_json", errors
    )
    comparisons = _parse_json_list(
        plan.get("comparisons_json"), "comparisons_json", errors
    )
    refs = _parse_json_list(plan.get("evidence_refs_json"), "evidence_refs_json", errors)

    rationale = plan.get("rationale")
    if not isinstance(rationale, str) or not rationale.strip():
        errors.append("rationale must be a non-empty string")

    _validate_allocations_and_budget(
        allocs, plan.get("unallocated_budget_usd"), ev, errors
    )
    _validate_decision_metrics(metrics, allocs, ev, errors)
    _validate_creatives_comparisons_and_refs(
        creatives, comparisons, refs, ev, plan.get("unallocated_budget_usd"), errors, warnings
    )

    return {
        "case_id": case_id,
        "valid": len(errors) == 0,
        "errors": errors,
        "warnings": warnings,
    }
