"""Deterministic metric, budget, cap, and A/B test feasibility calculations."""

from __future__ import annotations

from datetime import date, timedelta
from decimal import Decimal, ROUND_HALF_UP
from typing import Any


def to_decimal(value: float | int | str) -> Decimal:
    """Convert a numeric value safely into Decimal via string representation."""
    return Decimal(str(value))


def round_usd(value: float | Decimal) -> float:
    """Round a USD amount cleanly to 2 decimal places (using integer if exact)."""
    dec = to_decimal(value).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    as_float = float(dec)
    return int(dec) if dec == dec.to_integral_value() else as_float


def compute_primary_metric(
    *,
    objective: str,
    spend_usd: float,
    qualifying_outcomes: int | None,
    status_hint: str = "confirmed",
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
) -> dict[str, Any]:
    """Compute primary metric dict matching decision_metrics_json schema."""
    unit_map = {
        "cost_per_outcome": "USD",
        "net_value": "USD",
        "max_confirmed_outcomes": "count",
    }
    unit = unit_map.get(objective, "USD")

    if qualifying_outcomes is None or status_hint in ("pending", "unavailable"):
        return {
            "name": objective,
            "value": None,
            "unit": unit,
            "status": status_hint if status_hint in ("pending", "unavailable") else "unavailable",
        }

    if objective == "cost_per_outcome":
        if qualifying_outcomes <= 0:
            return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
        val = round(float(spend_usd) / float(qualifying_outcomes), 2)
        return {"name": objective, "value": val, "unit": "USD", "status": "confirmed"}

    if objective == "net_value":
        if outcome_value_usd is None:
            return {"name": objective, "value": None, "unit": "USD", "status": "unavailable"}
        inc = float(incentive_cost_usd) if incentive_cost_usd is not None else 0.0
        net = float(qualifying_outcomes) * (float(outcome_value_usd) - inc) - float(spend_usd)
        return {"name": objective, "value": round(net, 2), "unit": "USD", "status": "confirmed"}

    if objective == "max_confirmed_outcomes":
        return {
            "name": objective,
            "value": int(qualifying_outcomes),
            "unit": "count",
            "status": "confirmed",
        }

    raise ValueError(f"Unsupported objective: {objective}")


def evaluate_secondary_operator(
    value_pct: float, operator: str, limit_pct: float
) -> bool:
    """Evaluate a percentage metric against an operator and limit threshold."""
    if operator == "<=":
        return value_pct <= limit_pct + 1e-9
    if operator == "<":
        return value_pct < limit_pct - 1e-9
    if operator == ">=":
        return value_pct >= limit_pct - 1e-9
    if operator == ">":
        return value_pct > limit_pct + 1e-9
    raise ValueError(f"Unsupported secondary operator: {operator}")


def compute_secondary_metric(
    *,
    metric_name: str,
    numerator: int | None,
    denominator: int | None,
    operator: str,
    limit_pct: float,
    status_hint: str = "confirmed",
) -> dict[str, Any]:
    """Compute secondary percentage rate and limit check with null vs 0 handling."""
    base = {
        "name": metric_name,
        "unit": "percent",
        "operator": operator,
        "limit": limit_pct,
    }
    if numerator is None or status_hint == "pending":
        return {**base, "value": None, "status": "pending", "meets_limit": None}
    if denominator is None or denominator <= 0 or status_hint == "unavailable":
        return {**base, "value": None, "status": "unavailable", "meets_limit": None}

    pct = round((float(numerator) / float(denominator)) * 100.0, 2)
    meets = evaluate_secondary_operator(pct, operator, float(limit_pct))
    return {**base, "value": pct, "status": "confirmed", "meets_limit": meets}


def compute_effective_spend_cap(
    *,
    scope_max_spend_usd: float | None,
    ad_limit_max_spend_usd: float | None,
    remaining_budget_usd: float,
) -> float:
    """Return the tightest non-negative spend cap across scope, ad limit, and budget."""
    caps = [float(remaining_budget_usd)]
    if scope_max_spend_usd is not None:
        caps.append(float(scope_max_spend_usd))
    if ad_limit_max_spend_usd is not None:
        caps.append(float(ad_limit_max_spend_usd))
    return round(max(0.0, min(caps)), 2)


def compute_test_feasibility(
    *,
    budget_usd: float,
    rollout_spend_usd: float,
    arm_a_cost_usd: float,
    arm_b_cost_usd: float,
    one_time_fee_usd: float = 0.0,
    test_start_date: str | None = None,
    delivery_days: int | None = None,
    reporting_days: int | None = None,
    test_deadline_date: str | None = None,
) -> dict[str, Any]:
    """Compute proposed A/B test cost, remaining budget, and optional schedule feasibility."""
    estimated_cost = round(
        float(arm_a_cost_usd) + float(arm_b_cost_usd) + float(one_time_fee_usd), 2
    )
    available_for_test = round(float(budget_usd) - float(rollout_spend_usd), 2)
    fits_budget = available_for_test + 1e-9 >= estimated_cost

    result: dict[str, Any] = {
        "estimated_cost_usd": estimated_cost,
        "available_for_test_usd": available_for_test,
        "fits_budget": fits_budget,
    }
    if (
        test_start_date is not None
        and delivery_days is not None
        and reporting_days is not None
        and test_deadline_date is not None
    ):
        start = date.fromisoformat(test_start_date)
        result_date = start + timedelta(days=int(delivery_days) + int(reporting_days))
        deadline = date.fromisoformat(test_deadline_date)
        result["result_ready_on"] = result_date.isoformat()
        result["test_deadline"] = deadline.isoformat()
        result["fits_deadline"] = result_date <= deadline
    return result


def compute_budget_and_test_math(
    *,
    budget_usd: float,
    objective: str = "cost_per_outcome",
    allocations: list[dict[str, Any]] | None = None,
    outcome_value_usd: float | None = None,
    incentive_cost_usd: float | None = None,
    arm_summaries: list[dict[str, Any]] | None = None,
    secondary_metric: str = "",
    secondary_operator: str = "<=",
    secondary_limit_pct: float = 0.0,
    proposed_test: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Deterministic calculator tool for budget reconciliation, arm pooling, and test math."""
    alloc_list = allocations or []
    total_allocated = sum(to_decimal(item["allocation_usd"]) for item in alloc_list)
    remaining = to_decimal(budget_usd) - total_allocated

    output: dict[str, Any] = {
        "budget_usd": round_usd(budget_usd),
        "total_allocated_usd": round_usd(total_allocated),
        "unallocated_budget_usd": round_usd(remaining),
        "within_budget": remaining >= Decimal("-1e-6"),
    }

    if arm_summaries:
        computed_arms: list[dict[str, Any]] = []
        for arm in arm_summaries:
            spend = float(arm.get("spend_usd", 0.0))
            outcomes = arm.get("qualifying_outcomes")
            pri_status = str(arm.get("primary_status", "confirmed"))
            primary = compute_primary_metric(
                objective=objective,
                spend_usd=spend,
                qualifying_outcomes=int(outcomes) if outcomes is not None else None,
                status_hint=pri_status,
                outcome_value_usd=outcome_value_usd,
                incentive_cost_usd=incentive_cost_usd,
            )
            sec_num = arm.get("secondary_numerator")
            sec_den = arm.get("secondary_denominator")
            sec_status = str(
                arm.get("secondary_status", "pending" if sec_num is None else "confirmed")
            )
            secondary = compute_secondary_metric(
                metric_name=secondary_metric,
                numerator=int(sec_num) if sec_num is not None else None,
                denominator=int(sec_den) if sec_den is not None else None,
                operator=secondary_operator,
                limit_pct=secondary_limit_pct,
                status_hint=sec_status,
            )
            computed_arms.append(
                {
                    "arm_label": arm.get("arm_label", ""),
                    "spend_usd": round(spend, 2),
                    "qualifying_outcomes": outcomes,
                    "primary": primary,
                    "secondary": secondary,
                }
            )
        output["arms"] = computed_arms

    if proposed_test:
        output["proposed_test_feasibility"] = compute_test_feasibility(
            budget_usd=float(budget_usd),
            rollout_spend_usd=float(total_allocated),
            arm_a_cost_usd=float(proposed_test.get("arm_a_cost_usd", 0.0)),
            arm_b_cost_usd=float(proposed_test.get("arm_b_cost_usd", 0.0)),
            one_time_fee_usd=float(proposed_test.get("one_time_fee_usd", 0.0)),
            test_start_date=proposed_test.get("test_start_date"),
            delivery_days=proposed_test.get("delivery_days"),
            reporting_days=proposed_test.get("reporting_days"),
            test_deadline_date=proposed_test.get("test_deadline_date"),
        )
    return output
