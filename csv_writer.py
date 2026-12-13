"""Strict UTF-8 LF compact-JSON CSV writer matching dataset/output.csv."""

from __future__ import annotations

import csv
import json
import os
from pathlib import Path
from typing import Any

OUTPUT_CSV_COLUMNS: tuple[str, ...] = (
    "case_id",
    "allocations_json",
    "unallocated_budget_usd",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
    "rationale",
)

JSON_ARRAY_COLUMNS: tuple[str, ...] = (
    "allocations_json",
    "decision_metrics_json",
    "creative_recommendations_json",
    "comparisons_json",
    "evidence_refs_json",
)


def _compact_json_cell(value: Any) -> str:
    if isinstance(value, str):
        parsed = json.loads(value)
    else:
        parsed = value
    if not isinstance(parsed, list):
        raise ValueError(f"Expected JSON array for CSV cell, got {type(parsed).__name__}")
    return json.dumps(parsed, separators=(",", ":"), ensure_ascii=False)


def _format_number(value: Any) -> str:
    num = float(value)
    if num.is_integer():
        return str(int(num))
    return f"{round(num, 2):.2f}".rstrip("0").rstrip(".")


def plan_to_csv_row(plan: dict[str, Any], case_id: str | None = None) -> dict[str, str]:
    """Convert a validated plan dict into a serialized output.csv row dict."""
    resolved_id = str(plan.get("case_id") or case_id or "")
    if not resolved_id:
        raise ValueError("Missing case_id in plan")
    row: dict[str, str] = {
        "case_id": resolved_id,
        "unallocated_budget_usd": _format_number(plan["unallocated_budget_usd"]),
        "rationale": " ".join(str(plan["rationale"]).splitlines()).strip(),
    }
    for col in JSON_ARRAY_COLUMNS:
        row[col] = _compact_json_cell(plan.get(col, []))
    return row


def write_output_csv(
    plans_by_case: dict[str, dict[str, Any]],
    ordered_case_ids: list[str],
    output_path: Path,
) -> Path:
    """Write output.csv atomically with UTF-8 encoding, LF endings, and full coverage."""
    missing = [cid for cid in ordered_case_ids if cid not in plans_by_case]
    if missing:
        raise ValueError(
            f"Cannot write {output_path}: missing {len(missing)} cases (e.g. {missing[:5]})"
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(".csv.tmp")
    with tmp_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=list(OUTPUT_CSV_COLUMNS),
            lineterminator="\n",
        )
        writer.writeheader()
        for cid in ordered_case_ids:
            writer.writerow(plan_to_csv_row(plans_by_case[cid], case_id=cid))

    os.replace(tmp_path, output_path)
    return output_path
