"""Verify evidence tools, math formulas, token budgets, and validator on 37 samples & 500 scored cases."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from dataset_paths import get_dataset_paths, read_csv_rows  # noqa: E402
from evidence_tools import build_case_evidence  # noqa: E402
from plan_validator import validate_plan  # noqa: E402


def _num_close(a: Any, b: Any, tol: float = 0.015) -> bool:
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(float(a) - float(b)) <= tol


def verify_worked_samples() -> None:
    """Validate all 37 sample_output.csv plans and diff all 270 decision_metrics entries."""
    paths = get_dataset_paths()
    _, sample_outs = read_csv_rows(paths.sample_output_csv)

    val_passes = 0
    val_failures: list[tuple[str, list[str]]] = []
    dm_total = 0
    dm_exact_matches = 0
    dm_mismatches: list[str] = []
    sample_tokens: list[int] = []

    for row in sample_outs:
        cid = row["case_id"]
        bundle = build_case_evidence(cid, paths=paths)
        sample_tokens.append(len(json.dumps(bundle.compact_payload)) // 4)

        val_res = validate_plan(cid, row, bundle=bundle)
        if val_res["valid"]:
            val_passes += 1
        else:
            val_failures.append((cid, val_res["errors"]))

        for dm in json.loads(row["decision_metrics_json"]):
            dm_total += 1
            aid = dm["ad_variant_id"]
            sid = dm["scope"]["scope_id"]
            obs = bundle.ad_scope_metrics.get((aid, sid))
            if obs is None:
                dm_mismatches.append(f"{cid} ({aid}, {sid}): missing from deterministic ad_scope_metrics")
                continue

            diffs: list[str] = []
            if "spend_usd" in dm and not _num_close(dm["spend_usd"], obs["spend_usd"], tol=1e-6):
                diffs.append(f"spend {obs['spend_usd']} != sample {dm['spend_usd']}")
            if "qualifying_outcomes" in dm and dm["qualifying_outcomes"] != obs["qualifying_outcomes"]:
                diffs.append(
                    f"outcomes {obs['qualifying_outcomes']} != sample {dm['qualifying_outcomes']}"
                )
            for part in ("primary", "secondary"):
                s_blk = dm[part]
                o_blk = obs[part]
                if s_blk["status"] != o_blk["status"]:
                    diffs.append(f"{part}.status {o_blk['status']} != sample {s_blk['status']}")
                if not _num_close(s_blk["value"], o_blk["value"]):
                    diffs.append(f"{part}.value {o_blk['value']} != sample {s_blk['value']}")
                if part == "secondary" and s_blk["meets_limit"] != o_blk["meets_limit"]:
                    diffs.append(
                        f"secondary.meets_limit {o_blk['meets_limit']} != sample {s_blk['meets_limit']}"
                    )
            if diffs:
                dm_mismatches.append(f"{cid} ({aid}, {sid}): " + "; ".join(diffs))
            else:
                dm_exact_matches += 1

    print(f"Sample validate_plan passes: {val_passes}/{len(sample_outs)}")
    if val_failures:
        for cid, errs in val_failures[:10]:
            print(f"  VALIDATOR FAIL {cid}: {errs}")

    print(f"Sample decision_metrics exact matches: {dm_exact_matches}/{dm_total}")
    if dm_mismatches:
        for msg in dm_mismatches[:20]:
            print(f"  METRIC DIFF {msg}")
    print(
        f"Sample compact_payload est tokens (~chars/4): min={min(sample_tokens)}, "
        f"avg={sum(sample_tokens)//len(sample_tokens)}, max={max(sample_tokens)}"
    )


def verify_all_scored_evidence() -> None:
    """Build compact evidence bundles for all 500 scored requests and check token sizes."""
    paths = get_dataset_paths()
    _, scored_rows = read_csv_rows(paths.marketing_requests_csv)
    token_estimates: list[tuple[int, str]] = []
    for row in scored_rows:
        cid = row["case_id"]
        bundle = build_case_evidence(cid, paths=paths)
        est_tok = len(json.dumps(bundle.compact_payload)) // 4
        token_estimates.append((est_tok, cid))

    token_estimates.sort()
    counts = [t for t, _ in token_estimates]
    p95 = counts[int(0.95 * len(counts))]
    over_3k = [(cid, t) for t, cid in token_estimates if t > 3000]
    print(
        f"Scored evidence built: {len(scored_rows)}/500 | est tokens: "
        f"min={counts[0]}, avg={sum(counts)//len(counts)}, p95={p95}, max={counts[-1]} ({token_estimates[-1][1]})"
    )
    print(f"Scored payloads > 3000 est tokens: {len(over_3k)} {over_3k[:10]}")


if __name__ == "__main__":
    verify_worked_samples()
    verify_all_scored_evidence()
