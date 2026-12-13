"""Compare generated sample outputs against dataset/sample_output.csv ground truth."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import get_runtime_paths  # noqa: E402
from dataset_paths import DatasetPaths, get_dataset_paths, read_csv_rows  # noqa: E402
from evaluation.evaluator import evaluate_case_layer1  # noqa: E402
from evidence_tools import build_case_evidence  # noqa: E402


def _alloc_map(raw_json: str) -> dict[tuple[str, str], float]:
    out: dict[tuple[str, str], float] = {}
    for item in json.loads(raw_json or "[]"):
        aid = str(item.get("ad_variant_id", ""))
        sid = str((item.get("scope") or {}).get("scope_id", ""))
        out[(aid, sid)] = float(item.get("allocation_usd", 0.0))
    return out


def _pair_f1(pred: set[tuple[str, str]], truth: set[tuple[str, str]]) -> float:
    if not pred and not truth:
        return 1.0
    if not pred or not truth:
        return 0.0
    tp = len(pred & truth)
    if tp == 0:
        return 0.0
    prec = tp / len(pred)
    rec = tp / len(truth)
    return (2 * prec * rec) / (prec + rec)


def _compare_comparisons(gen_list: list[dict[str, Any]], gt_list: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    gt_analyzed = {c.get("comparison_id") for c in gt_list if c.get("status") == "analyzed"}
    gen_analyzed = {c.get("comparison_id") for c in gen_list if c.get("status") == "analyzed"}
    if gt_analyzed != gen_analyzed:
        diffs.append(f"analyzed comparison_ids {sorted(gen_analyzed)} != {sorted(gt_analyzed)}")

    gt_prop = [c for c in gt_list if c.get("status") == "proposed"]
    gen_prop = [c for c in gen_list if c.get("status") == "proposed"]
    if bool(gt_prop) != bool(gen_prop):
        diffs.append(f"proposed test count {len(gen_prop)} vs gt {len(gt_prop)}")
    elif gt_prop and gen_prop:
        for flag in ("fits_budget", "fits_deadline"):
            if flag in gt_prop[0] and gen_prop[0].get(flag) != gt_prop[0][flag]:
                diffs.append(f"proposed.{flag} {gen_prop[0].get(flag)} != {gt_prop[0][flag]}")
    return len(diffs) == 0, diffs


def _compare_creatives(gen_list: list[dict[str, Any]], gt_list: list[dict[str, Any]]) -> tuple[bool, list[str]]:
    diffs: list[str] = []
    if bool(gt_list) != bool(gen_list):
        diffs.append(f"creative_recs count {len(gen_list)} vs gt {len(gt_list)}")
    elif gt_list and gen_list:
        gt_ads = {r.get("ad_variant_id") for r in gt_list}
        gen_ads = {r.get("ad_variant_id") for r in gen_list}
        if not (gt_ads & gen_ads):
            diffs.append(f"creative ad_variant_id {gen_ads} misses {gt_ads}")
    return len(diffs) == 0, diffs


def score_samples(
    generated_csv: Path,
    *,
    paths: DatasetPaths | None = None,
    top_n_diffs: int = 10,
) -> dict[str, Any]:
    """Compare generated sample CSV against dataset/sample_output.csv and score alignment."""
    ds_paths = paths or get_dataset_paths()
    _, req_rows = read_csv_rows(ds_paths.sample_marketing_requests_csv)
    _, gt_rows = read_csv_rows(ds_paths.sample_output_csv)
    _, gen_rows = read_csv_rows(generated_csv)

    gt_by_id = {r["case_id"]: r for r in gt_rows}
    gen_by_id = {r["case_id"]: r for r in gen_rows}

    total = len(req_rows)
    layer1_ok = 0
    budget_reconciled = 0
    unalloc_exact = 0
    alloc_usd_exact = 0
    f1_scores: list[float] = []
    dm_matched = 0
    dm_total = 0
    cmp_exact = 0
    creative_exact = 0
    valid_citations_total = 0
    case_diffs: list[tuple[int, str, list[str]]] = []

    for req in req_rows:
        cid = req["case_id"]
        gt = gt_by_id[cid]
        gen = gen_by_id.get(cid)
        if gen is None:
            case_diffs.append((100, cid, ["Missing row in generated CSV"]))
            continue

        bundle = build_case_evidence(cid, paths=ds_paths)
        l1 = evaluate_case_layer1(cid, gen, None, bundle)
        issues: list[str] = []
        severity = 0

        if l1.passed:
            layer1_ok += 1
        else:
            severity += 50
            issues.extend(list(l1.errors[:2]))

        gen_alloc = _alloc_map(gen["allocations_json"])
        gt_alloc = _alloc_map(gt["allocations_json"])
        gen_unalloc = float(gen["unallocated_budget_usd"])
        gt_unalloc = float(gt["unallocated_budget_usd"])
        if abs((sum(gen_alloc.values()) + gen_unalloc) - float(req["budget_usd"])) <= 1e-4:
            budget_reconciled += 1
        if abs(gen_unalloc - gt_unalloc) <= 0.01:
            unalloc_exact += 1
        else:
            severity += 15
            issues.append(f"unallocated {gen_unalloc} != gt {gt_unalloc}")

        f1 = _pair_f1(set(gen_alloc), set(gt_alloc))
        f1_scores.append(f1)
        exact_usd = set(gen_alloc) == set(gt_alloc) and all(
            abs(gen_alloc[k] - gt_alloc[k]) <= 0.01 for k in gt_alloc
        )
        if exact_usd:
            alloc_usd_exact += 1
        else:
            severity += int(round((1.0 - f1) * 20)) + 10
            issues.append(f"alloc {gen_alloc} != gt {gt_alloc}")

        gen_dm = {
            (d["ad_variant_id"], d["scope"]["scope_id"]): d
            for d in json.loads(gen["decision_metrics_json"] or "[]")
        }
        for g_d in json.loads(gt["decision_metrics_json"] or "[]"):
            dm_total += 1
            key = (g_d["ad_variant_id"], g_d["scope"]["scope_id"])
            p_d = gen_dm.get(key)
            if (
                p_d
                and p_d["primary"].get("status") == g_d["primary"].get("status")
                and p_d["secondary"].get("status") == g_d["secondary"].get("status")
                and p_d["secondary"].get("meets_limit") == g_d["secondary"].get("meets_limit")
            ):
                dm_matched += 1

        cmp_ok, cmp_diffs = _compare_comparisons(
            json.loads(gen["comparisons_json"] or "[]"),
            json.loads(gt["comparisons_json"] or "[]"),
        )
        if cmp_ok:
            cmp_exact += 1
        else:
            severity += 8
            issues.extend(cmp_diffs)

        cr_ok, cr_diffs = _compare_creatives(
            json.loads(gen["creative_recommendations_json"] or "[]"),
            json.loads(gt["creative_recommendations_json"] or "[]"),
        )
        if cr_ok:
            creative_exact += 1
        else:
            severity += 8
            issues.extend(cr_diffs)

        refs = json.loads(gen["evidence_refs_json"] or "[]")
        if refs and all(r.get("source_id") in bundle.valid_source_ids for r in refs):
            valid_citations_total += 1

        if issues:
            case_diffs.append((severity, cid, issues))

    case_diffs.sort(reverse=True)
    scorecard = {
        "total_samples": total,
        "layer1_valid": f"{layer1_ok}/{total}",
        "budget_reconciled": f"{budget_reconciled}/{total}",
        "unallocated_exact_match": f"{unalloc_exact}/{total}",
        "alloc_usd_exact_match": f"{alloc_usd_exact}/{total}",
        "avg_alloc_pair_f1": round(sum(f1_scores) / max(1, len(f1_scores)), 4),
        "decision_metrics_match": f"{dm_matched}/{dm_total}",
        "comparisons_match": f"{cmp_exact}/{total}",
        "creative_recs_match": f"{creative_exact}/{total}",
        "valid_citations": f"{valid_citations_total}/{total}",
        "top_diffs": [
            {"case_id": cid, "severity": sev, "diffs": errs}
            for sev, cid, errs in case_diffs[:top_n_diffs]
        ],
    }
    return scorecard


def main() -> None:
    """CLI entrypoint to score a sample CSV against dataset/sample_output.csv."""
    ds_paths = get_dataset_paths()
    rt_paths = get_runtime_paths(ds_paths.repo_root)
    parser = argparse.ArgumentParser(description="Score generated sample CSV against sample_output.csv.")
    parser.add_argument(
        "--csv",
        type=Path,
        default=rt_paths.runtime_dir / "sample_output_gen.csv",
        help="Generated sample CSV path.",
    )
    parser.add_argument("--top", type=int, default=10, help="Max mismatched cases to print.")
    args = parser.parse_args()

    scorecard = score_samples(args.csv, paths=ds_paths, top_n_diffs=args.top)
    print("=== Sample Scorecard ===")
    for k, v in scorecard.items():
        if k != "top_diffs":
            print(f"  {k}: {v}")
    print(f"=== Largest Diffs ({len(scorecard['top_diffs'])}) ===")
    for item in scorecard["top_diffs"]:
        print(f"  {item['case_id']} (sev={item['severity']}): {'; '.join(item['diffs'])}")


if __name__ == "__main__":
    main()
