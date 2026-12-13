"""CLI entrypoint to run the marketing campaign agent on samples or scored requests."""

from __future__ import annotations

import argparse
import sys
import threading
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

CODE_DIR = Path(__file__).resolve().parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from agent import CampaignAgent, CaseSolveResult  # noqa: E402
from config import get_runtime_paths  # noqa: E402
from csv_writer import write_output_csv  # noqa: E402
from dataset_paths import get_dataset_paths, read_csv_rows  # noqa: E402
from usage_tracker import write_usage_report  # noqa: E402


def run_batch(
    *,
    case_ids: list[str],
    output_path: Path,
    resume: bool,
    write_traces: bool,
    write_usage: bool,
    max_workers: int = 1,
    agent: CampaignAgent | None = None,
) -> dict[str, Any]:
    """Run CampaignAgent across ordered case_ids, write output CSV, and summarize results."""
    runner = agent or CampaignAgent()
    if hasattr(runner, "_client"):
        runner._client.set_run_phase("samples" if not write_traces else "scored_agent")
    plans_by_case: dict[str, dict[str, Any]] = {}
    results_by_case: dict[str, CaseSolveResult] = {}

    workers = max(1, int(max_workers))
    if workers == 1:
        for idx, cid in enumerate(case_ids, start=1):
            res = runner.solve_case(cid, resume=resume, write_trace=write_traces)
            plans_by_case[cid] = res.plan
            results_by_case[cid] = res
            if idx % 25 == 0 or idx == len(case_ids):
                print(
                    f"[{idx}/{len(case_ids)}] {cid}: valid={res.valid}, "
                    f"repairs={res.repair_attempts}, escalated={res.escalated}, "
                    f"fallback={res.fallback_used}, models={res.models_used}"
                )
    else:
        lock = threading.Lock()
        done = 0
        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {
                pool.submit(runner.solve_case, cid, resume=resume, write_trace=write_traces): cid
                for cid in case_ids
            }
            for fut in as_completed(futs):
                cid = futs[fut]
                res = fut.result()
                with lock:
                    plans_by_case[cid] = res.plan
                    results_by_case[cid] = res
                    done += 1
                    if done % 25 == 0 or done == len(case_ids):
                        print(
                            f"[{done}/{len(case_ids)}] {cid}: valid={res.valid}, "
                            f"repairs={res.repair_attempts}, escalated={res.escalated}, "
                            f"fallback={res.fallback_used}, models={res.models_used}"
                        )

    results = [results_by_case[cid] for cid in case_ids]
    write_output_csv(plans_by_case, case_ids, output_path)
    if write_usage:
        rt = get_runtime_paths()
        write_usage_report(
            rt.usage_log_file,
            rt.evaluation_dir / "usage_report.md",
            num_requests=len(case_ids),
            run_phases={"scored_agent", "media_cache"},
        )

    return {
        "total_cases": len(results),
        "valid_cases": sum(1 for r in results if r.valid),
        "repaired_cases": sum(1 for r in results if r.repair_attempts > 0),
        "escalated_cases": sum(1 for r in results if r.escalated),
        "fallback_cases": sum(1 for r in results if r.fallback_used),
        "total_tokens": sum(r.total_tokens for r in results),
        "output_path": str(output_path),
    }


def main() -> None:
    """Parse CLI arguments and run campaign planning batch."""
    parser = argparse.ArgumentParser(description="Run HackerRank Orchestrate campaign agent.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--samples", action="store_true", help="Run on the 37 sample requests.")
    mode.add_argument("--scored", action="store_true", help="Run on the 500 scored requests (default).")
    parser.add_argument("--cases", nargs="+", help="Run only specific case_id values.")
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N cases.")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent worker threads.")
    parser.add_argument("--no-resume", action="store_true", help="Ignore existing checkpoints and rerun.")
    parser.add_argument("--output", type=Path, default=None, help="Override output CSV path.")
    args = parser.parse_args()

    ds_paths = get_dataset_paths()
    rt_paths = get_runtime_paths(ds_paths.repo_root)

    if args.samples:
        _, rows = read_csv_rows(ds_paths.sample_marketing_requests_csv)
        default_out = rt_paths.runtime_dir / "sample_output_gen.csv"
        write_traces = False
        write_usage = False
    else:
        _, rows = read_csv_rows(ds_paths.marketing_requests_csv)
        default_out = ds_paths.repo_root / "output.csv"
        write_traces = True
        write_usage = True

    case_ids = [r["case_id"] for r in rows]
    if args.cases:
        requested = set(args.cases)
        case_ids = [cid for cid in case_ids if cid in requested]
    if args.limit is not None:
        case_ids = case_ids[: args.limit]

    out_path = args.output or default_out
    summary = run_batch(
        case_ids=case_ids,
        output_path=out_path,
        resume=not args.no_resume,
        write_traces=write_traces,
        write_usage=write_usage,
        max_workers=max(1, args.workers),
    )
    print("Run summary:", summary)


if __name__ == "__main__":
    main()
