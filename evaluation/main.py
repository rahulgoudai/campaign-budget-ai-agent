"""CLI entrypoint for the two-layer evaluator and evaluation report generation."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

CODE_DIR = Path(__file__).resolve().parent.parent
if str(CODE_DIR) not in sys.path:
    sys.path.insert(0, str(CODE_DIR))

from config import get_runtime_paths  # noqa: E402
from dataset_paths import get_dataset_paths  # noqa: E402
from evaluation.evaluator import evaluate_dataset  # noqa: E402
from usage_tracker import write_usage_report  # noqa: E402


def main() -> None:
    """Parse arguments, evaluate agent outputs, and write evaluation/evaluation.md."""
    ds_paths = get_dataset_paths()
    rt_paths = get_runtime_paths(ds_paths.repo_root)

    parser = argparse.ArgumentParser(description="Evaluate campaign agent outputs and traces.")
    parser.add_argument("--csv", type=Path, default=ds_paths.repo_root / "output.csv", help="CSV file to evaluate.")
    parser.add_argument("--requests", type=Path, default=ds_paths.marketing_requests_csv, help="Matching request CSV.")
    parser.add_argument("--trace-dir", type=Path, default=rt_paths.code_traces_dir, help="Directory of per-case trace JSON files.")
    parser.add_argument("--out", type=Path, default=rt_paths.evaluation_dir / "evaluation.md", help="Output Markdown evaluation report path.")
    parser.add_argument("--skip-judge", action="store_true", help="Run Layer-1 deterministic checks only (0 API calls).")
    parser.add_argument("--no-resume", action="store_true", help="Ignore cached Layer-2 judge checkpoints.")
    parser.add_argument("--limit", type=int, default=None, help="Evaluate only the first N requests.")
    parser.add_argument("--workers", type=int, default=1, help="Number of concurrent worker threads.")
    parser.add_argument("--judge-phase", type=str, default="scored_eval", help="run_phase tag applied to Layer-2 judge calls.")
    parser.add_argument("--update-usage-report", action="store_true", help="Rebuild evaluation/usage_report.md from filtered usage phases.")
    parser.add_argument("--phases", type=str, default="scored_agent,scored_eval,media_cache", help="Comma-separated run_phase tags for usage_report.md.")
    args = parser.parse_args()

    results, summary = evaluate_dataset(
        csv_path=args.csv,
        requests_csv=args.requests,
        trace_dir=args.trace_dir,
        output_md_path=args.out,
        skip_judge=args.skip_judge,
        resume=not args.no_resume,
        limit=args.limit,
        max_workers=max(1, args.workers),
        paths=ds_paths,
        judge_run_phase=args.judge_phase,
    )
    print("Evaluation summary:", summary)
    print(f"Wrote {args.out} ({len(results)} cases)")

    if args.update_usage_report:
        phase_set = {p.strip() for p in args.phases.split(",") if p.strip()}
        usage_out = rt_paths.evaluation_dir / "usage_report.md"
        write_usage_report(
            rt_paths.usage_log_file,
            usage_out,
            num_requests=summary["total"],
            run_phases=phase_set,
        )
        print(f"Updated {usage_out} for phases={sorted(phase_set)}")


if __name__ == "__main__":
    main()
