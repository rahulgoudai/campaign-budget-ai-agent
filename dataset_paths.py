"""Centralized read-only paths and loaders for the challenge dataset."""

from __future__ import annotations

import csv
import sqlite3
from dataclasses import dataclass
from pathlib import Path

SQLITE_DB_FILES: dict[str, str] = {
    "ab_tests": "ab_tests.sqlite",
    "ad_limits": "ad_limits.sqlite",
    "ads": "ads.sqlite",
    "case_scopes": "case_scopes.sqlite",
    "delivery_report": "delivery_report.sqlite",
    "outcome_reports": "outcome_reports.sqlite",
    "secondary_reports": "secondary_reports.sqlite",
    "video_segment_metrics": "video_segment_metrics.sqlite",
}


@dataclass(frozen=True)
class DatasetPaths:
    """Resolved filesystem paths for all kickoff inputs under dataset/."""

    repo_root: Path
    dataset_dir: Path
    marketing_requests_csv: Path
    sample_marketing_requests_csv: Path
    sample_output_csv: Path
    output_template_csv: Path
    campaign_briefs_dir: Path
    media_dir: Path
    sqlite_dbs: dict[str, Path]


def get_dataset_paths(repo_root: Path | None = None) -> DatasetPaths:
    """Build and verify DatasetPaths relative to the repository root."""
    root = (repo_root or Path(__file__).resolve().parent.parent).resolve()
    dataset_dir = root / "dataset"
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"Dataset directory not found: {dataset_dir}")

    sqlite_dbs = {
        name: dataset_dir / filename for name, filename in SQLITE_DB_FILES.items()
    }
    return DatasetPaths(
        repo_root=root,
        dataset_dir=dataset_dir,
        marketing_requests_csv=dataset_dir / "marketing_requests.csv",
        sample_marketing_requests_csv=dataset_dir / "sample_marketing_requests.csv",
        sample_output_csv=dataset_dir / "sample_output.csv",
        output_template_csv=dataset_dir / "output.csv",
        campaign_briefs_dir=dataset_dir / "campaign_briefs",
        media_dir=dataset_dir / "media",
        sqlite_dbs=sqlite_dbs,
    )


def open_sqlite_readonly(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database in read-only URI mode with Row factory."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite file not found: {db_path}")
    conn = sqlite3.connect(f"file:{db_path.as_posix()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def read_csv_rows(csv_path: Path) -> tuple[list[str], list[dict[str, str]]]:
    """Read a UTF-8 CSV file and return its header list and row dicts."""
    if not csv_path.is_file():
        raise FileNotFoundError(f"CSV file not found: {csv_path}")
    with csv_path.open("r", encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        fieldnames = list(reader.fieldnames or [])
        rows = [dict(row) for row in reader]
    return fieldnames, rows
