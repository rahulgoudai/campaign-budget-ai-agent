"""Read-only audit of all CSVs, campaign briefs, SQLite tables, media, and sample outputs."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from dataset_paths import DatasetPaths, get_dataset_paths, open_sqlite_readonly, read_csv_rows


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def _summarize_requests(label: str, rows: list[dict[str, str]]) -> dict[str, Any]:
    budgets = [float(r["budget_usd"]) for r in rows]
    as_ofs = sorted(r["as_of"] for r in rows)
    deadlines = sorted(r["decision_deadline"] for r in rows if r["decision_deadline"])
    objectives = Counter(r["objective"] for r in rows)
    sec_metrics = Counter(
        (r["secondary_metric"], r["secondary_operator"]) for r in rows
    )
    with_outcome_val = sum(1 for r in rows if r["outcome_value_usd"].strip() != "")
    with_incentive_cost = sum(1 for r in rows if r["incentive_cost_usd"].strip() != "")
    print(f"{label}: rows={len(rows)}, campaigns={len({r['campaign_id'] for r in rows})}")
    print(f"  as_of range: {as_ofs[0]} .. {as_ofs[-1]}")
    print(f"  decision_deadline range: {deadlines[0]} .. {deadlines[-1]} (non-empty={len(deadlines)})")
    print(f"  budget_usd range: {min(budgets):g} .. {max(budgets):g}")
    print(f"  outcome_value_usd present: {with_outcome_val}, incentive_cost_usd present: {with_incentive_cost}")
    print(f"  objectives: {dict(objectives)}")
    print(f"  secondary (metric, op): {dict(sec_metrics)}")
    return {
        "case_ids": {r["case_id"] for r in rows},
        "campaigns": {r["campaign_id"] for r in rows},
        "case_as_of": {r["case_id"]: r["as_of"] for r in rows},
    }


def audit_csv_requests(paths: DatasetPaths) -> dict[str, Any]:
    """Compare scored and sample request CSV headers, counts, and field distributions."""
    _print_section("1. Request CSV Audit")
    scored_hdr, scored_rows = read_csv_rows(paths.marketing_requests_csv)
    sample_hdr, sample_rows = read_csv_rows(paths.sample_marketing_requests_csv)
    print(f"Headers match: {scored_hdr == sample_hdr} ({len(scored_hdr)} columns)")
    print(f"Columns: {scored_hdr}")

    scored_info = _summarize_requests("marketing_requests.csv", scored_rows)
    sample_info = _summarize_requests("sample_marketing_requests.csv", sample_rows)
    overlap = scored_info["case_ids"] & sample_info["case_ids"]
    print(f"case_id overlap between sample and scored: {len(overlap)}")

    merged_as_of = {**sample_info["case_as_of"], **scored_info["case_as_of"]}
    return {
        "scored_rows": scored_rows,
        "sample_rows": sample_rows,
        "all_campaigns": scored_info["campaigns"] | sample_info["campaigns"],
        "all_case_ids": scored_info["case_ids"] | sample_info["case_ids"],
        "case_as_of": merged_as_of,
    }


def audit_campaign_briefs(paths: DatasetPaths, expected_campaigns: set[str]) -> None:
    """Inspect markdown campaign briefs and how they map to campaign_id values."""
    _print_section("2. Campaign Briefs Audit")
    brief_files = sorted(paths.campaign_briefs_dir.glob("*.md"))
    print(f"Brief files found: {len(brief_files)}")

    found_campaign_ids: dict[str, str] = {}
    headings: Counter[str] = Counter()
    for brief_path in brief_files:
        text = brief_path.read_text(encoding="utf-8")
        match = re.search(r"\bcampaign_\d+\b", text)
        if match:
            found_campaign_ids[match.group(0)] = brief_path.name
        for line in text.splitlines():
            if line.startswith("#") or line.startswith("- **"):
                key = line.split(":", 1)[0].strip()
                headings[key] += 1

    missing = sorted(expected_campaigns - set(found_campaign_ids))
    extra = sorted(set(found_campaign_ids) - expected_campaigns)
    print(f"Mapped campaign_ids inside briefs: {len(found_campaign_ids)}")
    print(f"Missing expected campaigns: {missing}")
    print(f"Extra brief campaigns not in CSVs: {extra}")
    print(f"Sample brief filenames -> ids: {sorted(found_campaign_ids.items())[:5]}")
    print(f"Top brief headings/keys: {headings.most_common(12)}")


def audit_sqlite_schemas(paths: DatasetPaths) -> None:
    """Print row counts and columns for every SQLite database."""
    _print_section("3. SQLite Tables & Row Counts")
    for name, db_path in sorted(paths.sqlite_dbs.items()):
        with open_sqlite_readonly(db_path) as conn:
            tables = [
                r["name"]
                for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'"
                ).fetchall()
            ]
            for table in tables:
                count = conn.execute(f'SELECT COUNT(*) FROM "{table}"').fetchone()[0]
                cols = [
                    r["name"]
                    for r in conn.execute(f'PRAGMA table_info("{table}")').fetchall()
                ]
                print(f"  {name}.{table}: {count} rows | cols={cols}")


def audit_scopes_ads_and_limits(paths: DatasetPaths, all_case_ids: set[str]) -> dict[str, str | None]:
    """Audit case_scopes, ads, media files, and ad_limits."""
    _print_section("4. Scopes, Ads, Media & Ad Limits Audit")
    scope_to_case: dict[str, str | None] = {}

    with open_sqlite_readonly(paths.sqlite_dbs["case_scopes"]) as conn:
        rows = conn.execute("SELECT scope_id, case_id, eligible, max_spend_usd FROM case_scopes").fetchall()
    client_scopes = [r for r in rows if r["case_id"] is not None]
    peer_scopes = [r for r in rows if r["case_id"] is None]
    for r in rows:
        scope_to_case[r["scope_id"]] = r["case_id"]

    cases_with_scopes = {r["case_id"] for r in client_scopes}
    eligible_counts = Counter(r["eligible"] for r in client_scopes)
    with_cap = sum(1 for r in client_scopes if r["max_spend_usd"] is not None)
    print(f"case_scopes: total={len(rows)}, client={len(client_scopes)}, peer={len(peer_scopes)}")
    print(f"  client cases missing from case_scopes: {len(all_case_ids - cases_with_scopes)}")
    print(f"  client eligible counts: {dict(eligible_counts)}, with max_spend_usd: {with_cap}")

    with open_sqlite_readonly(paths.sqlite_dbs["ads"]) as conn:
        ad_rows = conn.execute("SELECT ad_id, campaign_id, ad_source, media_path FROM ads").fetchall()
    source_counts = Counter(r["ad_source"] for r in ad_rows)
    ext_counts: Counter[str] = Counter()
    missing_media: list[tuple[str, str, str]] = []
    referenced_files: set[Path] = set()
    carousel_ads = 0
    for r in ad_rows:
        mp_raw = r["media_path"].strip()
        if not mp_raw:
            ext_counts["(none/text)"] += 1
            continue
        media_items = [line.strip() for line in mp_raw.splitlines() if line.strip()]
        if len(media_items) > 1:
            carousel_ads += 1
        for mp in media_items:
            candidate = paths.dataset_dir / mp
            if not candidate.is_file():
                candidate_root = paths.repo_root / mp
                candidate = candidate_root if candidate_root.is_file() else candidate
            if candidate.is_file():
                referenced_files.add(candidate.resolve())
                ext_counts[candidate.suffix.lower()] += 1
            else:
                missing_media.append((r["ad_id"], r["ad_source"], mp))

    disk_media = {p.resolve() for p in paths.media_dir.rglob("*") if p.is_file()}
    unreferenced = sorted(str(p.relative_to(paths.dataset_dir)) for p in (disk_media - referenced_files))
    print(
        f"ads: total={len(ad_rows)}, ad_source={dict(source_counts)}, "
        f"carousel_ads={carousel_ads}, media_refs={dict(ext_counts)}"
    )
    print(f"  sample media_path values: {[r['media_path'] for r in ad_rows if r['media_path']][:4]}")
    print(f"  missing media files ({len(missing_media)}): {missing_media}")
    print(f"  unreferenced disk media ({len(unreferenced)}): {unreferenced[:5]}")

    with open_sqlite_readonly(paths.sqlite_dbs["ad_limits"]) as conn:
        limit_rows = conn.execute(
            "SELECT limit_id, scope_id, ad_id, max_spend_usd, remaining_capacity, effective_on, reported_on, reason FROM ad_limits"
        ).fetchall()
    pair_counts = Counter((r["scope_id"], r["ad_id"]) for r in limit_rows)
    multi_limits = sum(1 for c in pair_counts.values() if c > 1)
    with_spend = sum(1 for r in limit_rows if r["max_spend_usd"] is not None)
    with_cap_rem = sum(1 for r in limit_rows if r["remaining_capacity"] is not None)
    reasons = Counter(r["reason"] for r in limit_rows)
    print(f"ad_limits: total={len(limit_rows)}, multi-limit (scope_id,ad_id) pairs={multi_limits}")
    print(f"  has max_spend_usd={with_spend}, has remaining_capacity={with_cap_rem}")
    print(f"  top reasons: {reasons.most_common(5)}")
    return scope_to_case


def audit_delivery_and_reports(
    paths: DatasetPaths,
    scope_to_case: dict[str, str | None],
    case_as_of: dict[str, str],
) -> dict[str, str | None]:
    """Audit delivery_report, outcome_reports, and secondary_reports cutoff/snapshot behavior."""
    _print_section("5. Delivery, Outcome & Secondary Reports Audit")
    delivery_to_case: dict[str, str | None] = {}

    with open_sqlite_readonly(paths.sqlite_dbs["delivery_report"]) as conn:
        del_rows = conn.execute(
            "SELECT delivery_id, scope_id, delivery_date, impressions, clicks, spend_usd, ad_id FROM delivery_report"
        ).fetchall()
    post_cutoff_del = 0
    peer_del = 0
    zero_spend_del = 0
    for r in del_rows:
        cid = scope_to_case.get(r["scope_id"])
        delivery_to_case[r["delivery_id"]] = cid
        if cid is None:
            peer_del += 1
        elif r["delivery_date"] > case_as_of[cid]:
            post_cutoff_del += 1
        if r["spend_usd"] == 0:
            zero_spend_del += 1
    print(
        f"delivery_report: total={len(del_rows)}, peer={peer_del}, "
        f"post_as_of_client={post_cutoff_del}, zero_spend={zero_spend_del}"
    )

    with open_sqlite_readonly(paths.sqlite_dbs["outcome_reports"]) as conn:
        out_rows = conn.execute(
            "SELECT report_id, delivery_id, event, stage, count, reported_on, settles_on, measurement_definition FROM outcome_reports"
        ).fetchall()
    out_snapshots: dict[tuple[str, str], list[Any]] = defaultdict(list)
    out_null_count = 0
    out_with_settles = 0
    out_post_cutoff = 0
    out_events: Counter[str] = Counter()
    out_stages: Counter[str] = Counter()
    meas_defs: set[str] = set()
    for r in out_rows:
        out_snapshots[(r["delivery_id"], r["event"])].append(r)
        out_events[r["event"]] += 1
        out_stages[r["stage"]] += 1
        if r["count"] is None:
            out_null_count += 1
        if r["settles_on"] is not None:
            out_with_settles += 1
        if r["measurement_definition"]:
            meas_defs.add(r["measurement_definition"])
        cid = delivery_to_case.get(r["delivery_id"])
        if cid is not None and r["reported_on"] > case_as_of[cid]:
            out_post_cutoff += 1
    multi_out = sum(1 for v in out_snapshots.values() if len(v) > 1)
    print(
        f"outcome_reports: total={len(out_rows)}, stages={dict(out_stages)}, "
        f"distinct_events={len(out_events)}, distinct_meas_defs={len(meas_defs)}"
    )
    print(
        f"  count IS NULL={out_null_count}, settles_on IS NOT NULL={out_with_settles}, "
        f"multi_snapshot_keys={multi_out}, post_as_of_client={out_post_cutoff}"
    )

    with open_sqlite_readonly(paths.sqlite_dbs["secondary_reports"]) as conn:
        sec_rows = conn.execute(
            "SELECT report_id, delivery_id, metric, numerator, denominator, window_days, reported_on, settles_on FROM secondary_reports"
        ).fetchall()
    sec_snapshots: dict[tuple[str, str], list[Any]] = defaultdict(list)
    sec_null_num = 0
    sec_zero_denom = 0
    sec_post_cutoff = 0
    sec_metrics: Counter[str] = Counter()
    for r in sec_rows:
        sec_snapshots[(r["delivery_id"], r["metric"])].append(r)
        sec_metrics[r["metric"]] += 1
        if r["numerator"] is None:
            sec_null_num += 1
        if r["denominator"] == 0:
            sec_zero_denom += 1
        cid = delivery_to_case.get(r["delivery_id"])
        if cid is not None and r["reported_on"] > case_as_of[cid]:
            sec_post_cutoff += 1
    multi_sec = sum(1 for v in sec_snapshots.values() if len(v) > 1)
    print(f"secondary_reports: total={len(sec_rows)}, metrics={dict(sec_metrics)}")
    print(
        f"  numerator IS NULL={sec_null_num}, denominator=0={sec_zero_denom}, "
        f"multi_snapshot_keys={multi_sec}, post_as_of_client={sec_post_cutoff}"
    )
    return delivery_to_case


def audit_ab_tests_and_video(
    paths: DatasetPaths,
    scope_to_case: dict[str, str | None],
    delivery_to_case: dict[str, str | None],
    case_as_of: dict[str, str],
) -> None:
    """Audit ab_tests and video_segment_metrics."""
    _print_section("6. A/B Tests & Video Segment Metrics Audit")
    with open_sqlite_readonly(paths.sqlite_dbs["ab_tests"]) as conn:
        ab_rows = conn.execute(
            "SELECT comparison_id, arm_id, delivery_id, assignment_method, changed_element, held_fixed, reported_on FROM ab_tests"
        ).fetchall()
    tests: dict[str, list[Any]] = defaultdict(list)
    arm_deliv_counts: Counter[tuple[str, str]] = Counter()
    ab_post_cutoff = 0
    methods: Counter[str] = Counter()
    for r in ab_rows:
        tests[r["comparison_id"]].append(r)
        arm_deliv_counts[(r["comparison_id"], r["arm_id"])] += 1
        methods[r["assignment_method"]] += 1
        cid = delivery_to_case.get(r["delivery_id"])
        if cid is not None and r["reported_on"] > case_as_of[cid]:
            ab_post_cutoff += 1
    multi_deliv_arms = sum(1 for c in arm_deliv_counts.values() if c > 1)
    distinct_methods = len(methods)
    multi_arm_samples = [
        r["assignment_method"]
        for r in ab_rows
        if arm_deliv_counts[(r["comparison_id"], r["arm_id"])] > 1
    ]
    print(
        f"ab_tests: rows={len(ab_rows)}, distinct_comparisons={len(tests)}, "
        f"multi_delivery_arms={multi_deliv_arms}, post_as_of_client={ab_post_cutoff}"
    )
    print(f"  distinct assignment_method strings: {distinct_methods}")
    print(f"  sample multi-delivery arm notes (first 3): {multi_arm_samples[:3]}")

    with open_sqlite_readonly(paths.sqlite_dbs["ad_limits"]) as conn:
        limit_rows = conn.execute(
            "SELECT scope_id, effective_on, reported_on FROM ad_limits"
        ).fetchall()
    lim_post_rep = sum(
        1
        for r in limit_rows
        if (cid := scope_to_case.get(r["scope_id"])) is not None
        and r["reported_on"] > case_as_of[cid]
    )
    lim_post_eff = sum(
        1
        for r in limit_rows
        if (cid := scope_to_case.get(r["scope_id"])) is not None
        and r["effective_on"] > case_as_of[cid]
    )
    print(f"ad_limits post_as_of: reported_on>as_of={lim_post_rep}, effective_on>as_of={lim_post_eff}")

    with open_sqlite_readonly(paths.sqlite_dbs["video_segment_metrics"]) as conn:
        vid_rows = conn.execute(
            "SELECT segment_report_id, delivery_id, segment_start_ms, segment_end_ms, cta_clicks, reported_on FROM video_segment_metrics"
        ).fetchall()
    vid_null_cta = sum(1 for r in vid_rows if r["cta_clicks"] is None)
    vid_post_cutoff = sum(
        1
        for r in vid_rows
        if (cid := delivery_to_case.get(r["delivery_id"])) is not None
        and r["reported_on"] > case_as_of[cid]
    )
    distinct_vid_delivs = len({r["delivery_id"] for r in vid_rows})
    print(
        f"video_segment_metrics: rows={len(vid_rows)}, distinct_deliveries={distinct_vid_delivs}, "
        f"null_cta_clicks={vid_null_cta}, post_as_of_client={vid_post_cutoff}"
    )


def audit_sample_outputs(paths: DatasetPaths, sample_rows: list[dict[str, str]]) -> None:
    """Audit schema, JSON keys, status values, and budget math on sample_output.csv."""
    _print_section("7. Sample Output Contract Audit")
    tpl_hdr, _ = read_csv_rows(paths.output_template_csv)
    out_hdr, out_rows = read_csv_rows(paths.sample_output_csv)
    print(f"Header matches dataset/output.csv: {tpl_hdr == out_hdr}")
    print(f"Sample output rows: {len(out_rows)}")

    budget_by_case = {r["case_id"]: float(r["budget_usd"]) for r in sample_rows}
    json_cols = [c for c in out_hdr if c.endswith("_json")]
    keys_by_col: dict[str, set[str]] = defaultdict(set)
    primary_statuses: Counter[str] = Counter()
    secondary_statuses: Counter[str] = Counter()
    meets_limit_vals: Counter[str] = Counter()
    source_prefixes: Counter[str] = Counter()
    source_examples: dict[str, str] = {}
    reconciled = 0

    for row in out_rows:
        cid = row["case_id"]
        allocs = json.loads(row["allocations_json"])
        unalloc = float(row["unallocated_budget_usd"])
        total_alloc = sum(float(item["allocation_usd"]) for item in allocs)
        if abs((total_alloc + unalloc) - budget_by_case[cid]) < 1e-6:
            reconciled += 1

        for col in json_cols:
            parsed = json.loads(row[col])
            assert isinstance(parsed, list), f"{cid} {col} is not a JSON array"
            for obj in parsed:
                keys_by_col[col].update(obj.keys())

        for dm in json.loads(row["decision_metrics_json"]):
            if "primary" in dm:
                primary_statuses[str(dm["primary"].get("status"))] += 1
            if "secondary" in dm:
                secondary_statuses[str(dm["secondary"].get("status"))] += 1
                meets_limit_vals[repr(dm["secondary"].get("meets_limit"))] += 1

        for ref in json.loads(row["evidence_refs_json"]):
            sid = str(ref.get("source_id", ""))
            prefix = sid.split("_", 1)[0] if "_" in sid else sid
            source_prefixes[prefix] += 1
            source_examples.setdefault(prefix, sid)

    print(f"Budget reconciled (alloc + unalloc == budget_usd): {reconciled}/{len(out_rows)}")
    for col in json_cols:
        print(f"  {col} keys: {sorted(keys_by_col[col])}")
    print(f"  primary.status counts: {dict(primary_statuses)}")
    print(f"  secondary.status counts: {dict(secondary_statuses)}")
    print(f"  secondary.meets_limit values: {dict(meets_limit_vals)}")
    print(f"  evidence source_id prefixes: {dict(source_prefixes)}")
    print(f"  evidence source_id examples: {source_examples}")


def main() -> None:
    """Run all read-only dataset and sample audits."""
    paths = get_dataset_paths()
    csv_info = audit_csv_requests(paths)
    audit_campaign_briefs(paths, csv_info["all_campaigns"])
    audit_sqlite_schemas(paths)
    scope_to_case = audit_scopes_ads_and_limits(paths, csv_info["all_case_ids"])
    delivery_to_case = audit_delivery_and_reports(
        paths, scope_to_case, csv_info["case_as_of"]
    )
    audit_ab_tests_and_video(
        paths, scope_to_case, delivery_to_case, csv_info["case_as_of"]
    )
    audit_sample_outputs(paths, csv_info["sample_rows"])


if __name__ == "__main__":
    main()
