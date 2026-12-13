"""Strict as_of-filtered SQLite, campaign brief, and metric retrieval tools."""

from __future__ import annotations

import math
import re
from collections import defaultdict
from dataclasses import dataclass
from decimal import Decimal
from functools import lru_cache
from typing import Any

from dataset_paths import DatasetPaths, get_dataset_paths, open_sqlite_readonly, read_csv_rows
from math_tools import (
    compute_effective_spend_cap,
    compute_primary_metric,
    compute_secondary_metric,
    to_decimal,
)


def wrap_untrusted_text(text: str | None, source_label: str = "") -> str:
    """Wrap raw data strings in explicit delimiters to mitigate prompt injection."""
    cleaned = (text or "").strip()
    if not cleaned:
        return ""
    if source_label:
        return f'<data src="{source_label}">{cleaned}</data>'
    return f"<data>{cleaned}</data>"


def _summarize_media_kind(media_files: list[str]) -> str:
    if not media_files:
        return "none"
    if len(media_files) > 1:
        return f"carousel_jpg({len(media_files)})"
    path = media_files[0].lower()
    if path.endswith(".mp4"):
        return "video_mp4"
    if path.endswith(".jpg") or path.endswith(".jpeg"):
        return "image_jpg"
    return "media"


def format_ms_range(start_ms: int, end_ms: int) -> str:
    """Format millisecond bounds as mm:ss-mm:ss."""
    def _fmt(ms: int) -> str:
        total_sec = ms // 1000
        return f"{total_sec // 60:02d}:{total_sec % 60:02d}"

    return f"{_fmt(start_ms)}–{_fmt(end_ms)}"


@dataclass(frozen=True)
class EvidenceBundle:
    """Full deterministic evidence and citation registry for one case_id."""

    case_id: str
    request: dict[str, Any]
    brief_text: str
    eligible_scope_ids: frozenset[str]
    ineligible_scope_ids: frozenset[str]
    campaign_ad_ids: frozenset[str]
    peer_ad_ids: frozenset[str]
    scope_max_spend: dict[str, float | None]
    active_ad_limits: dict[tuple[str, str], dict[str, Any]]
    scheduled_future_limits: list[dict[str, Any]]
    deliveries: list[dict[str, Any]]
    ad_scope_metrics: dict[tuple[str, str], dict[str, Any]]
    ab_tests: list[dict[str, Any]]
    video_segments: list[dict[str, Any]]
    peer_benchmarks: list[dict[str, Any]]
    valid_source_ids: frozenset[str]
    compact_payload: dict[str, Any]


@lru_cache(maxsize=4)
def _load_all_requests_cached(repo_root_str: str) -> dict[str, dict[str, str]]:
    from pathlib import Path

    paths = get_dataset_paths(Path(repo_root_str))
    by_id: dict[str, dict[str, str]] = {}
    for csv_path in (paths.marketing_requests_csv, paths.sample_marketing_requests_csv):
        _, rows = read_csv_rows(csv_path)
        for row in rows:
            by_id[row["case_id"]] = row
    return by_id


@lru_cache(maxsize=4)
def _load_briefs_cached(repo_root_str: str) -> dict[str, tuple[str, str]]:
    from pathlib import Path

    paths = get_dataset_paths(Path(repo_root_str))
    briefs: dict[str, tuple[str, str]] = {}
    for md_path in sorted(paths.campaign_briefs_dir.glob("*.md")):
        text = md_path.read_text(encoding="utf-8")
        match = re.search(r"\b(campaign_\d+)\b", text)
        if match:
            briefs[match.group(1)] = (md_path.name, text.strip())
    return briefs


def _parse_optional_float(val: str) -> float | None:
    stripped = (val or "").strip()
    return float(stripped) if stripped != "" else None


def _extract_signed_contribution_terms(
    question: str,
    active_limits: dict[tuple[str, str], dict[str, Any]],
) -> tuple[dict[tuple[str, str], float], dict[str, float]]:
    """Extract explicit per-unit signed contribution USD terms from limits and question text."""
    by_pair: dict[tuple[str, str], float] = {}
    for (sid, aid), lim in active_limits.items():
        reason = lim.get("reason") or ""
        m = re.search(
            r"contribution\s+is\s+\$([0-9]+(?:\.[0-9]+)?)\s+per\s+qualifying",
            reason,
            flags=re.IGNORECASE,
        )
        if m:
            by_pair[(sid, aid)] = float(m.group(1))

    by_ad: dict[str, float] = {}
    if "contribution" in question.lower():
        for amt_str, aid in re.findall(
            r"\$([0-9]+(?:\.[0-9]+)?)\s*(?:per\s+qualifying\s+(?:unit|order)\s+)?for\s+(ad_\d+)\b",
            question,
            flags=re.IGNORECASE,
        ):
            by_ad[aid] = float(amt_str)
    return by_pair, by_ad


def _load_case_scopes(
    paths: DatasetPaths, case_id: str
) -> tuple[list[dict[str, Any]], frozenset[str], frozenset[str], dict[str, float | None]]:
    with open_sqlite_readonly(paths.sqlite_dbs["case_scopes"]) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM case_scopes WHERE case_id = ? ORDER BY scope_id",
                (case_id,),
            ).fetchall()
        ]
    eligible = frozenset(r["scope_id"] for r in rows if r["eligible"] == 1)
    ineligible = frozenset(r["scope_id"] for r in rows if r["eligible"] == 0)
    max_spend = {r["scope_id"]: r["max_spend_usd"] for r in rows}
    return rows, eligible, ineligible, max_spend


def _load_campaign_ads(
    paths: DatasetPaths, campaign_id: str
) -> tuple[dict[str, dict[str, Any]], frozenset[str], frozenset[str]]:
    with open_sqlite_readonly(paths.sqlite_dbs["ads"]) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                "SELECT * FROM ads WHERE campaign_id = ? ORDER BY ad_id",
                (campaign_id,),
            ).fetchall()
        ]
    ads_by_id: dict[str, dict[str, Any]] = {}
    for r in rows:
        r["media_files"] = [
            line.strip() for line in (r["media_path"] or "").splitlines() if line.strip()
        ]
        ads_by_id[r["ad_id"]] = r
    campaign_ids = frozenset(
        aid for aid, ad in ads_by_id.items() if ad["ad_source"] == "campaign"
    )
    peer_ids = frozenset(
        aid for aid, ad in ads_by_id.items() if ad["ad_source"] == "peer"
    )
    return ads_by_id, campaign_ids, peer_ids


def _load_ad_limits(
    paths: DatasetPaths, scope_ids: list[str], as_of: str
) -> tuple[dict[tuple[str, str], dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    if not scope_ids:
        return {}, [], []
    placeholders = ",".join("?" for _ in scope_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["ad_limits"]) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM ad_limits
                WHERE scope_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY effective_on DESC, reported_on DESC, limit_id DESC
                """,
                (*scope_ids, as_of),
            ).fetchall()
        ]
    active_by_pair: dict[tuple[str, str], dict[str, Any]] = {}
    future_limits: list[dict[str, Any]] = []
    for row in rows:
        if row["effective_on"] <= as_of:
            key = (row["scope_id"], row["ad_id"])
            if key not in active_by_pair:
                active_by_pair[key] = row
        else:
            future_limits.append(row)
    return active_by_pair, future_limits, rows


def _load_deliveries(
    paths: DatasetPaths, scope_ids: list[str], as_of: str
) -> list[dict[str, Any]]:
    if not scope_ids:
        return []
    placeholders = ",".join("?" for _ in scope_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["delivery_report"]) as conn:
        return [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE scope_id IN ({placeholders}) AND delivery_date <= ?
                ORDER BY delivery_date, delivery_id
                """,
                (*scope_ids, as_of),
            ).fetchall()
        ]


def _load_latest_outcomes(
    paths: DatasetPaths, delivery_ids: list[str], as_of: str
) -> dict[str, dict[str, dict[str, Any]]]:
    if not delivery_ids:
        return {}
    placeholders = ",".join("?" for _ in delivery_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["outcome_reports"]) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM outcome_reports
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        ]
    latest: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        did = row["delivery_id"]
        ev = row["event"]
        if ev not in latest[did]:
            is_settled = row["count"] is not None and (
                row["settles_on"] is None or row["settles_on"] <= as_of
            )
            row["status"] = "confirmed" if is_settled else "pending"
            latest[did][ev] = row
    return dict(latest)


def _load_latest_secondary(
    paths: DatasetPaths, delivery_ids: list[str], as_of: str
) -> dict[str, dict[str, dict[str, Any]]]:
    if not delivery_ids:
        return {}
    placeholders = ",".join("?" for _ in delivery_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["secondary_reports"]) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM secondary_reports
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY reported_on DESC, report_id DESC
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        ]
    latest: dict[str, dict[str, dict[str, Any]]] = defaultdict(dict)
    for row in rows:
        did = row["delivery_id"]
        metric = row["metric"]
        if metric not in latest[did]:
            is_settled = row["numerator"] is not None and (
                row["settles_on"] is None or row["settles_on"] <= as_of
            )
            row["status"] = (
                "confirmed"
                if (is_settled and row["denominator"] and row["denominator"] > 0)
                else ("pending" if not is_settled else "unavailable")
            )
            latest[did][metric] = row
    return dict(latest)


def _load_ab_tests(
    paths: DatasetPaths, delivery_ids: list[str], as_of: str
) -> list[dict[str, Any]]:
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["ab_tests"]) as conn:
        cmp_ids = [
            r["comparison_id"]
            for r in conn.execute(
                f"""
                SELECT DISTINCT comparison_id FROM ab_tests
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY comparison_id
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        ]
        if not cmp_ids:
            return []
        c_ph = ",".join("?" for _ in cmp_ids)
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM ab_tests
                WHERE comparison_id IN ({c_ph}) AND reported_on <= ?
                ORDER BY comparison_id, arm_id, delivery_id
                """,
                (*cmp_ids, as_of),
            ).fetchall()
        ]
    return rows


def _load_video_segments(
    paths: DatasetPaths, delivery_ids: list[str], as_of: str
) -> list[dict[str, Any]]:
    if not delivery_ids:
        return []
    placeholders = ",".join("?" for _ in delivery_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["video_segment_metrics"]) as conn:
        rows = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM video_segment_metrics
                WHERE delivery_id IN ({placeholders}) AND reported_on <= ?
                ORDER BY delivery_id, segment_start_ms
                """,
                (*delivery_ids, as_of),
            ).fetchall()
        ]
    for r in rows:
        r["timestamp_range"] = format_ms_range(
            int(r["segment_start_ms"]), int(r["segment_end_ms"])
        )
    return rows


def _load_peer_benchmarks(
    paths: DatasetPaths,
    peer_ads: dict[str, dict[str, Any]],
    as_of: str,
    success_event: str,
    secondary_metric: str,
    objective: str,
    secondary_operator: str,
    secondary_limit_pct: float,
    outcome_value_usd: float | None,
    incentive_cost_usd: float | None,
) -> tuple[list[dict[str, Any]], set[str]]:
    if not peer_ads:
        return [], set()
    peer_ids = sorted(peer_ads)
    ph = ",".join("?" for _ in peer_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["delivery_report"]) as conn:
        dels = [
            dict(r)
            for r in conn.execute(
                f"""
                SELECT * FROM delivery_report
                WHERE ad_id IN ({ph}) AND delivery_date <= ?
                ORDER BY delivery_date, delivery_id
                """,
                (*peer_ids, as_of),
            ).fetchall()
        ]
    if not dels:
        return [], set()

    sc_ids = sorted({d["scope_id"] for d in dels})
    sc_ph = ",".join("?" for _ in sc_ids)
    with open_sqlite_readonly(paths.sqlite_dbs["case_scopes"]) as conn:
        scopes_by_id = {
            r["scope_id"]: dict(r)
            for r in conn.execute(
                f"SELECT * FROM case_scopes WHERE scope_id IN ({sc_ph})", sc_ids
            ).fetchall()
        }

    del_ids = [d["delivery_id"] for d in dels]
    outcomes = _load_latest_outcomes(paths, del_ids, as_of)
    secs = _load_latest_secondary(paths, del_ids, as_of)
    vids = _load_video_segments(paths, del_ids, as_of)
    vids_by_del: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for v in vids:
        vids_by_del[v["delivery_id"]].append(v)

    valid_ids: set[str] = set()
    benchmarks: list[dict[str, Any]] = []
    for d in dels:
        did = d["delivery_id"]
        aid = d["ad_id"]
        sid = d["scope_id"]
        valid_ids.update((did, aid, sid))
        sc = scopes_by_id.get(sid, {})
        ad = peer_ads[aid]
        out_map = outcomes.get(did, {})
        sec_map = secs.get(did, {})
        for r in out_map.values():
            valid_ids.add(r["report_id"])
        for r in sec_map.values():
            valid_ids.add(r["report_id"])
        for v in vids_by_del.get(did, []):
            valid_ids.add(v["segment_report_id"])

        matched_out = out_map.get(success_event)
        matched_sec = sec_map.get(secondary_metric)
        pri = compute_primary_metric(
            objective=objective,
            spend_usd=float(d["spend_usd"]),
            qualifying_outcomes=matched_out["count"] if matched_out else None,
            status_hint=matched_out["status"] if matched_out else "unavailable",
            outcome_value_usd=outcome_value_usd,
            incentive_cost_usd=incentive_cost_usd,
        )
        sec = compute_secondary_metric(
            metric_name=secondary_metric,
            numerator=matched_sec["numerator"] if matched_sec else None,
            denominator=matched_sec["denominator"] if matched_sec else None,
            operator=secondary_operator,
            limit_pct=secondary_limit_pct,
            status_hint=matched_sec["status"] if matched_sec else "unavailable",
        )
        bm_entry: dict[str, Any] = {
            "non_allocatable": True,
            "ad_id": aid,
            "brand": ad["brand"],
            "scope_id": sid,
            "market": f"{sc.get('country', '')}/{sc.get('region') or ''}",
            "audience": sc.get("audience"),
            "channel": sc.get("channel"),
            "delivery_id": did,
            "date": d["delivery_date"],
            "spend": d["spend_usd"],
            "impr": d["impressions"],
            "clicks": d["clicks"],
            "primary": pri,
            "secondary": sec,
        }
        if matched_out:
            bm_entry["outcome_report_id"] = matched_out["report_id"]
        if matched_sec:
            bm_entry["secondary_report_id"] = matched_sec["report_id"]
        if vids_by_del.get(did):
            bm_entry["video_segments"] = [
                {
                    "id": v["segment_report_id"],
                    "range": v["timestamp_range"],
                    "start": v["playbacks_at_start"],
                    "end": v["playbacks_at_end"],
                    "cta_clicks": v["cta_clicks"],
                }
                for v in vids_by_del[did]
            ]
        benchmarks.append(bm_entry)
    return benchmarks, valid_ids


def _aggregate_ad_scope_metrics(
    deliveries: list[dict[str, Any]],
    outcomes_by_del: dict[str, dict[str, dict[str, Any]]],
    secondary_by_del: dict[str, dict[str, dict[str, Any]]],
    request: dict[str, Any],
) -> dict[tuple[str, str], dict[str, Any]]:
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for d in deliveries:
        grouped[(d["ad_id"], d["scope_id"])].append(d)

    success_event = request["success_event"]
    sec_metric = request["secondary_metric"]
    objective = request["objective"]
    sec_op = request["secondary_operator"]
    sec_limit = float(request["secondary_limit_pct"])
    out_val = request["outcome_value_usd"]
    inc_cost = request["incentive_cost_usd"]

    metrics_map: dict[tuple[str, str], dict[str, Any]] = {}
    for (aid, sid), del_list in sorted(grouped.items()):
        total_spend = round(sum(float(d["spend_usd"]) for d in del_list), 2)
        total_impr = sum(int(d["impressions"]) for d in del_list)
        total_clicks = sum(int(d["clicks"]) for d in del_list)

        out_counts: list[int] = []
        out_statuses: list[str] = []
        out_report_ids: list[str] = []
        out_defs: list[str] = []
        out_settles: list[str] = []

        sec_nums: list[int] = []
        sec_dens: list[int] = []
        sec_statuses: list[str] = []
        sec_report_ids: list[str] = []
        sec_settles: list[str] = []

        for d in del_list:
            did = d["delivery_id"]
            o_row = outcomes_by_del.get(did, {}).get(success_event)
            if o_row is None:
                out_statuses.append("unavailable")
            else:
                out_report_ids.append(o_row["report_id"])
                out_statuses.append(o_row["status"])
                if o_row["count"] is not None:
                    out_counts.append(int(o_row["count"]))
                if o_row.get("measurement_definition"):
                    out_defs.append(o_row["measurement_definition"])
                if o_row.get("settles_on"):
                    out_settles.append(o_row["settles_on"])

            s_row = secondary_by_del.get(did, {}).get(sec_metric)
            if s_row is None:
                sec_statuses.append("unavailable")
            else:
                sec_report_ids.append(s_row["report_id"])
                sec_statuses.append(s_row["status"])
                if s_row["numerator"] is not None and s_row["denominator"] is not None:
                    sec_nums.append(int(s_row["numerator"]))
                    sec_dens.append(int(s_row["denominator"]))
                if s_row.get("settles_on"):
                    sec_settles.append(s_row["settles_on"])

        all_out_confirmed = bool(del_list) and all(s == "confirmed" for s in out_statuses)
        pri_status = (
            "confirmed"
            if all_out_confirmed
            else ("pending" if "pending" in out_statuses else "unavailable")
        )
        qual_outcomes = sum(out_counts) if all_out_confirmed else None
        primary = compute_primary_metric(
            objective=objective,
            spend_usd=total_spend,
            qualifying_outcomes=qual_outcomes,
            status_hint=pri_status,
            outcome_value_usd=out_val,
            incentive_cost_usd=inc_cost,
        )

        all_sec_confirmed = bool(del_list) and all(s == "confirmed" for s in sec_statuses)
        sec_status = (
            "confirmed"
            if all_sec_confirmed
            else ("pending" if "pending" in sec_statuses else "unavailable")
        )
        sec_num = sum(sec_nums) if all_sec_confirmed else None
        sec_den = sum(sec_dens) if all_sec_confirmed else None
        secondary = compute_secondary_metric(
            metric_name=sec_metric,
            numerator=sec_num,
            denominator=sec_den,
            operator=sec_op,
            limit_pct=sec_limit,
            status_hint=sec_status,
        )

        metrics_map[(aid, sid)] = {
            "ad_variant_id": aid,
            "scope_id": sid,
            "delivery_ids": [d["delivery_id"] for d in del_list],
            "spend_usd": total_spend,
            "impressions": total_impr,
            "clicks": total_clicks,
            "qualifying_outcomes": qual_outcomes,
            "primary": primary,
            "secondary": secondary,
            "secondary_numerator": sec_num,
            "secondary_denominator": sec_den,
            "outcome_report_ids": out_report_ids,
            "secondary_report_ids": sec_report_ids,
            "measurement_definitions": sorted(set(out_defs)),
            "outcome_settles_on": sorted(set(out_settles)),
            "secondary_settles_on": sorted(set(sec_settles)),
        }
    return metrics_map


def _format_ab_tests_summary(
    ab_rows: list[dict[str, Any]],
    deliveries_by_id: dict[str, dict[str, Any]],
    outcomes_by_del: dict[str, dict[str, dict[str, Any]]],
    secondary_by_del: dict[str, dict[str, dict[str, Any]]],
    request: dict[str, Any],
) -> list[dict[str, Any]]:
    by_cmp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in ab_rows:
        by_cmp[row["comparison_id"]].append(row)

    results: list[dict[str, Any]] = []
    for cmp_id, rows in sorted(by_cmp.items()):
        by_arm: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in rows:
            by_arm[r["arm_id"]].append(r)

        arms_payload: list[dict[str, Any]] = []
        for arm_id, arm_rows in sorted(by_arm.items()):
            del_details: list[dict[str, Any]] = []
            for ar in arm_rows:
                did = ar["delivery_id"]
                d = deliveries_by_id.get(did, {})
                o_row = outcomes_by_del.get(did, {}).get(request["success_event"])
                s_row = secondary_by_del.get(did, {}).get(request["secondary_metric"])
                del_details.append(
                    {
                        "delivery_id": did,
                        "ad_id": d.get("ad_id"),
                        "scope_id": d.get("scope_id"),
                        "delivery_date": d.get("delivery_date"),
                        "spend_usd": d.get("spend_usd"),
                        "outcome_count": o_row["count"] if o_row else None,
                        "outcome_status": o_row["status"] if o_row else "unavailable",
                        "outcome_report_id": o_row["report_id"] if o_row else None,
                        "secondary_numerator": s_row["numerator"] if s_row else None,
                        "secondary_denominator": s_row["denominator"] if s_row else None,
                        "secondary_status": s_row["status"] if s_row else "unavailable",
                        "secondary_report_id": s_row["report_id"] if s_row else None,
                        "assignment_method": wrap_untrusted_text(
                            ar["assignment_method"], f"{cmp_id}_{arm_id}_{did}"
                        ),
                    }
                )
            arms_payload.append(
                {
                    "arm_id": arm_id,
                    "changed_element": wrap_untrusted_text(
                        arm_rows[0]["changed_element"], f"{cmp_id}_{arm_id}_changed"
                    ),
                    "held_fixed": wrap_untrusted_text(
                        arm_rows[0]["held_fixed"], f"{cmp_id}_{arm_id}_fixed"
                    ),
                    "deliveries": del_details,
                }
            )
        results.append(
            {
                "comparison_id": cmp_id,
                "reported_on": max(r["reported_on"] for r in rows),
                "arms": arms_payload,
            }
        )
    return results


def build_case_evidence(
    case_id: str, paths: DatasetPaths | None = None
) -> EvidenceBundle:
    """Retrieve and assemble strictly cutoff-filtered evidence for one case_id."""
    ds_paths = paths or get_dataset_paths()
    requests_by_id = _load_all_requests_cached(str(ds_paths.repo_root))
    if case_id not in requests_by_id:
        raise KeyError(f"Unknown case_id: {case_id}")

    raw_req = requests_by_id[case_id]
    as_of = raw_req["as_of"]
    request = {
        "case_id": case_id,
        "campaign_id": raw_req["campaign_id"],
        "question": raw_req["question"],
        "as_of": as_of,
        "decision_deadline": raw_req["decision_deadline"],
        "budget_usd": float(raw_req["budget_usd"]),
        "objective": raw_req["objective"],
        "success_event": raw_req["success_event"],
        "outcome_value_usd": _parse_optional_float(raw_req["outcome_value_usd"]),
        "incentive_cost_usd": _parse_optional_float(raw_req["incentive_cost_usd"]),
        "secondary_metric": raw_req["secondary_metric"],
        "secondary_operator": raw_req["secondary_operator"],
        "secondary_limit_pct": float(raw_req["secondary_limit_pct"]),
    }

    briefs = _load_briefs_cached(str(ds_paths.repo_root))
    _, brief_text = briefs.get(request["campaign_id"], ("", ""))

    scopes, eligible_ids, ineligible_ids, scope_max_spend = _load_case_scopes(
        ds_paths, case_id
    )
    all_scope_ids = [s["scope_id"] for s in scopes]

    ads_by_id, campaign_ad_ids, peer_ad_ids = _load_campaign_ads(
        ds_paths, request["campaign_id"]
    )
    active_limits, future_limits, all_visible_limits = _load_ad_limits(
        ds_paths, all_scope_ids, as_of
    )
    deliveries = _load_deliveries(ds_paths, all_scope_ids, as_of)
    del_ids = [d["delivery_id"] for d in deliveries]
    deliveries_by_id = {d["delivery_id"]: d for d in deliveries}

    outcomes_by_del = _load_latest_outcomes(ds_paths, del_ids, as_of)
    secondary_by_del = _load_latest_secondary(ds_paths, del_ids, as_of)
    ab_rows = _load_ab_tests(ds_paths, del_ids, as_of)
    video_segments = _load_video_segments(ds_paths, del_ids, as_of)

    ad_scope_metrics = _aggregate_ad_scope_metrics(
        deliveries, outcomes_by_del, secondary_by_del, request
    )
    ab_tests = _format_ab_tests_summary(
        ab_rows, deliveries_by_id, outcomes_by_del, secondary_by_del, request
    )

    peer_ads_only = {aid: ads_by_id[aid] for aid in peer_ad_ids}
    peer_benchmarks, peer_valid_ids = _load_peer_benchmarks(
        ds_paths,
        peer_ads_only,
        as_of,
        request["success_event"],
        request["secondary_metric"],
        request["objective"],
        request["secondary_operator"],
        request["secondary_limit_pct"],
        request["outcome_value_usd"],
        request["incentive_cost_usd"],
    )

    valid_ids: set[str] = {case_id, request["campaign_id"]}
    valid_ids.update(all_scope_ids)
    valid_ids.update(ads_by_id.keys())
    valid_ids.update(del_ids)
    valid_ids.update(r["limit_id"] for r in all_visible_limits)
    valid_ids.update(r["comparison_id"] for r in ab_rows)
    valid_ids.update(r["segment_report_id"] for r in video_segments)
    for ev_map in outcomes_by_del.values():
        valid_ids.update(r["report_id"] for r in ev_map.values())
    for sec_map in secondary_by_del.values():
        valid_ids.update(r["report_id"] for r in sec_map.values())
    valid_ids.update(peer_valid_ids)

    defn_to_id: dict[str, str] = {}
    compact_deliveries = []
    for d in deliveries:
        did = d["delivery_id"]
        o_map = outcomes_by_del.get(did, {})
        s_map = secondary_by_del.get(did, {})
        out_compact: dict[str, Any] = {}
        for ev, r in o_map.items():
            o_item: dict[str, Any] = {
                "id": r["report_id"],
                "stage": r["stage"],
                "count": r["count"],
                "status": r["status"],
            }
            if r.get("settles_on"):
                o_item["settles_on"] = r["settles_on"]
            raw_def = (r.get("measurement_definition") or "").strip()
            if raw_def:
                if raw_def not in defn_to_id:
                    defn_to_id[raw_def] = f"D{len(defn_to_id) + 1}"
                o_item["def"] = defn_to_id[raw_def]
            out_compact[ev] = o_item

        sec_compact: dict[str, Any] = {}
        for m, r in s_map.items():
            s_item: dict[str, Any] = {
                "id": r["report_id"],
                "num": r["numerator"],
                "den": r["denominator"],
                "win_d": r["window_days"],
                "status": r["status"],
            }
            if r.get("settles_on"):
                s_item["settles_on"] = r["settles_on"]
            sec_compact[m] = s_item

        compact_deliveries.append(
            {
                "delivery_id": did,
                "ad_id": d["ad_id"],
                "scope_id": d["scope_id"],
                "date": d["delivery_date"],
                "spend": d["spend_usd"],
                "impr": d["impressions"],
                "clicks": d["clicks"],
                "outcomes": out_compact,
                "secondary": sec_compact,
            }
        )

    compact_ads = [
        {
            "ad_id": aid,
            "src": ad["ad_source"],
            "brand": ad["brand"],
            "media_kind": _summarize_media_kind(ad["media_files"]),
            "media_count": len(ad["media_files"]),
            "cta": wrap_untrusted_text(ad["cta"]),
            "copy": wrap_untrusted_text(ad["ad_copy"]),
        }
        for aid, ad in sorted(ads_by_id.items())
    ]

    signed_by_pair, signed_by_ad = _extract_signed_contribution_terms(
        request["question"], active_limits
    )
    inc_cost = float(request["incentive_cost_usd"] or 0.0)
    is_reservation_q = (
        "reservation" in request["question"].lower()
        or "full placement" in request["question"].lower()
        or "project whole qualifying outcomes" in request["question"].lower()
    )

    compact_summary = []
    ineligible_summary = []
    for m in ad_scope_metrics.values():
        aid = m["ad_variant_id"]
        sid = m["scope_id"]
        pri = m["primary"]
        sec = m["secondary"]
        is_elig = sid in eligible_ids
        if not is_elig:
            ineligible_summary.append(
                {
                    "ad_id": aid,
                    "scope_id": sid,
                    "spend": m["spend_usd"],
                    "pri_val": pri["value"],
                    "sec_val": sec["value"],
                    "meets_limit": sec["meets_limit"],
                }
            )
            continue

        sc_cap = scope_max_spend.get(sid)
        lim_row = active_limits.get((sid, aid))
        lim_cap = lim_row.get("max_spend_usd") if lim_row else None
        rem_unit_cap = lim_row.get("remaining_capacity") if lim_row else None
        eff_cap = compute_effective_spend_cap(
            scope_max_spend_usd=sc_cap,
            ad_limit_max_spend_usd=lim_cap,
            remaining_budget_usd=request["budget_usd"],
        )
        if rem_unit_cap is not None and int(rem_unit_cap) == 0:
            eff_cap = 0.0

        net_value_needs_unit = (
            request["objective"] == "net_value"
            and request["outcome_value_usd"] is None
            and m["qualifying_outcomes"] is not None
        )
        block_reason: str | None = None
        if sc_cap is not None and sc_cap <= 0:
            block_reason = "zero_scope_cap"
        elif lim_cap is not None and lim_cap <= 0:
            block_reason = "zero_ad_limit"
        elif rem_unit_cap is not None and int(rem_unit_cap) == 0:
            block_reason = "zero_remaining_capacity"
        elif pri["status"] != "confirmed" and not net_value_needs_unit:
            block_reason = f"primary_{pri['status']}"
        elif sec["status"] != "confirmed":
            block_reason = f"secondary_{sec['status']}"
        elif sec["meets_limit"] is not True:
            block_reason = "failed_secondary_limit"
        elif eff_cap <= 0:
            block_reason = "zero_effective_cap"

        signed_rate = signed_by_pair.get((sid, aid), signed_by_ad.get(aid))
        net_helpers: dict[str, Any] = {}
        qual_cnt = m["qualifying_outcomes"]
        hist_spend = float(m["spend_usd"])
        if request["objective"] == "net_value" or signed_rate is not None:
            if request["outcome_value_usd"] is not None and qual_cnt is not None:
                unit_margin = float(request["outcome_value_usd"]) - inc_cost
                net_helpers["historical_contribution_total_usd"] = round(
                    unit_margin * qual_cnt, 2
                )
                if pri["value"] is not None and hist_spend > 0:
                    net_helpers["net_value_per_dollar_spent"] = round(
                        float(pri["value"]) / hist_spend, 4
                    )
            elif signed_rate is not None:
                net_helpers["signed_contribution_per_unit_usd"] = round(signed_rate, 2)
                if inc_cost > 0:
                    net_helpers["net_contribution_per_unit_after_incentive_usd"] = round(
                        signed_rate - inc_cost, 2
                    )
                if qual_cnt is not None:
                    net_helpers["historical_contribution_total_usd"] = round(
                        signed_rate * qual_cnt, 2
                    )
                    net_helpers["historical_net_contribution_usd"] = round(
                        qual_cnt * (signed_rate - inc_cost) - hist_spend, 2
                    )
                    if eff_cap > 0 and hist_spend > 0:
                        proj_out = int(
                            (to_decimal(eff_cap) * Decimal(int(qual_cnt)))
                            // to_decimal(hist_spend)
                        )
                        net_helpers["projected_whole_outcomes_for_eff_cap"] = proj_out
                        net_helpers["projected_net_value_for_eff_cap_usd"] = round(
                            proj_out * (signed_rate - inc_cost) - eff_cap, 2
                        )

        compact_summary.append(
            {
                "ad_variant_id": aid,
                "scope": {"scope_id": sid},
                "spend_usd": m["spend_usd"],
                "qualifying_outcomes": qual_cnt,
                "primary": pri,
                "secondary": sec,
                "effective_new_spend_cap_usd": eff_cap,
                "fundable": block_reason is None,
                "block_reason": block_reason,
                "out_ids": m["outcome_report_ids"],
                "sec_ids": m["secondary_report_ids"],
                **net_helpers,
            }
        )

    def _rank_key(item: dict[str, Any]) -> tuple[int, float, str, str]:
        fund_rank = 0 if item["fundable"] else 1
        val = item["primary"]["value"]
        if request["objective"] == "cost_per_outcome":
            metric_key = float(val) if val is not None else 1e9
        else:
            if val is not None:
                fallback_val = float(val)
            elif is_reservation_q and "projected_net_value_for_eff_cap_usd" in item:
                fallback_val = float(item["projected_net_value_for_eff_cap_usd"])
            elif "historical_net_contribution_usd" in item:
                fallback_val = float(item["historical_net_contribution_usd"])
            elif "historical_contribution_total_usd" in item:
                fallback_val = float(item["historical_contribution_total_usd"])
            else:
                fallback_val = float(item["qualifying_outcomes"] or 0)
            metric_key = -fallback_val
        return (fund_rank, metric_key, item["scope"]["scope_id"], item["ad_variant_id"])

    compact_summary.sort(key=_rank_key)

    compact_payload: dict[str, Any] = {
        "case_id": case_id,
        "campaign_id": request["campaign_id"],
        "brief": wrap_untrusted_text(brief_text, request["campaign_id"]),
        "request": {
            **{k: v for k, v in request.items() if k not in ("question", "outcome_value_usd", "incentive_cost_usd") or v is not None},
            "question": wrap_untrusted_text(request["question"], case_id),
        },
        "eligible_scopes": [
            {
                "scope_id": s["scope_id"],
                "market": f"{s['country']}/{s['region'] or ''}",
                "audience": s["audience"],
                "channel": s["channel"],
                "device": f"{s['device'] or ''}/{s['os'] or ''}",
                "lang": s["language"],
                "age": s["age_band"],
                "scope_new_allocation_cap_usd": s["max_spend_usd"],
            }
            for s in scopes
            if s["eligible"] == 1
        ],
        "eligible_decision_metrics": compact_summary,
        "ads": compact_ads,
        "deliveries": compact_deliveries,
    }
    if ineligible_summary:
        compact_payload["ineligible_scope_deliveries"] = ineligible_summary
    if ineligible_ids:
        compact_payload["ineligible_scopes"] = [
            {"scope_id": s["scope_id"], "market": f"{s['country']}/{s['region'] or ''}", "channel": s["channel"]}
            for s in scopes
            if s["eligible"] == 0
        ]
    if active_limits:
        compact_payload["active_ad_limits"] = [
            {
                "limit_id": lim["limit_id"],
                "scope_id": lim["scope_id"],
                "ad_id": lim["ad_id"],
                "max_additional_spend_usd": lim["max_spend_usd"],
                **(
                    {
                        "remaining_unit_capacity": lim["remaining_capacity"],
                        "capacity_note": (
                            "0 remaining units blocks spend"
                            if int(lim["remaining_capacity"]) == 0
                            else "unit/order slot count (NOT USD); dollar spend cap is max_additional_spend_usd"
                        ),
                    }
                    if lim["remaining_capacity"] is not None
                    else {}
                ),
                "effective_on": lim["effective_on"],
                "reason": wrap_untrusted_text(lim["reason"], lim["limit_id"]),
            }
            for lim in active_limits.values()
        ]
    if future_limits:
        compact_payload["future_limits_announced"] = [
            {
                "limit_id": lim["limit_id"],
                "scope_id": lim["scope_id"],
                "ad_id": lim["ad_id"],
                "max_spend_usd": lim["max_spend_usd"],
                "effective_on": lim["effective_on"],
                "reason": wrap_untrusted_text(lim["reason"], lim["limit_id"]),
            }
            for lim in future_limits
        ]
    if defn_to_id:
        compact_payload["outcome_definitions"] = {
            did: wrap_untrusted_text(text) for text, did in defn_to_id.items()
        }
    if ab_tests:
        compact_payload["ab_tests"] = ab_tests
    if video_segments:
        compact_payload["video_segments"] = [
            {
                "id": v["segment_report_id"],
                "delivery_id": v["delivery_id"],
                "ad_id": deliveries_by_id[v["delivery_id"]]["ad_id"],
                "range": v["timestamp_range"],
                "start": v["playbacks_at_start"],
                "end": v["playbacks_at_end"],
                "cta_clicks": v["cta_clicks"],
            }
            for v in video_segments
        ]
    if peer_benchmarks:
        compact_payload["peer_benchmarks"] = peer_benchmarks

    return EvidenceBundle(
        case_id=case_id,
        request=request,
        brief_text=brief_text,
        eligible_scope_ids=eligible_ids,
        ineligible_scope_ids=ineligible_ids,
        campaign_ad_ids=campaign_ad_ids,
        peer_ad_ids=peer_ad_ids,
        scope_max_spend=scope_max_spend,
        active_ad_limits=active_limits,
        scheduled_future_limits=future_limits,
        deliveries=deliveries,
        ad_scope_metrics=ad_scope_metrics,
        ab_tests=ab_tests,
        video_segments=video_segments,
        peer_benchmarks=peer_benchmarks,
        valid_source_ids=frozenset(valid_ids),
        compact_payload=compact_payload,
    )


def get_case_evidence(case_id: str) -> dict[str, Any]:
    """Coarse-grained tool returning compact cutoff-filtered evidence for one case."""
    return build_case_evidence(case_id).compact_payload
