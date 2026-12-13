# HackerRank Orchestrate · December 2026 — Campaign Budget & Evaluation Solution

## Architecture Overview

This solution implements a deterministic-first, bounded tool-calling campaign agent (`code/`) paired with a cross-family two-layer evaluator (`code/evaluation/`), built on the Google Gemini Developer API (`google-genai`, Free Tier `$0.0000` spend):

1. **Deterministic Data & Math Layer (`dataset_paths.py`, `evidence_tools.py`, `math_tools.py`)**
   - Loads `dataset/marketing_requests.csv`, 30 campaign briefs (`dataset/campaign_briefs/*.md`), and 8 SQLite databases (`case_scopes`, `ads`, `ad_limits`, `delivery_report`, `outcome_reports`, `secondary_reports`, `ab_tests`, `video_segment_metrics`) in read-only mode.
   - Enforces strict temporal cutoff filtering (`reported_on <= as_of`), selects latest snapshots per reporting key, preserves `settles_on > as_of` pending/unavailable semantics (`null` vs measured `0`), filters qualifying outcomes by `success_event`, and resolves `ad_limits` (`effective_on <= as_of`).
   - Pre-ranks `eligible_decision_metrics` by request objective (`cost_per_outcome`, `net_value`, `max_confirmed_outcomes`), computing exact `effective_new_spend_cap_usd = min(scope_cap, ad_limit_cap, budget_usd)`, clarifying `remaining_unit_capacity` (units vs USD), and exposing signed-contribution totals (`rate * qualifying_units` and reservation-block projections).
   - Wraps untrusted text fields (`question`, `brief`, `copy`, `cta`, `reason`, `assignment_method`, `outcome_definitions`, and extracted media OCR) inside `<data>` delimiters to mitigate prompt injection.

2. **SHA-256 Cached Multimodal Creative Inspector (`creative_tools.py`)**
   - Deduplicates media analysis across all 88 unique files in `dataset/media/` (60 `.jpg` images via `IMAGE_MODELS` at `MEDIA_RESOLUTION_HIGH`; 28 `.mp4` videos via `VIDEO_MODELS` native multimodal video+audio with duration-based resolution and `ffprobe` / `ffmpeg` keyframe fallback).
   - Stores extracted OCR text, offers/prices, CTAs, object counts, spoken audio summaries, and `mm:ss` timelines under `.runtime/creative_cache/`, keyed by schema version, relative path, and file SHA-256 hash so each unique asset is analyzed at most once.

3. **Bounded Orchestrator, Validator & Rate-Limited Client (`agent.py`, `prompts.py`, `plan_validator.py`, `gemini_client.py`, `rate_limiter.py`, `usage_tracker.py`, `csv_writer.py`)**
   - Uses `AGENT_MODELS` (`gemini-3.5-flash-lite`, `gemini-3.1-flash-lite`, overflow `gemma-4-31b-it`), keeping sampling overrides (`temperature`, `top_p`, `top_k`) omitted as required by Gemini 3.5+ APIs and selecting model-appropriate `thinking_level` (`low` for Flash-Lite, `minimal`/`high` for Gemma 4).
   - `ModelRateLimiter` enforces thread-safe client-side RPM, TPM (85% safety margin, critical for Gemma 4's 16,000 TPM cap), transient 503 cooldowns, and persistent midnight Pacific Time RPD tracking (`.runtime/rpd_state.json`, overrideable via `ORCHESTRATE_MODEL_LIMITS_JSON`).
   - Agent calls four coarse-grained tools: `get_case_evidence`, `inspect_ad_creative`, `compute_budget_and_test_math`, and `validate_plan`. Passing `validate_plan` short-circuits the tool loop in 2–4 turns, saving calls and tokens.
   - `_normalize_tool_plan()` restores JSON `null` values on pending metrics and omitted `[]` keys stripped during `FunctionCall` serialization. Up to 2 compact repair attempts and an `ESCALATION_MODELS` reserve backstop a conservative deterministic fallback (`0/500` fallbacks used).
   - Supports thread-safe concurrency (`--workers N`) with deterministic `case_id` CSV ordering and per-case disk checkpoints (`.runtime/checkpoints/cases/`), saving auditable traces to `code/traces/<case_id>.json`.

4. **How Comparisons (`comparisons_json`) Are Used**
   - Completed A/B records in `ab_tests.sqlite` (`reported_on <= as_of`) are inspected for `assignment_method` before pooling multi-delivery arms via `compute_budget_and_test_math`, checking whether primary and secondary metrics have settled.
   - Completed tests are emitted with `"status": "analyzed"` and exact `"comparison_id": "ab-test_..."` + `"finding"`.
   - When the request asks to design or evaluate a follow-up test (or an account note triggers one), a separate object is emitted with `"status": "proposed"`, `"comparison_id": null`, string lists for `arms` / `varied` / `held_fixed`, a concrete `"decision_rule"`, and verified budget/schedule feasibility (`available_for_test_usd`, `fits_budget`, and `fits_deadline` deterministically checked against `unallocated_budget_usd` and `budget_usd`).

5. **How the Two-Layer Evaluator Reviews Decisions (`evaluation/evaluator.py`, `evaluation/main.py`)**
   - **Layer 1 (Deterministic, 0 API calls):** Runs `validate_plan` on every CSV row (reconciling `sum(allocations_json) + unallocated_budget_usd == budget_usd`, checking scope eligibility, `active_ad_limits` caps, `remaining_capacity`, `decision_metrics_json` completeness and exact metric match, `as_of` cutoff compliance, non-empty verified `evidence_refs_json`, and proposed test budget feasibility) plus trace audits (requiring `get_case_evidence` retrieval, media/video-segment backing for visual or timestamp recommendations, and `fallback_used == False`).
   - **Layer 2 (Cross-Family LLM-as-Judge via `EVAL_MODELS`):** Routes evaluation primarily to `gemma-4-31b-it` and `gemma-4-26b-a4b-it` (`thinking_level="minimal"`), receiving a compact (<9,200-char) `<data>`-wrapped summary containing the request rules, `scope_caps`, `active_ad_limits`, compact `ads`, `ad_scope_summary`, `ab_tests`, trace steps, and submitted plan. Judges `evidence_verdict`, `reasoning_verdict`, and `decision_verdict`, checkpointing verdicts to `.runtime/checkpoints/eval/` and writing `evaluation/evaluation.md` and `evaluation/usage_report.md`.

---

## Key Calibration & Design Decisions

Running an automated sample-diff benchmark (`code/score_samples.py`) on the 37 worked examples in `dataset/sample_output.csv` identified and eliminated several subtle failure modes before the 500-case scored run:

- **Pre-ranked candidate caps & unit clarification:** Pre-computing `effective_new_spend_cap_usd` cleanly separated historical `delivery_report.spend_usd` from new allocation ceilings and disambiguated `remaining_capacity` (unit count) from dollar spend caps.
- **Null-stripping repair elimination:** Adding `_normalize_tool_plan()` prevented Gemini `FunctionCall` argument serialization from dropping `null` / `[]` keys, cutting schema repair retries and bringing average turns to `3.14/case` on the calibrated sample benchmark:
  - `avg_alloc_pair_f1`: `0.8018` -> **`0.9811`**
  - `decision_metrics_match`: `57/270` -> **`270/270`**
  - `comparisons_match`: `19/37` -> **`37/37`**
  - `creative_recs_match`: `14/37` -> **`35/37`**
  - `layer1_valid`: **`37/37`**, `alloc_usd_exact`: `14/37` -> **`30/37`** (`35/37` after pass-1 rule refinements)
- **Signed-contribution pre-computation & test-budget checks:** Extracting explicit per-unit signed contribution rates from `question` and `ad_limits.reason` exposed total/projected net values deterministically, and validating `fits_budget` / `available_for_test_usd` against `unallocated_budget_usd` prevented test proposals from pulling campaign-wide brief allowances into request-level budgets.

---

## Final 500-Case Results (`output.csv`, `evaluation/evaluation.md`, `evaluation/usage_report.md`)

- **Output CSV Coverage:** `500/500` rows matching `dataset/marketing_requests.csv` (`500/500` schema-valid, `14` repaired, `0` escalated, **`0` fallbacks**).
- **Valid-Trace Model Turns:** `1,704` turns (`3.41` avg/case): `755` `gemini-3.5-flash-lite`, `864` `gemini-3.1-flash-lite`, `85` `gemma-4-31b-it`.
- **Evaluator Summary (`evaluation/evaluation.md`):**
  - **Layer-1 Deterministic Passes:** **`499/500`** (single remaining Layer-1 miss: `case_328`)
  - **Combined Verdicts:** **`PASS=455`, `WARN=0`, `FAIL=45`**, `fallback_cases=[]`
- **Token Usage & Cost (`evaluation/usage_report.md`, phases: `media_cache, scored_agent, scored_eval`):**
  - **Total model calls:** `3,166` (`2,678` succeeded, `488` transient API errors retried cleanly)
  - **Total tokens:** `13,696,974` (`12,196,519` input, `862,514` output, `637,941` thinking; `27,393.95` avg tokens/request)
  - **Actual Spend (Google AI Studio Free Tier):** **`$0.0000`** (`$1.6261` reference paid-tier equivalent / `$0.003252` per request)

---

## Setup & Reproduction Commands

> **Prerequisites:** Python 3.11+ (tested on Python 3.14.7), `ffmpeg` / `ffprobe` (optional fallback for `.mp4`), the kickoff `dataset/` directory at the repository root, and `GEMINI_API_KEY` set in the environment. If reproducing from `code.zip` inside a fresh repository checkout, extract `code.zip` into `code/` (`unzip code.zip -d code/`).

### 1. Create Virtual Environment & Install Dependencies
```bash
python3 -m venv .venv
.venv/bin/pip install -r code/requirements.txt
export GEMINI_API_KEY="<your-gemini-api-key>"
```

### 2. Run Offline Unit Tests & Sample Verification (`0` API calls)
```bash
.venv/bin/pytest -v code/tests/
.venv/bin/python code/verify_samples_step3.py
```

### 3. Pre-Warm Creative Asset Cache (88 Unique Media Files)
```bash
.venv/bin/python -u code/creative_tools.py --warm-cache
```

### 4. Generate `output.csv` (All 500 Scored Requests)
```bash
.venv/bin/python -u code/main.py --scored --workers 2
```
- Writes `output.csv` at the repository root, traces to `code/traces/<case_id>.json`, and runtime checkpoints/logs under `.runtime/`. Pass `--no-resume` for a clean from-scratch run (across free-tier quotas, `--resume` is enabled by default so runs split cleanly across daily PT resets).

### 5. Run Two-Layer Evaluation & Rebuild `usage_report.md`
```bash
.venv/bin/python -u code/evaluation/main.py --workers 4 --update-usage-report --phases scored_agent,scored_eval,media_cache
```
- Reconstructs `code/evaluation/evaluation.md` and `code/evaluation/usage_report.md`. Use `--skip-judge` for zero-API-call Layer-1 verification.

---

## Nondeterminism & Reproducibility Notes

- Deprecated sampling controls (`temperature`, `top_p`, `top_k`) are omitted per Gemini 3.5+ API compatibility, so live LLM outputs exhibit mild non-determinism across re-runs (model rotation under transient `503`/`429` spikes, occasional repair phrasing differences, or Gemma 4 judge variation).
- All quantitative inputs (`spend_usd`, `qualifying_outcomes`, primary/secondary metrics, caps, cutoff filtering, and test budget math) are computed deterministically in Python (`evidence_tools.py`, `math_tools.py`, `plan_validator.py`), creative media extractions are stabilized by SHA-256 disk caching, and exact run-level telemetry for the submitted `output.csv` is preserved in `code/traces/` and `code/evaluation/`.
