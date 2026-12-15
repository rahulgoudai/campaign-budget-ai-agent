# Campaign Optimization & Budget-Allocation AI Agent

A deterministic-first multimodal AI agent built for **HackerRank Orchestrate (December 2026)**, finishing in the **Top 6% globally (Rank #254 / 4,459)** with a final score of **74.3 / 100**.

The agent handles 500 marketing campaign requests under strict business rules: allocating ad budgets across channels, checking A/B test results, and reviewing image and video ad creatives.

![HackerRank Orchestrate December 2026 Certificate — Rank #254 / 4,459](./assets/certificate.gif)

---

## Results

### Official Competition Breakdown

| Category | Score |
| :--- | :--- |
| **Global Rank** | **#254 / 4,459** (Top 5.7%) |
| **Final Score** | **74.3 / 100** |
| **Chat Transcript (Engineering Workflow)** | **9.4 / 10** |
| **Code Quality (Code Zip)** | **24.3 / 30** |
| **AI Interview** | **20.7 / 30** |
| **Output CSV** | **19.9 / 30** |

[View Verified HackerRank Leaderboard](https://www.hackerrank.com/contests/hackerrank-orchestrate-december26/challenges/are-the-campaigns-working/leaderboard?name=Rahul+Varaganti)

### Pipeline & Validation Metrics

| Metric | Result |
| :--- | :--- |
| **Valid Outputs** | 500 / 500 (0 fallbacks) |
| **Sample Allocation F1** | 0.9811 (up from 0.8018 after debugging) |
| **Exact Decision Metrics (Calibration)** | 270 / 270 |
| **Layer-1 Deterministic Checks** | 499 / 500 passed |
| **Unit Tests** | 29 `pytest` tests |
| **Models Used** | Gemini Flash-Lite (agent) + Gemma 4 (independent judge) |

---

## Key Design Choices

### 1. Keep Math and Rules Out of the LLM
The main lesson from building this project was not to ask an LLM to do math or strict date filtering when regular Python does it much more reliably.

* **`evidence_tools.py`** handles all unit economics, temporal cutoff dates, and budget limits in plain Python.
* **`plan_validator.py`** checks every output against the rules before saving it, backed by **29 `pytest` unit tests**.

Because of this setup, the final run produced **500/500 valid outputs with zero fallbacks**.

### 2. Process Creative Assets Once
Instead of calling vision models over and over during agent turns, **`creative_tools.py`** analyzes all **88 unique ad creatives** (60 images and 28 videos) once upfront and saves the structured notes in a local cache. This kept runtime fast and saved API rate limits.

### 3. Work Within Gemini Free-Tier Limits
I built the full pipeline using smaller, lower-cost models (**Gemini Flash-Lite** and **Gemma 4**). Because I was on the Gemini free tier, strict **RPM, TPM, and RPD** limits made it impossible to run large frontier models across all 500 requests.

---

## Debugging & Evaluation

Early calibration runs scored **0.8018 allocation F1**. Checking the wrong outputs by hand exposed two major bugs:

1. **Historical spend collision:** Past campaign spend was getting mixed into new budget limits.
2. **Dropped null keys:** Gemini tool-call serialization was stripping `null` keys from structured arguments.

Fixing both bugs lifted sample allocation F1 to **0.9811** with **270/270** exact decision metrics. After running all 500 cases, I evaluated the final outputs with two layers: deterministic Python checks (**499/500 pass**) and **Gemma 4** as an independent cross-family judge.

---

## What I Would Improve Next

My lowest score in the competition was **Output CSV (19.9 / 30)**. Using only smaller, non-frontier models kept the pipeline safely inside free-tier rate limits, but it produced weaker answers on the harder reasoning cases and cost me a higher rank.

In a next version, I would keep the deterministic Python tools, validator, and local creative cache, and add a simple router that sends only the toughest reasoning cases to a stronger frontier model—improving output quality while still staying within RPM, TPM, and RPD limits.

> **Architecture & Debugging Notes:** See the [Project Wiki](https://github.com/rahulgoudai/campaign-budget-ai-agent/wiki) for the pipeline diagram, calibration log, and v2 roadmap.
