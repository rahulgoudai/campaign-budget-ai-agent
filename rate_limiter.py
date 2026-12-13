"""Per-model RPM, TPM, and persistent PT-resetting RPD rate limiter."""

from __future__ import annotations

import json
import math
import os
import threading
import time
from collections import defaultdict, deque
from collections.abc import Callable
from datetime import datetime, timezone
from pathlib import Path
from zoneinfo import ZoneInfo

from config import (
    DEFAULT_RPM_SAFETY_FACTOR,
    DEFAULT_TPM_SAFETY_FACTOR,
    ModelSpec,
)

PACIFIC_TZ = ZoneInfo("America/Los_Angeles")


def current_pacific_date(now_utc: datetime | None = None) -> str:
    """Return current YYYY-MM-DD date in America/Los_Angeles (midnight PT reset)."""
    dt = now_utc or datetime.now(timezone.utc)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(PACIFIC_TZ).strftime("%Y-%m-%d")


class ModelRateLimiter:
    """Enforces client-side RPM, TPM, and persistent daily RPD limits per model."""

    def __init__(
        self,
        registry: dict[str, ModelSpec],
        rpd_state_file: Path,
        rpm_safety_factor: float = DEFAULT_RPM_SAFETY_FACTOR,
        tpm_safety_factor: float = DEFAULT_TPM_SAFETY_FACTOR,
        clock: Callable[[], float] = time.monotonic,
        sleeper: Callable[[float], None] = time.sleep,
        utc_now: Callable[[], datetime] = lambda: datetime.now(timezone.utc),
    ) -> None:
        self._registry = registry
        self._rpd_state_file = rpd_state_file
        self._rpm_safety = rpm_safety_factor
        self._tpm_safety = tpm_safety_factor
        self._clock = clock
        self._sleep = sleeper
        self._utc_now = utc_now
        self._lock = threading.Lock()
        self._rpm_events: dict[str, deque[float]] = defaultdict(deque)
        self._tpm_events: dict[str, deque[tuple[float, int]]] = defaultdict(deque)
        self._disabled_reasons: dict[str, str] = {}
        self._cooldown_until: dict[str, float] = {}
        self._pt_date, self._rpd_counts = self._load_rpd_state()

    def _load_rpd_state(self) -> tuple[str, dict[str, int]]:
        today_pt = current_pacific_date(self._utc_now())
        if not self._rpd_state_file.is_file():
            return today_pt, {}
        try:
            data = json.loads(self._rpd_state_file.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            return today_pt, {}
        if data.get("pt_date") != today_pt:
            return today_pt, {}
        raw_counts = data.get("counts", {})
        counts = {str(k): int(v) for k, v in raw_counts.items() if isinstance(v, int)}
        return today_pt, counts

    def _save_rpd_state_locked(self) -> None:
        self._rpd_state_file.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = self._rpd_state_file.with_suffix(".json.tmp")
        payload = {"pt_date": self._pt_date, "counts": self._rpd_counts}
        tmp_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        os.replace(tmp_path, self._rpd_state_file)

    def _roll_day_if_needed_locked(self) -> None:
        today_pt = current_pacific_date(self._utc_now())
        if today_pt != self._pt_date:
            self._pt_date = today_pt
            self._rpd_counts = {}
            self._save_rpd_state_locked()

    def _prune_window_locked(self, model: str, now_mono: float) -> None:
        cutoff = now_mono - 60.0
        rpm_q = self._rpm_events[model]
        while rpm_q and rpm_q[0] <= cutoff:
            rpm_q.popleft()
        tpm_q = self._tpm_events[model]
        while tpm_q and tpm_q[0][0] <= cutoff:
            tpm_q.popleft()

    def safe_rpm_cap(self, model: str) -> int:
        spec = self._registry[model]
        return max(1, math.floor(spec.rpm * self._rpm_safety))

    def safe_tpm_cap(self, model: str) -> int:
        spec = self._registry[model]
        return max(1, math.floor(spec.tpm * self._tpm_safety))

    def get_rpd_used(self, model: str) -> int:
        with self._lock:
            self._roll_day_if_needed_locked()
            return self._rpd_counts.get(model, 0)

    def is_model_available(self, model: str) -> bool:
        """Return True if model exists, is not session-disabled, and has RPD left."""
        spec = self._registry.get(model)
        if spec is None:
            return False
        with self._lock:
            if model in self._disabled_reasons:
                return False
            self._roll_day_if_needed_locked()
            return self._rpd_counts.get(model, 0) < spec.rpd

    def fits_single_call_tpm(self, model: str, estimated_tokens: int) -> bool:
        """Check whether a single call fits inside the model's safe TPM ceiling."""
        if model not in self._registry:
            return False
        return estimated_tokens <= self.safe_tpm_cap(model)

    def disable_model(self, model: str, reason: str) -> None:
        """Disable a model for the rest of this session (e.g. HTTP 404 NOT_FOUND)."""
        with self._lock:
            self._disabled_reasons[model] = reason

    def set_temporary_cooldown(self, model: str, seconds: float = 60.0) -> None:
        """Put a model on temporary cooldown (e.g. after repeated 503 UNAVAILABLE)."""
        with self._lock:
            self._cooldown_until[model] = max(
                self._cooldown_until.get(model, 0.0), self._clock() + max(0.0, seconds)
            )

    def disabled_reason(self, model: str) -> str | None:
        with self._lock:
            return self._disabled_reasons.get(model)

    def mark_daily_exhausted(self, model: str) -> None:
        """Mark a model's RPD cap as reached for the current Pacific Time day."""
        spec = self._registry.get(model)
        if spec is None:
            return
        with self._lock:
            self._roll_day_if_needed_locked()
            self._rpd_counts[model] = max(self._rpd_counts.get(model, 0), spec.rpd)
            self._save_rpd_state_locked()

    def _compute_wait_seconds_locked(
        self, model: str, estimated_tokens: int, now_mono: float
    ) -> float:
        safe_rpm = self.safe_rpm_cap(model)
        safe_tpm = self.safe_tpm_cap(model)
        rpm_q = self._rpm_events[model]
        tpm_q = self._tpm_events[model]

        wait_sec = 0.0
        if len(rpm_q) >= safe_rpm:
            wait_sec = max(wait_sec, (rpm_q[0] + 60.0) - now_mono)

        used_tokens = sum(tok for _, tok in tpm_q)
        if tpm_q and (used_tokens + estimated_tokens) > safe_tpm:
            running = used_tokens
            for ts, tok in tpm_q:
                running -= tok
                if (running + estimated_tokens) <= safe_tpm:
                    wait_sec = max(wait_sec, (ts + 60.0) - now_mono)
                    break
            else:
                wait_sec = max(wait_sec, (tpm_q[-1][0] + 60.0) - now_mono)
        cd_wait = max(0.0, self._cooldown_until.get(model, 0.0) - now_mono)
        return max(0.0, wait_sec, cd_wait)

    def peek_wait_seconds(self, model: str, estimated_tokens: int) -> float:
        """Return wait seconds needed right now, or inf if disabled/exhausted."""
        spec = self._registry.get(model)
        if spec is None:
            return float("inf")
        est_tok = max(1, estimated_tokens)
        with self._lock:
            if model in self._disabled_reasons:
                return float("inf")
            self._roll_day_if_needed_locked()
            if self._rpd_counts.get(model, 0) >= spec.rpd:
                return float("inf")
            now_mono = self._clock()
            self._prune_window_locked(model, now_mono)
            return self._compute_wait_seconds_locked(model, est_tok, now_mono)

    def reserve(self, model: str, estimated_tokens: int) -> float:
        """Wait if RPM/TPM window is full, then reserve 1 RPD and estimated TPM."""
        spec = self._registry.get(model)
        if spec is None:
            raise KeyError(f"Unknown model: {model}")

        total_waited = 0.0
        est_tok = max(1, estimated_tokens)
        while True:
            with self._lock:
                if model in self._disabled_reasons:
                    raise RuntimeError(
                        f"Model {model} is disabled: {self._disabled_reasons[model]}"
                    )
                self._roll_day_if_needed_locked()
                if self._rpd_counts.get(model, 0) >= spec.rpd:
                    raise RuntimeError(f"Model {model} exhausted daily RPD cap ({spec.rpd})")

                now_mono = self._clock()
                self._prune_window_locked(model, now_mono)
                wait_sec = self._compute_wait_seconds_locked(model, est_tok, now_mono)
                if wait_sec <= 0.0:
                    self._rpm_events[model].append(now_mono)
                    self._tpm_events[model].append((now_mono, est_tok))
                    self._rpd_counts[model] = self._rpd_counts.get(model, 0) + 1
                    self._save_rpd_state_locked()
                    return total_waited
            sleep_for = wait_sec + 0.05
            total_waited += sleep_for
            self._sleep(sleep_for)

    def reconcile_tokens(
        self, model: str, estimated_tokens: int, actual_tokens: int
    ) -> None:
        """Adjust the latest TPM window entry with actual usage returned by API."""
        delta = max(0, actual_tokens) - max(1, estimated_tokens)
        if delta <= 0:
            return
        with self._lock:
            now_mono = self._clock()
            self._tpm_events[model].append((now_mono, delta))
