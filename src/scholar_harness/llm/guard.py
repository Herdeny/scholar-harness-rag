"""Off-peak policy and atomic cross-process budget reservations.

The append-only ledger holds reservations BEFORE dispatch, then actual usage.
An interrupted/failed request keeps its reservation: uncertain billing must
not create spend capacity. Never remove the ledger between benchmark runs.
"""

import fcntl
import json
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, time
from decimal import Decimal
from pathlib import Path
from typing import Callable
from zoneinfo import ZoneInfo

from scholar_harness.config import BudgetConfig, OffPeakConfig
from scholar_harness.contracts import BudgetSnapshot, LLMUsageRecord
from scholar_harness.llm.pricing import TokenPricing


class OffPeakWindowError(RuntimeError):
    pass


class BudgetExceededError(RuntimeError):
    pass


@dataclass(frozen=True)
class SpendReservation:
    request_id: str
    provider: str
    model: str
    estimated_rmb: float
    off_peak: bool
    peak: bool


def _decimal(value: float) -> Decimal:
    return Decimal(str(value))


class CostOffPeakGuard:
    def __init__(self, *, budget: BudgetConfig | dict | None = None,
                 off_peak: OffPeakConfig | dict | None = None,
                 ledger_path: str | Path = ".llm_cache/spend_ledger.jsonl",
                 pricing: TokenPricing | None = None,
                 now_fn: Callable[[], datetime] | None = None):
        self.budget = BudgetConfig.model_validate(budget or {})
        self.off_peak = OffPeakConfig.model_validate(off_peak or {})
        self.zone = ZoneInfo(self.off_peak.timezone)
        self.start = time.fromisoformat(self.off_peak.start_hhmm)
        self.end = time.fromisoformat(self.off_peak.end_hhmm)
        if self.start == self.end:
            raise ValueError("Off-peak start and end must differ")
        self.now_fn = now_fn or (lambda: datetime.now(self.zone))
        self.pricing = pricing or TokenPricing()
        self.ledger_path = Path(ledger_path)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = uuid.uuid4().hex
        self._lock = threading.RLock()

    def is_off_peak(self, now: datetime | None = None) -> bool:
        now = now or self.now_fn()
        if now.tzinfo is None:
            now = now.replace(tzinfo=self.zone)
        clock = now.astimezone(self.zone).time().replace(tzinfo=None)
        if self.start < self.end:
            return self.start <= clock < self.end
        return clock >= self.start or clock < self.end

    @contextmanager
    def _ledger(self):
        with self._lock, self.ledger_path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            try:
                handle.seek(0)
                try:
                    records = [json.loads(line) for line in handle if line.strip()]
                    for row in records:
                        amount = _decimal(row["cost_rmb"])
                        if not amount.is_finite() or amount < 0 or row["kind"] not in {"reserve", "usage"}:
                            raise ValueError("Invalid ledger record")
                except (ValueError, KeyError, TypeError) as exc:
                    raise BudgetExceededError("Spend ledger is corrupt; reconcile it before spending") from exc
                yield handle, records
            finally:
                fcntl.flock(handle.fileno(), fcntl.LOCK_UN)

    def _append(self, handle, row: dict) -> None:
        import os
        handle.seek(0, 2)
        handle.write(json.dumps(row, allow_nan=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())

    def _totals(self, records: list[dict]) -> dict:
        settled = {r["request_id"] for r in records if r["kind"] == "usage"}
        effective = [r for r in records if r["kind"] == "usage" or r["request_id"] not in settled]
        own = [r for r in effective if r["run_id"] == self.run_id]
        peak = [r for r in own if r.get("peak")]
        return {
            "total": sum((_decimal(r["cost_rmb"]) for r in effective), Decimal(0)),
            "run": sum((_decimal(r["cost_rmb"]) for r in own), Decimal(0)),
            "pending": sum((_decimal(r["cost_rmb"]) for r in effective if r["kind"] == "reserve"), Decimal(0)),
            "peak_spend": sum((_decimal(r["cost_rmb"]) for r in peak), Decimal(0)),
            "peak_requests": len(peak),
        }

    def snapshot(self) -> BudgetSnapshot:
        with self._ledger() as (_, records):
            totals = self._totals(records)
        return BudgetSnapshot(cumulative_rmb=float(totals["total"]), run_rmb=float(totals["run"]),
                              reserved_rmb=float(totals["pending"]),
                              total_project_budget_rmb=self.budget.total_project_budget_rmb,
                              per_run_budget_rmb=self.budget.per_run_budget_rmb,
                              peak_requests=totals["peak_requests"], peak_spend_rmb=float(totals["peak_spend"]))

    def reserve(self, provider: str, model: str, prompt_tokens: int, max_tokens: int, *,
                allow_peak: bool = False, is_batch: bool = False,
                allow_peak_batch: bool = False) -> SpendReservation:
        if provider not in {"mock", "local_vllm", "deepseek_api"}:
            raise ValueError(f"Unsupported provider: {provider}")
        if prompt_tokens < 0 or max_tokens <= 0:
            raise ValueError("Invalid token limits")
        off_peak = self.is_off_peak()
        peak = provider == "deepseek_api" and not off_peak
        if peak and (not allow_peak or (is_batch and not allow_peak_batch)):
            raise OffPeakWindowError("Uncached cloud requests require off-peak hours; peak smoke needs explicit allow_peak, and batches also need allow_peak_batch")
        # Reserve peak rates even at night, covering requests spanning a boundary.
        estimate = self.pricing.estimate_cost(provider, model, prompt_tokens, max_tokens, off_peak=False)
        reservation = SpendReservation(uuid.uuid4().hex, provider, model, estimate, off_peak, peak)
        with self._ledger() as (handle, records):
            totals = self._totals(records)
            amount = _decimal(estimate)
            if provider == "deepseek_api":
                total = totals["total"] + amount
                if total > _decimal(self.budget.total_project_budget_rmb) or total >= Decimal(300):
                    raise BudgetExceededError("Cumulative project budget exhausted (strictly below 300 RMB)")
                if totals["run"] + amount > _decimal(self.budget.per_run_budget_rmb):
                    raise BudgetExceededError("Per-run budget exhausted")
                if peak and (totals["peak_requests"] >= self.budget.peak_max_requests
                             or totals["peak_spend"] + amount > _decimal(self.budget.peak_smoke_budget_rmb)):
                    raise BudgetExceededError("Peak smoke request count or spend budget exhausted")
            self._append(handle, {"kind": "reserve", "request_id": reservation.request_id,
                                  "run_id": self.run_id, "provider": provider, "model": model,
                                  "peak": peak, "cost_rmb": estimate,
                                  "timestamp": self.now_fn().isoformat()})
        return reservation

    def record_usage(self, reservation: SpendReservation, *, prompt_tokens: int,
                     completion_tokens: int, cache_hit_tokens: int = 0) -> LLMUsageRecord:
        cost = self.pricing.estimate_cost(reservation.provider, reservation.model, prompt_tokens,
                                          completion_tokens, cache_hit_tokens=cache_hit_tokens,
                                          off_peak=reservation.off_peak and self.is_off_peak())
        record = LLMUsageRecord(provider=reservation.provider, model=reservation.model,
                                prompt_tokens=prompt_tokens, completion_tokens=completion_tokens,
                                prompt_cache_hit_tokens=cache_hit_tokens,
                                prompt_cache_miss_tokens=prompt_tokens-cache_hit_tokens,
                                cost_rmb=cost, timestamp=self.now_fn().isoformat(),
                                request_id=reservation.request_id)
        with self._ledger() as (handle, records):
            pending = [r for r in records if r["request_id"] == reservation.request_id]
            if len(pending) != 1 or pending[0]["run_id"] != self.run_id or pending[0]["kind"] != "reserve":
                raise ValueError("Reservation missing, foreign or already settled")
            self._append(handle, {**record.model_dump(), "kind": "usage", "run_id": self.run_id,
                                  "peak": reservation.peak})
        return record
