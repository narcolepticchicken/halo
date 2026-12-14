"""Programmatic budget guard and spend ledger across compute and API providers.

Every external API or GPU runner call reserves its estimated cost against
``artifacts/spend_ledger.json`` before firing, keeping usage within configured
provider ceilings and reserving capacity for live verification.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime, timezone
from decimal import Decimal, ROUND_HALF_UP
import fcntl
import json
import logging
import os
from pathlib import Path
from typing import Any
import uuid

_LOG = logging.getLogger(__name__)


class BudgetExceededError(RuntimeError):
    """Raised before an external call when a provider's hard cap would be breached."""


PAID_GPU_OVERAGE_CAP_USD = Decimal("250.00")
PAID_GPU_OVERAGE_PROVIDERS: frozenset[str] = frozenset({"brev", "hf_overage", "modal_overage"})
FREE_TO_OVERAGE_PROVIDER: dict[str, str] = {
    "huggingface": "hf_overage",
    "modal": "modal_overage",
}
PROVIDER_ALIASES: dict[str, str] = {
    "hf": "huggingface",
}
FORBIDDEN_COLAB_SESSIONS: frozenset[str] = frozenset({"litil-r19-prod-harness-v2"})


@dataclass(frozen=True)
class ProviderGrantSpec:
    provider: str
    unit: str
    free_grant: Decimal
    hard_cap: Decimal
    live_judging_reserve: Decimal
    notes: str


PROVIDER_SPECS: dict[str, ProviderGrantSpec] = {
    "modal": ProviderGrantSpec(
        provider="modal",
        unit="USD",
        free_grant=Decimal("500.00"),
        hard_cap=Decimal("493.00"),
        live_judging_reserve=Decimal("7.00"),
        notes="Modal B200 Halo SFT/Offline-GRPO + burst sandbox evaluation",
    ),
    "whitecircle": ProviderGrantSpec(
        provider="whitecircle",
        unit="USD",
        free_grant=Decimal("500.00"),
        hard_cap=Decimal("180.00"),
        live_judging_reserve=Decimal("320.00"),
        notes="White Circle Trajectory Policy API (grounding + Evidence-Scoped Neutral Reporting check)",
    ),
    "baseten": ProviderGrantSpec(
        provider="baseten",
        unit="USD",
        free_grant=Decimal("200.00"),
        hard_cap=Decimal("140.00"),
        live_judging_reserve=Decimal("60.00"),
        notes="Baseten rollout inference & live URL audit serving",
    ),
    "nebius": ProviderGrantSpec(
        provider="nebius",
        unit="USD",
        free_grant=Decimal("150.00"),
        hard_cap=Decimal("120.00"),
        live_judging_reserve=Decimal("30.00"),
        notes="Nebius Token Factory oracle-verified SFT trajectory synthesis",
    ),
    "firecrawl": ProviderGrantSpec(
        provider="firecrawl",
        unit="credits",
        free_grant=Decimal("10000.00"),
        hard_cap=Decimal("2800.00"),
        live_judging_reserve=Decimal("7200.00"),
        notes="Firecrawl /map + /scrape + /Monitor policy bundle ingestion",
    ),
    "openrouter": ProviderGrantSpec(
        provider="openrouter",
        unit="USD",
        free_grant=Decimal("15.00"),
        hard_cap=Decimal("12.00"),
        live_judging_reserve=Decimal("3.00"),
        notes="OpenRouter 6-family frontier Pareto evaluation + Broadcast metadata",
    ),
    "huggingface": ProviderGrantSpec(
        provider="huggingface",
        unit="USD",
        free_grant=Decimal("300.00"),
        hard_cap=Decimal("295.00"),
        live_judging_reserve=Decimal("5.00"),
        notes="Hugging Face Hub storage, Jobs H200 training/certification, and Space hosting",
    ),
    "lovable": ProviderGrantSpec(
        provider="lovable",
        unit="credits",
        free_grant=Decimal("100.00"),
        hard_cap=Decimal("55.00"),
        live_judging_reserve=Decimal("45.00"),
        notes="Lovable 2D frontend deployment & iteration",
    ),
    "colab": ProviderGrantSpec(
        provider="colab",
        unit="compute_units",
        free_grant=Decimal("1000.00"),
        hard_cap=Decimal(os.environ.get("CARVEOUT_COLAB_CU_CAP", "500.00")),
        live_judging_reserve=Decimal("500.00"),
        notes="Existing pre-paid Google Colab Pro+ A100/H100 compute pool",
    ),
    "brev": ProviderGrantSpec(
        provider="brev",
        unit="USD",
        free_grant=Decimal("0.00"),
        hard_cap=PAID_GPU_OVERAGE_CAP_USD,
        live_judging_reserve=Decimal("0.00"),
        notes="Paid Brev GPU pods (shares $250.00 combined cap with hf_overage and modal_overage)",
    ),
    "hf_overage": ProviderGrantSpec(
        provider="hf_overage",
        unit="USD",
        free_grant=Decimal("0.00"),
        hard_cap=PAID_GPU_OVERAGE_CAP_USD,
        live_judging_reserve=Decimal("0.00"),
        notes="Paid Hugging Face Jobs overage beyond free grant (shares $250.00 combined cap)",
    ),
    "modal_overage": ProviderGrantSpec(
        provider="modal_overage",
        unit="USD",
        free_grant=Decimal("0.00"),
        hard_cap=PAID_GPU_OVERAGE_CAP_USD,
        live_judging_reserve=Decimal("0.00"),
        notes="Paid Modal overage beyond free grant (shares $250.00 combined cap)",
    ),
}


def _quantize(val: Decimal | float | int | str) -> Decimal:
    d = val if isinstance(val, Decimal) else Decimal(str(val))
    return d.quantize(Decimal("0.0001"), rounding=ROUND_HALF_UP)


def _assert_safe_colab_metadata(provider: str, operation: str, metadata: dict[str, Any] | None) -> None:
    if provider != "colab":
        return
    blob = f"{operation} {json.dumps(metadata or {}, sort_keys=True)}".lower()
    for forbidden in FORBIDDEN_COLAB_SESSIONS:
        if forbidden in blob:
            raise ValueError(f"Refusing Colab budget operation touching protected session {forbidden!r}")


DEFAULT_LEDGER_PATH = Path(__file__).resolve().parent.parent / "artifacts" / "spend_ledger.json"


class BudgetGuard:
    """Thread/process-safe spend ledger enforcing hard circuit breakers per partner."""

    def __init__(
        self,
        ledger_path: Path | str | None = None,
        specs: dict[str, ProviderGrantSpec] | None = None,
        paid_gpu_overage_cap: Decimal | float | int | str = PAID_GPU_OVERAGE_CAP_USD,
    ) -> None:
        if ledger_path is not None:
            self.ledger_path = Path(ledger_path)
        elif "PYTEST_CURRENT_TEST" in os.environ and not DEFAULT_LEDGER_PATH.exists():
            import tempfile

            self.ledger_path = Path(tempfile.gettempdir()) / "carveout_pytest_spend_ledger.json"
        else:
            self.ledger_path = DEFAULT_LEDGER_PATH
        self.specs = dict(specs or PROVIDER_SPECS)
        self.paid_gpu_overage_cap = _quantize(paid_gpu_overage_cap)
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock_path = self.ledger_path.with_suffix(".lock")
        if not self.ledger_path.exists():
            self._initialize_ledger()

    def _initialize_ledger(self) -> None:
        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                if self.ledger_path.exists():
                    return
                payload = {
                    "schema_version": 1,
                    "created_at": datetime.now(timezone.utc).isoformat(),
                    "totals": {name: "0.0000" for name in self.specs},
                    "reservations": {},
                    "events": [],
                }
                self._atomic_write(payload)
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def _atomic_write(self, payload: dict[str, Any]) -> None:
        tmp = self.ledger_path.with_suffix(".tmp")
        serialized = json.dumps(payload, indent=2, sort_keys=True) + "\n"
        home_str = str(Path.home())
        if len(home_str) >= 4 and home_str in serialized:
            serialized = serialized.replace(home_str, "~")
        tmp.write_text(serialized, encoding="utf-8")
        tmp.replace(self.ledger_path)

    def _read_unlocked(self) -> dict[str, Any]:
        if not self.ledger_path.exists():
            return {
                "schema_version": 1,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "totals": {name: "0.0000" for name in self.specs},
                "reservations": {},
                "events": [],
            }
        data = json.loads(self.ledger_path.read_text(encoding="utf-8"))
        data.setdefault("reservations", {})
        data.setdefault("events", [])
        data.setdefault("totals", {})
        return data

    def _normalize_provider(self, provider: str) -> str:
        key = provider.strip().lower()
        return PROVIDER_ALIASES.get(key, key)

    def _require_known(self, provider: str) -> ProviderGrantSpec:
        key = self._normalize_provider(provider)
        if key not in self.specs:
            raise KeyError(f"Unknown provider {provider!r}; known providers: {sorted(self.specs)}")
        return self.specs[key]

    def _overage_spent_from_totals(self, totals: dict[str, Any]) -> Decimal:
        total = Decimal("0.0000")
        for p in PAID_GPU_OVERAGE_PROVIDERS:
            total += _quantize(totals.get(p, "0.0000"))
        return _quantize(total)

    def _detect_overrun_unlocked(
        self,
        spec: ProviderGrantSpec,
        totals: dict[str, Any],
        delta: Decimal,
    ) -> dict[str, Any] | None:
        spent = _quantize(totals.get(spec.provider, "0.0000"))
        projected = _quantize(spent + delta)
        details: dict[str, Any] = {}
        if projected > spec.hard_cap:
            details["provider_overrun"] = {
                "provider": spec.provider,
                "projected": str(projected),
                "hard_cap": str(spec.hard_cap),
                "over_by": str(_quantize(projected - spec.hard_cap)),
                "unit": spec.unit,
            }
        if spec.provider in PAID_GPU_OVERAGE_PROVIDERS:
            overage_spent = self._overage_spent_from_totals(totals)
            overage_projected = _quantize(overage_spent + delta)
            if overage_projected > self.paid_gpu_overage_cap:
                details["shared_overage_overrun"] = {
                    "provider": spec.provider,
                    "projected": str(overage_projected),
                    "shared_cap": str(self.paid_gpu_overage_cap),
                    "over_by": str(_quantize(overage_projected - self.paid_gpu_overage_cap)),
                    "unit": "USD",
                }
        return details or None

    def _check_provider_and_overage_unlocked(
        self,
        spec: ProviderGrantSpec,
        totals: dict[str, Any],
        delta: Decimal,
        *,
        allow_overrun: bool = False,
    ) -> Decimal:
        spent = _quantize(totals.get(spec.provider, "0.0000"))
        projected = _quantize(spent + delta)
        if projected < Decimal("0.0000"):
            raise ValueError(f"Projected spend on {spec.provider} cannot be negative: {projected}")
        if not allow_overrun and projected > spec.hard_cap:
            raise BudgetExceededError(
                f"BudgetGuard HARD STOP on {spec.provider}: projected {projected} {spec.unit} "
                f"exceeds cap {spec.hard_cap} {spec.unit} (free grant {spec.free_grant} {spec.unit}, "
                f"current {spent} {spec.unit}). Switch workload to Colab or reduce batch size."
            )
        if not allow_overrun and spec.provider in PAID_GPU_OVERAGE_PROVIDERS:
            overage_spent = self._overage_spent_from_totals(totals)
            overage_projected = _quantize(overage_spent + delta)
            if overage_projected > self.paid_gpu_overage_cap:
                raise BudgetExceededError(
                    f"BudgetGuard HARD STOP on shared paid GPU overage ({spec.provider}): "
                    f"projected {overage_projected} USD exceeds shared cap {self.paid_gpu_overage_cap} USD "
                    f"(current overage {overage_spent} USD across {sorted(PAID_GPU_OVERAGE_PROVIDERS)})."
                )
        return projected

    def current_spend(self, provider: str) -> Decimal:
        spec = self._require_known(provider)
        data = self._read_unlocked()
        return _quantize(data.get("totals", {}).get(spec.provider, "0.0000"))

    def remaining(self, provider: str) -> Decimal:
        spec = self._require_known(provider)
        if spec.provider in PAID_GPU_OVERAGE_PROVIDERS:
            return min(
                _quantize(spec.hard_cap - self.current_spend(spec.provider)),
                self.paid_overage_remaining(),
            )
        return _quantize(spec.hard_cap - self.current_spend(spec.provider))

    def paid_overage_spent(self) -> Decimal:
        data = self._read_unlocked()
        return self._overage_spent_from_totals(data.get("totals", {}))

    def paid_overage_remaining(self) -> Decimal:
        return max(Decimal("0.0000"), _quantize(self.paid_gpu_overage_cap - self.paid_overage_spent()))

    def overage_summary(self) -> dict[str, Any]:
        data = self._read_unlocked()
        totals = data.get("totals", {})
        by_provider = {p: str(_quantize(totals.get(p, "0.0000"))) for p in sorted(PAID_GPU_OVERAGE_PROVIDERS)}
        spent = self._overage_spent_from_totals(totals)
        rem = max(Decimal("0.0000"), _quantize(self.paid_gpu_overage_cap - spent))
        return {
            "cap_usd": str(self.paid_gpu_overage_cap),
            "spent_usd": str(spent),
            "remaining_usd": str(rem),
            "by_provider": by_provider,
        }

    def check_can_spend(self, provider: str, amount: Decimal | float | int | str) -> Decimal:
        spec = self._require_known(provider)
        delta = _quantize(amount)
        if delta < Decimal("0"):
            raise ValueError(f"Spend amount must be non-negative, got {delta}")
        data = self._read_unlocked()
        return self._check_provider_and_overage_unlocked(spec, data.get("totals", {}), delta)

    def record_spend(
        self,
        provider: str,
        amount: Decimal | float | int | str,
        *,
        operation: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically verify hard cap and commit spend entry to ledger."""
        spec = self._require_known(provider)
        _assert_safe_colab_metadata(spec.provider, operation, metadata)
        delta = _quantize(amount)
        if delta < Decimal("0"):
            raise ValueError(f"Spend amount must be non-negative, got {delta}")

        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                totals = data.setdefault("totals", {})
                projected = self._check_provider_and_overage_unlocked(spec, totals, delta)
                totals[spec.provider] = str(projected)
                event = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "event_type": "record",
                    "provider": spec.provider,
                    "amount": str(delta),
                    "new_total": str(projected),
                    "hard_cap": str(spec.hard_cap),
                    "unit": spec.unit,
                    "operation": operation,
                    "metadata": metadata or {},
                }
                data.setdefault("events", []).append(event)
                self._atomic_write(data)
                return event
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def reserve_spend(
        self,
        provider: str,
        max_amount: Decimal | float | int | str,
        *,
        operation: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Atomically reserve worst-case spend pre-launch under fcntl.flock."""
        spec = self._require_known(provider)
        _assert_safe_colab_metadata(spec.provider, operation, metadata)
        max_delta = _quantize(max_amount)
        if max_delta < Decimal("0"):
            raise ValueError(f"Reservation max_amount must be non-negative, got {max_delta}")

        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                totals = data.setdefault("totals", {})
                projected = self._check_provider_and_overage_unlocked(spec, totals, max_delta)
                reservation_id = f"res_{spec.provider}_{uuid.uuid4().hex[:12]}"
                now_ts = datetime.now(timezone.utc).isoformat()
                totals[spec.provider] = str(projected)
                res_record = {
                    "reservation_id": reservation_id,
                    "provider": spec.provider,
                    "unit": spec.unit,
                    "reserved_amount": str(max_delta),
                    "actual_amount": None,
                    "delta": None,
                    "status": "reserved",
                    "operation": operation,
                    "metadata": metadata or {},
                    "created_at": now_ts,
                    "reconciled_at": None,
                }
                data.setdefault("reservations", {})[reservation_id] = res_record
                event = {
                    "ts": now_ts,
                    "event_type": "reserve",
                    "reservation_id": reservation_id,
                    "provider": spec.provider,
                    "amount": str(max_delta),
                    "new_total": str(projected),
                    "hard_cap": str(spec.hard_cap),
                    "unit": spec.unit,
                    "operation": operation,
                    "metadata": metadata or {},
                }
                data.setdefault("events", []).append(event)
                self._atomic_write(data)
                return {**res_record, "new_total": str(projected)}
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def reconcile_spend(
        self,
        reservation_id: str | dict[str, Any],
        actual_amount: Decimal | float | int | str,
        *,
        metadata: dict[str, Any] | None = None,
        allow_overrun: bool = True,
    ) -> dict[str, Any]:
        """Adjust ledger by `actual - reserved` under fcntl.flock, recording post-run actuals cleanly."""
        res_id = reservation_id["reservation_id"] if isinstance(reservation_id, dict) else str(reservation_id)
        actual = _quantize(actual_amount)
        if actual < Decimal("0"):
            raise ValueError(f"Reconcile actual_amount must be non-negative, got {actual}")

        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                reservations = data.setdefault("reservations", {})
                if res_id not in reservations:
                    raise KeyError(f"Unknown reservation_id {res_id!r}")
                res_record = reservations[res_id]
                if res_record.get("status") == "reconciled":
                    raise ValueError(f"Reservation {res_id!r} is already reconciled")
                spec = self._require_known(res_record["provider"])
                reserved = _quantize(res_record["reserved_amount"])
                delta = _quantize(actual - reserved)
                totals = data.setdefault("totals", {})
                overrun_details = self._detect_overrun_unlocked(spec, totals, delta)
                projected = self._check_provider_and_overage_unlocked(
                    spec, totals, delta, allow_overrun=allow_overrun
                )
                now_ts = datetime.now(timezone.utc).isoformat()
                totals[spec.provider] = str(projected)

                merged_meta = dict(res_record.get("metadata") or {})
                if metadata:
                    merged_meta.update(metadata)
                overrun_warning: str | None = None
                if overrun_details:
                    overrun_warning = (
                        f"Post-run overrun recorded on {spec.provider} ({res_id}): "
                        f"actual={actual} > reserved={reserved}, new_total={projected}; {overrun_details}"
                    )
                    _LOG.warning(overrun_warning)
                    merged_meta["overrun"] = True
                    merged_meta["overrun_details"] = overrun_details
                    merged_meta["overrun_warning"] = overrun_warning
                    res_record["overrun"] = True
                    res_record["overrun_warning"] = overrun_warning
                res_record["actual_amount"] = str(actual)
                res_record["delta"] = str(delta)
                res_record["status"] = "reconciled"
                res_record["reconciled_at"] = now_ts
                res_record["metadata"] = merged_meta

                refunded = _quantize(max(Decimal("0.0000"), reserved - actual))
                event = {
                    "ts": now_ts,
                    "event_type": "reconcile",
                    "reservation_id": res_id,
                    "provider": spec.provider,
                    "reserved_amount": str(reserved),
                    "actual_amount": str(actual),
                    "delta": str(delta),
                    "refunded_amount": str(refunded),
                    "amount": str(delta),
                    "new_total": str(projected),
                    "hard_cap": str(spec.hard_cap),
                    "unit": spec.unit,
                    "operation": res_record.get("operation", ""),
                    "overrun": bool(overrun_details),
                    "overrun_warning": overrun_warning,
                    "metadata": merged_meta,
                }
                data.setdefault("events", []).append(event)
                self._atomic_write(data)
                return event
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def reserve_gpu_with_free_first(
        self,
        provider: str,
        max_amount: Decimal | float | int | str,
        *,
        operation: str,
        metadata: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Consume remaining free grant under `hard_cap` first, routing only remainder to overage."""
        spec = self._require_known(provider)
        _assert_safe_colab_metadata(spec.provider, operation, metadata)
        max_delta = _quantize(max_amount)
        if max_delta < Decimal("0"):
            raise ValueError(f"Reservation max_amount must be non-negative, got {max_delta}")

        overage_provider = FREE_TO_OVERAGE_PROVIDER.get(spec.provider)
        split_id = f"split_{spec.provider}_{uuid.uuid4().hex[:12]}"

        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                totals = data.setdefault("totals", {})
                reservations = data.setdefault("reservations", {})
                events = data.setdefault("events", [])
                now_ts = datetime.now(timezone.utc).isoformat()

                created_reservations: list[dict[str, Any]] = []
                if overage_provider is None:
                    # Direct pool (e.g., brev, colab, hf_overage, modal_overage)
                    projected = self._check_provider_and_overage_unlocked(spec, totals, max_delta)
                    res_id = f"res_{spec.provider}_{uuid.uuid4().hex[:12]}"
                    totals[spec.provider] = str(projected)
                    rec = {
                        "reservation_id": res_id,
                        "provider": spec.provider,
                        "unit": spec.unit,
                        "reserved_amount": str(max_delta),
                        "actual_amount": None,
                        "delta": None,
                        "status": "reserved",
                        "operation": operation,
                        "metadata": {**(metadata or {}), "split_id": split_id},
                        "created_at": now_ts,
                        "reconciled_at": None,
                    }
                    reservations[res_id] = rec
                    events.append(
                        {
                            "ts": now_ts,
                            "event_type": "reserve",
                            "reservation_id": res_id,
                            "provider": spec.provider,
                            "amount": str(max_delta),
                            "new_total": str(projected),
                            "hard_cap": str(spec.hard_cap),
                            "unit": spec.unit,
                            "operation": operation,
                            "metadata": rec["metadata"],
                        }
                    )
                    created_reservations.append(
                        {"reservation_id": res_id, "provider": spec.provider, "reserved_amount": str(max_delta)}
                    )
                    self._atomic_write(data)
                    is_overage_only = spec.provider in PAID_GPU_OVERAGE_PROVIDERS
                    return {
                        "split_id": split_id,
                        "provider": spec.provider,
                        "overage_provider": spec.provider if is_overage_only else None,
                        "max_amount": str(max_delta),
                        "free_reserved": "0.0000" if is_overage_only else str(max_delta),
                        "overage_reserved": str(max_delta) if is_overage_only else "0.0000",
                        "reservations": created_reservations,
                    }

                overage_spec = self._require_known(overage_provider)
                spent_free = _quantize(totals.get(spec.provider, "0.0000"))
                rem_free = max(Decimal("0.0000"), _quantize(spec.hard_cap - spent_free))
                free_part = min(max_delta, rem_free)
                overage_part = _quantize(max_delta - free_part)

                # Validate both legs BEFORE mutating either total
                projected_free = (
                    self._check_provider_and_overage_unlocked(spec, totals, free_part)
                    if free_part > Decimal("0.0000") or max_delta == Decimal("0.0000")
                    else spent_free
                )
                projected_over = (
                    self._check_provider_and_overage_unlocked(overage_spec, totals, overage_part)
                    if overage_part > Decimal("0.0000")
                    else _quantize(totals.get(overage_spec.provider, "0.0000"))
                )

                if free_part > Decimal("0.0000") or max_delta == Decimal("0.0000"):
                    res_free_id = f"res_{spec.provider}_{uuid.uuid4().hex[:12]}"
                    totals[spec.provider] = str(projected_free)
                    rec_free = {
                        "reservation_id": res_free_id,
                        "provider": spec.provider,
                        "unit": spec.unit,
                        "reserved_amount": str(free_part),
                        "actual_amount": None,
                        "delta": None,
                        "status": "reserved",
                        "operation": operation,
                        "metadata": {**(metadata or {}), "split_id": split_id, "leg": "free_grant"},
                        "created_at": now_ts,
                        "reconciled_at": None,
                    }
                    reservations[res_free_id] = rec_free
                    events.append(
                        {
                            "ts": now_ts,
                            "event_type": "reserve",
                            "reservation_id": res_free_id,
                            "provider": spec.provider,
                            "amount": str(free_part),
                            "new_total": str(projected_free),
                            "hard_cap": str(spec.hard_cap),
                            "unit": spec.unit,
                            "operation": operation,
                            "metadata": rec_free["metadata"],
                        }
                    )
                    created_reservations.append(
                        {
                            "reservation_id": res_free_id,
                            "provider": spec.provider,
                            "reserved_amount": str(free_part),
                        }
                    )

                if overage_part > Decimal("0.0000"):
                    res_over_id = f"res_{overage_spec.provider}_{uuid.uuid4().hex[:12]}"
                    totals[overage_spec.provider] = str(projected_over)
                    rec_over = {
                        "reservation_id": res_over_id,
                        "provider": overage_spec.provider,
                        "unit": overage_spec.unit,
                        "reserved_amount": str(overage_part),
                        "actual_amount": None,
                        "delta": None,
                        "status": "reserved",
                        "operation": operation,
                        "metadata": {**(metadata or {}), "split_id": split_id, "leg": "paid_overage"},
                        "created_at": now_ts,
                        "reconciled_at": None,
                    }
                    reservations[res_over_id] = rec_over
                    events.append(
                        {
                            "ts": now_ts,
                            "event_type": "reserve",
                            "reservation_id": res_over_id,
                            "provider": overage_spec.provider,
                            "amount": str(overage_part),
                            "new_total": str(projected_over),
                            "hard_cap": str(overage_spec.hard_cap),
                            "unit": overage_spec.unit,
                            "operation": operation,
                            "metadata": rec_over["metadata"],
                        }
                    )
                    created_reservations.append(
                        {
                            "reservation_id": res_over_id,
                            "provider": overage_spec.provider,
                            "reserved_amount": str(overage_part),
                        }
                    )

                self._atomic_write(data)
                return {
                    "split_id": split_id,
                    "provider": spec.provider,
                    "overage_provider": overage_spec.provider,
                    "max_amount": str(max_delta),
                    "free_reserved": str(free_part),
                    "overage_reserved": str(overage_part),
                    "reservations": created_reservations,
                }
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def reconcile_split_spend(
        self,
        split_reservation: dict[str, Any],
        actual_amount: Decimal | float | int | str,
        *,
        metadata: dict[str, Any] | None = None,
        allow_overrun: bool = True,
    ) -> dict[str, Any]:
        """Reconcile a split (free-first + overage) reservation atomically against actual spend."""
        actual = _quantize(actual_amount)
        if actual < Decimal("0"):
            raise ValueError(f"Reconcile actual_amount must be non-negative, got {actual}")
        legs = list(split_reservation.get("reservations") or [])
        if not legs:
            raise ValueError("split_reservation contains no reservations to reconcile")

        with open(self._lock_path, "a+", encoding="utf-8") as lock_fh:
            fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX)
            try:
                data = self._read_unlocked()
                reservations = data.setdefault("reservations", {})
                totals = data.setdefault("totals", {})
                events = data.setdefault("events", [])
                now_ts = datetime.now(timezone.utc).isoformat()

                # Allocate actual spend to free-grant leg(s) first, then overage leg(s)
                ordered_legs = sorted(
                    legs,
                    key=lambda item: 1 if item.get("provider") in PAID_GPU_OVERAGE_PROVIDERS else 0,
                )
                remaining_actual = actual
                leg_results: list[dict[str, Any]] = []
                total_reserved = sum(_quantize(leg["reserved_amount"]) for leg in ordered_legs)
                overrun_warnings: list[str] = []

                for idx, leg in enumerate(ordered_legs):
                    res_id = leg["reservation_id"]
                    if res_id not in reservations:
                        raise KeyError(f"Unknown reservation_id {res_id!r}")
                    res_record = reservations[res_id]
                    if res_record.get("status") == "reconciled":
                        raise ValueError(f"Reservation {res_id!r} is already reconciled")
                    spec = self._require_known(res_record["provider"])
                    reserved = _quantize(res_record["reserved_amount"])
                    is_last = idx == len(ordered_legs) - 1
                    if is_last:
                        leg_actual = remaining_actual
                    else:
                        leg_actual = min(remaining_actual, reserved)
                    remaining_actual = _quantize(remaining_actual - leg_actual)
                    delta = _quantize(leg_actual - reserved)
                    overrun_details = self._detect_overrun_unlocked(spec, totals, delta)
                    projected = self._check_provider_and_overage_unlocked(
                        spec, totals, delta, allow_overrun=allow_overrun
                    )
                    totals[spec.provider] = str(projected)

                    merged_meta = dict(res_record.get("metadata") or {})
                    if metadata:
                        merged_meta.update(metadata)
                    overrun_warning: str | None = None
                    if overrun_details:
                        overrun_warning = (
                            f"Post-run overrun recorded on {spec.provider} ({res_id}): "
                            f"actual={leg_actual} > reserved={reserved}, new_total={projected}; {overrun_details}"
                        )
                        _LOG.warning(overrun_warning)
                        overrun_warnings.append(overrun_warning)
                        merged_meta["overrun"] = True
                        merged_meta["overrun_details"] = overrun_details
                        merged_meta["overrun_warning"] = overrun_warning
                        res_record["overrun"] = True
                        res_record["overrun_warning"] = overrun_warning
                    res_record["actual_amount"] = str(leg_actual)
                    res_record["delta"] = str(delta)
                    res_record["status"] = "reconciled"
                    res_record["reconciled_at"] = now_ts
                    res_record["metadata"] = merged_meta

                    refunded = _quantize(max(Decimal("0.0000"), reserved - leg_actual))
                    ev = {
                        "ts": now_ts,
                        "event_type": "reconcile",
                        "reservation_id": res_id,
                        "provider": spec.provider,
                        "reserved_amount": str(reserved),
                        "actual_amount": str(leg_actual),
                        "delta": str(delta),
                        "refunded_amount": str(refunded),
                        "amount": str(delta),
                        "new_total": str(projected),
                        "hard_cap": str(spec.hard_cap),
                        "unit": spec.unit,
                        "operation": res_record.get("operation", ""),
                        "overrun": bool(overrun_details),
                        "overrun_warning": overrun_warning,
                        "metadata": merged_meta,
                    }
                    events.append(ev)
                    leg_results.append(ev)

                self._atomic_write(data)
                return {
                    "split_id": split_reservation.get("split_id"),
                    "total_reserved": str(_quantize(total_reserved)),
                    "total_actual": str(actual),
                    "total_refunded": str(_quantize(max(Decimal("0.0000"), _quantize(total_reserved) - actual))),
                    "overrun": bool(overrun_warnings),
                    "overrun_warnings": overrun_warnings,
                    "legs": leg_results,
                }
            finally:
                fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

    def summary_rows(self) -> list[dict[str, Any]]:
        data = self._read_unlocked()
        totals = data.get("totals", {})
        rows: list[dict[str, Any]] = []
        overage_rem = self.paid_overage_remaining()
        for key, spec in self.specs.items():
            spent = _quantize(totals.get(key, "0.0000"))
            if key in PAID_GPU_OVERAGE_PROVIDERS:
                rem = min(_quantize(spec.hard_cap - spent), overage_rem)
            else:
                rem = _quantize(spec.hard_cap - spent)
            pct = float((spent / spec.hard_cap) * Decimal("100")) if spec.hard_cap > 0 else 0.0
            rows.append(
                {
                    "provider": key,
                    "unit": spec.unit,
                    "spent": str(spent),
                    "hard_cap": str(spec.hard_cap),
                    "remaining_under_cap": str(rem),
                    "free_grant": str(spec.free_grant),
                    "live_judging_reserve": str(spec.live_judging_reserve),
                    "cap_utilization_pct": round(pct, 2),
                }
            )
        return rows


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Inspect or test the CARVEOUT partner credit BudgetGuard ledger.")
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER_PATH, help="Path to spend_ledger.json")
    sub = parser.add_subparsers(dest="cmd")
    sub.add_parser("status", help="Print spend status across all partner grants")
    rec = sub.add_parser("record", help="Record a spend event (enforces hard cap)")
    rec.add_argument("provider", choices=sorted(PROVIDER_SPECS))
    rec.add_argument("amount", type=str)
    rec.add_argument("--operation", required=True)
    args = parser.parse_args(argv)

    guard = BudgetGuard(ledger_path=args.ledger)
    if args.cmd == "record":
        event = guard.record_spend(args.provider, args.amount, operation=args.operation)
        print(json.dumps(event, indent=2))
        return 0

    rows = guard.summary_rows()
    header = f"{'PROVIDER':<14} {'SPENT':>10} {'HARD CAP':>10} {'GRANT':>10} {'UNIT':<14} {'UTIL %':>7}"
    print(header)
    print("-" * len(header))
    for r in rows:
        print(
            f"{r['provider']:<14} {r['spent']:>10} {r['hard_cap']:>10} "
            f"{r['free_grant']:>10} {r['unit']:<14} {r['cap_utilization_pct']:>6.1f}%"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
