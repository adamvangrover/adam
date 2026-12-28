"""Append-only price, usage and cost-estimate ledger. Estimates are forecasts, so they are scored against actuals."""

from __future__ import annotations

import fcntl
import json
import math
from datetime import datetime, timezone
from pathlib import Path
from statistics import median
from typing import Annotated, Any, Iterable, Literal, Optional, Union

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, TypeAdapter, model_validator

from core.provenance.ledger import ProvenanceRecord

TOKEN_UNITS = {"input": "usd_per_1m_input_tokens", "cached_input": "usd_per_1m_cached_input_tokens",
               "output": "usd_per_1m_output_tokens"}
Quantity = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class CostLedgerError(ValueError):
    """The ledger is damaged, or a record conflicts with it."""


class _Record(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    at: AwareDatetime


class Price(_Record):
    """``unit`` is the billing unit; one price per item, unit and source is current at a time."""

    record_type: Literal["price"] = "price"
    item: str = Field(min_length=1)
    unit: str = Field(pattern=r"^usd_per_[a-z0-9_]+$")
    usd: Quantity
    label: Literal["observed", "supplied", "estimated"]
    source: str = Field(min_length=1)
    reference: str = Field(min_length=1, description="URL, file or note that shows the price")


class Line(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    item: str
    unit: str
    quantity: Quantity = Field(description="in billing units, e.g. millions of tokens or hours")


class PricedLine(Line):
    usd: Quantity
    usd_low: Quantity
    usd_high: Quantity
    source: str


class Estimate(_Record):
    record_type: Literal["estimate"] = "estimate"
    estimate_id: str = Field(min_length=1)
    category: Literal["inference", "compute", "cloud"]
    workload: str = Field(min_length=1)
    lines: list[PricedLine] = Field(min_length=1)
    calibration_factor: float = Field(gt=0, allow_inf_nan=False)
    label: Literal["estimated"] = "estimated"

    @property
    def raw_usd(self) -> float:
        return math.fsum(line.usd for line in self.lines)

    @property
    def usd(self) -> float:
        return self.raw_usd * self.calibration_factor


class Actual(_Record):
    """``observed`` is a billed amount. ``metered`` is provider-reported usage at list price."""

    record_type: Literal["actual"] = "actual"
    actual_id: str = Field(min_length=1)
    estimate_id: Optional[str] = None
    category: Literal["inference", "compute", "cloud"]
    lines: list[Line] = Field(default_factory=list)
    usd: Quantity
    label: Literal["observed", "metered"]
    reference: str = Field(min_length=1)

    @model_validator(mode="after")
    def _metered_needs_usage(self) -> Actual:
        if self.label == "metered" and not self.lines:
            raise ValueError("a metered actual needs usage lines")
        return self


Record = Annotated[Union[Price, Estimate, Actual], Field(discriminator="record_type")]
_RECORD: TypeAdapter[Any] = TypeAdapter(Record)


class CostLedger:
    """Hash-chained JSONL. Every read verifies the chain."""

    def __init__(self, path: Path) -> None:
        self.path = path

    def _parse(self, text: str) -> tuple[list[Any], str | None]:
        rows, previous = [], None
        for number, raw in enumerate(filter(str.strip, text.splitlines()), start=1):
            try:
                stored = json.loads(raw)
                expected = ProvenanceRecord(event=stored["event"], previous_hash=previous).as_dict()
                record = _RECORD.validate_python(stored["event"])
            except (KeyError, TypeError, ValueError) as exc:
                raise CostLedgerError(f"record {number} is unreadable: {exc}") from exc
            if stored != expected:
                raise CostLedgerError(f"record {number}: hash chain is broken")
            rows.append(record)
            previous = expected["record_hash"]
        return rows, previous

    def records(self) -> list[Any]:
        return self._parse(self.path.read_text(encoding="utf-8"))[0] if self.path.exists() else []

    def append(self, new: Iterable[Any]) -> list[Any]:
        """Add records, skipping prices that have not changed. All are checked before any is written."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a+", encoding="utf-8") as handle:
            fcntl.flock(handle, fcntl.LOCK_EX)
            handle.seek(0)
            rows, previous = self._parse(handle.read())
            added, lines = [], []
            for record in new:
                if self._is_duplicate(rows, record):
                    continue
                stored = ProvenanceRecord(event=record.model_dump(mode="json"), previous_hash=previous).as_dict()
                previous = stored["record_hash"]
                rows.append(record)
                added.append(record)
                lines.append(json.dumps(stored, sort_keys=True, allow_nan=False) + "\n")
            handle.write("".join(lines))
        return added

    @staticmethod
    def _is_duplicate(rows: list[Any], record: Any) -> bool:
        if isinstance(record, Price):
            same = [r for r in rows if isinstance(r, Price) and (r.item, r.unit, r.source) == (record.item, record.unit, record.source)]
            if not same:
                return False
            latest = max(same, key=lambda r: r.at)
            if record.at < latest.at:
                raise CostLedgerError(f"{record.item} already has a later {record.source} price")
            # An unchanged price is re-recorded once a day so its age stays visible.
            return (record.usd, record.label) == (latest.usd, latest.label) and record.at.date() == latest.at.date()
        if isinstance(record, Estimate):
            if any(isinstance(r, Estimate) and r.estimate_id == record.estimate_id for r in rows):
                raise CostLedgerError(f"estimate already exists: {record.estimate_id}")
            return False
        if any(isinstance(r, Actual) and r.actual_id == record.actual_id for r in rows):
            return True
        if record.estimate_id is None:
            return False
        estimate = next((r for r in rows if isinstance(r, Estimate) and r.estimate_id == record.estimate_id), None)
        if estimate is None:
            raise CostLedgerError(f"no such estimate: {record.estimate_id}")
        if record.at < estimate.at or record.category != estimate.category:
            raise CostLedgerError("the actual must come after its estimate and have the same category")
        if any(isinstance(r, Actual) and r.estimate_id == record.estimate_id and r.label == record.label for r in rows):
            raise CostLedgerError(f"estimate already has a {record.label} actual: {record.estimate_id}")
        return False


def current_prices(records: Iterable[Any], as_of: datetime | None = None) -> dict[tuple[str, str], dict[str, Price]]:
    """Latest price per source for each (item, unit)."""
    book: dict[tuple[str, str], dict[str, Price]] = {}
    for row in records:
        if isinstance(row, Price) and (as_of is None or row.at <= as_of):
            sources = book.setdefault((row.item, row.unit), {})
            if row.source not in sources or row.at >= sources[row.source].at:
                sources[row.source] = row
    return book


def preferred(sources: dict[str, Price], priority: list[str]) -> Price:
    return min(sources.values(), key=lambda p: (priority.index(p.source) if p.source in priority else len(priority), p.source))


def price_lines(lines: Iterable[Line], records: Iterable[Any], priority: list[str], as_of: datetime) -> list[PricedLine]:
    book, out = current_prices(records, as_of), []
    for line in lines:
        sources = book.get((line.item, line.unit))
        if not sources:
            raise CostLedgerError(f"no price recorded for {line.item} ({line.unit})")
        best, every = preferred(sources, priority), [p.usd for p in sources.values()]
        out.append(PricedLine(**line.model_dump(), usd=best.usd * line.quantity, usd_low=min(every) * line.quantity,
                              usd_high=max(every) * line.quantity, source=best.source))
    return out


def token_lines(item: str, input_tokens: int, cached_input_tokens: int, output_tokens: int) -> list[Line]:
    if min(input_tokens, cached_input_tokens, output_tokens) < 0 or cached_input_tokens > input_tokens:
        raise CostLedgerError("token counts must not be negative, and cached input is part of input")
    counts = {"input": input_tokens - cached_input_tokens, "cached_input": cached_input_tokens, "output": output_tokens}
    lines = [Line(item=item, unit=TOKEN_UNITS[kind], quantity=count / 1e6) for kind, count in counts.items() if count]
    if not lines:
        raise CostLedgerError("at least one token count must be above zero")
    return lines


def _pairs(records: list[Any], category: str) -> list[tuple[Estimate, Actual]]:
    """Billed amounts take precedence over metered ones. Zero-dollar pairs have no meaningful ratio."""
    actuals: dict[str, Actual] = {}
    for row in records:
        if isinstance(row, Actual) and row.estimate_id and row.category == category:
            if row.estimate_id not in actuals or row.label == "observed":
                actuals[row.estimate_id] = row
    pairs = [(r, actuals[r.estimate_id]) for r in records if isinstance(r, Estimate) and r.estimate_id in actuals]
    return sorted((p for p in pairs if p[0].raw_usd > 0 and p[1].usd > 0), key=lambda p: p[1].at)


def _factor(pairs: list[tuple[Estimate, Actual]]) -> float:
    return math.exp(median(math.log(actual.usd / estimate.raw_usd) for estimate, actual in pairs))


def _mape(errors: list[float]) -> float | None:
    return math.fsum(errors) / len(errors) if errors else None


def score(records: list[Any], category: str, minimum: int) -> dict[str, Any]:
    """Score estimates and test, out of sample, whether scaling by past actual/estimate ratios would have helped."""
    pairs = _pairs(records, category)
    issued = [abs(e.usd - a.usd) / a.usd for e, a in pairs]
    raw_tail, scaled_tail = [], []
    for estimate, actual in pairs:
        known = _pairs([r for r in records if r.at <= estimate.at], category)
        if len(known) >= minimum:
            raw_tail.append(abs(estimate.raw_usd - actual.usd) / actual.usd)
            scaled_tail.append(abs(estimate.raw_usd * _factor(known) - actual.usd) / actual.usd)
    raw, scaled = _mape(raw_tail), _mape(scaled_tail)
    helps = len(scaled_tail) >= minimum and scaled is not None and raw is not None and scaled < raw
    return {
        "category": category, "scored": len(pairs), "billed": sum(a.label == "observed" for _, a in pairs),
        "mean_abs_error_pct": _mape(issued),
        "bias_pct": math.fsum(e.usd - a.usd for e, a in pairs) / math.fsum(a.usd for _, a in pairs) if pairs else None,
        "within_range": sum(sum(x.usd_low for x in e.lines) <= a.usd <= sum(x.usd_high for x in e.lines) for e, a in pairs),
        "holdout_count": len(scaled_tail), "holdout_raw_error_pct": raw, "holdout_calibrated_error_pct": scaled,
        "calibration_factor": _factor(pairs) if helps else 1.0,
    }


def variance(estimate: Estimate, actual: Actual) -> dict[str, float | None]:
    """Split the miss into usage (at the estimate's calibrated prices) and everything else (price, fees)."""
    if not actual.lines:
        return {"total_usd": actual.usd - estimate.usd, "usage_usd": None, "price_usd": None}
    rates = {(x.item, x.unit): (x.usd / x.quantity if x.quantity else 0.0) for x in estimate.lines}
    if any((x.item, x.unit) not in rates for x in actual.lines):
        return {"total_usd": actual.usd - estimate.usd, "usage_usd": None, "price_usd": None}
    at_estimated_prices = estimate.calibration_factor * math.fsum(rates[(x.item, x.unit)] * x.quantity for x in actual.lines)
    return {"total_usd": actual.usd - estimate.usd, "usage_usd": at_estimated_prices - estimate.usd,
            "price_usd": actual.usd - at_estimated_prices}


def utc_now() -> datetime:
    return datetime.now(timezone.utc)
