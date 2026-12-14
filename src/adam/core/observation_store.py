"""Append-only, hash-chained store of ``Observation`` rows with bitemporal ``as_of`` lookups.

Rows are never rewritten: a re-ingested value (same ``observation_id``) is skipped, and a correction is a new
row naming ``supersedes``. Every row is a ``core.provenance.ledger.ProvenanceRecord`` linked to the previous
one, so ``verify()`` detects edits, deletions and reordering. Two backends share one query engine: JSONL
(``*.jsonl``, diff-friendly) and SQLite (``*.sqlite``/``*.db``, stdlib). Single writer per file.

``as_of(instrument, field, valid_at, known_at, axis=...)`` answers "what was the value at ``valid_at``, as it
was known at ``known_at``":

* ``axis="publication"`` (backtests): a row is known once the source published it (``publication_time``;
  ``issued_time`` for forecasts without one). Rows with no publication time are never known. Rows whose
  ``publication_basis`` is ``inferred`` are excluded unless ``allow_inferred=True``.
* ``axis="system"`` (audit/replay): a row is known once ADAM recorded it (``recorded_time``).

A correction hides the row it supersedes only once the correction itself is known. ``REJECTED`` rows are
never returned, so a ``REJECTED`` correction retracts its target. Among rows for the same ``valid_time`` the most recently known wins (later vintages).
"""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable, Literal, Optional, Protocol

from core.provenance.ledger import ProvenanceRecord
from src.adam.core.observation import EpistemicClass, Observation, PublicationBasis, ValueKind

Axis = Literal["publication", "system"]
_COMPUTED = {"observation_id", "epistemic_class"}


class StoreIntegrityError(ValueError):
    """The chain or a row failed verification, or an append would break an invariant."""


class StoreBackend(Protocol):
    def load(self) -> list[dict[str, Any]]: ...

    def write(self, record: dict[str, Any]) -> None: ...


class JsonlBackend:
    """One ``ProvenanceRecord.as_dict()`` per line; ``path=None`` keeps rows in memory only."""

    def __init__(self, path: Optional[Path] = None) -> None:
        self.path = path
        self._memory: list[dict[str, Any]] = []

    def load(self) -> list[dict[str, Any]]:
        if self.path is None:
            return list(self._memory)
        if not self.path.exists():
            return []
        with self.path.open(encoding="utf-8") as fh:
            return [_parse(line, f"line {n}") for n, line in enumerate(fh, 1) if line.strip()]

    def write(self, record: dict[str, Any]) -> None:
        if self.path is None:
            self._memory.append(record)
            return
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            if _unterminated(self.path):
                fh.write("\n")
            fh.write(json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False) + "\n")


class SqliteBackend:
    """Same records in an ``observations`` table keyed by ``seq``; ``observation_id`` is unique."""

    _DDL = ("CREATE TABLE IF NOT EXISTS observations (seq INTEGER PRIMARY KEY, observation_id TEXT NOT NULL "
            "UNIQUE, record_hash TEXT NOT NULL, record TEXT NOT NULL)")

    def __init__(self, path: Path) -> None:
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(path) as db:
            db.execute(self._DDL)

    def load(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.path) as db:
            return [_parse(record, f"seq {seq}")
                    for seq, record in db.execute("SELECT seq, record FROM observations ORDER BY seq")]

    def write(self, record: dict[str, Any]) -> None:
        event = record["event"]
        with sqlite3.connect(self.path) as db:
            db.execute("INSERT INTO observations VALUES (?, ?, ?, ?)",
                       (event["seq"], event["observation_id"], record["record_hash"],
                        json.dumps(record, sort_keys=True, ensure_ascii=False, allow_nan=False)))


class ObservationStore:
    def __init__(self, backend: Optional[StoreBackend] = None) -> None:
        self.backend = backend or JsonlBackend()
        self._rows, self._hashes, problems = _replay(self.backend)
        if problems:
            raise StoreIntegrityError("; ".join(problems))
        self._ids = {o.observation_id: i for i, o in enumerate(self._rows)}

    @classmethod
    def open(cls, path: str | Path) -> ObservationStore:
        path = Path(path)
        if path.suffix in (".sqlite", ".db"):
            return cls(SqliteBackend(path))
        if path.suffix == ".jsonl":
            return cls(JsonlBackend(path))
        raise ValueError(f"{path}: use a .jsonl, .sqlite or .db path")

    def __len__(self) -> int:
        return len(self._rows)

    def __iter__(self):
        return iter(self._rows)

    @property
    def head(self) -> Optional[str]:
        """Hash of the last row: pin it (e.g. in a publication's provenance) to detect later tampering."""
        return self._hashes[-1] if self._hashes else None

    def append(self, obs: Observation) -> bool:
        """Store ``obs``; False if its ``observation_id`` is already stored (re-ingestion is a no-op)."""
        oid = obs.observation_id
        if oid in self._ids:
            return False
        if obs.supersedes is not None:
            target = self.get(obs.supersedes)
            if target is None:
                raise StoreIntegrityError(f"{oid}: supersedes unknown {obs.supersedes}")
            if (target.instrument_id, target.field) != (obs.instrument_id, obs.field):
                raise StoreIntegrityError(f"{oid}: a correction must keep instrument_id and field")
        event = {"seq": len(self._rows), "observation_id": oid,
                 "observation": obs.model_dump(mode="json", exclude=_COMPUTED)}
        record = ProvenanceRecord(event=event, previous_hash=self.head).as_dict()
        self.backend.write(record)
        self._ids[oid] = len(self._rows)
        self._rows.append(obs)
        self._hashes.append(record["record_hash"])
        return True

    def extend(self, observations: Iterable[Observation]) -> int:
        """Append each row; returns how many were new."""
        return sum(self.append(obs) for obs in observations)

    def get(self, observation_id: str) -> Optional[Observation]:
        index = self._ids.get(observation_id)
        return None if index is None else self._rows[index]

    def verify(self) -> list[str]:
        """Re-read the backend and re-check every hash link and observation id (empty list = intact).
        Also fails when rows this store wrote are gone or replaced (truncation keeps a valid shorter chain)."""
        _, hashes, problems = _replay(self.backend)
        if not problems and hashes[: len(self._hashes)] != self._hashes:
            problems.append(f"backend lost or replaced rows (expected head {self.head})")
        return problems

    def history(self, instrument_id: str, field: str) -> list[Observation]:
        """Every stored row for the series, corrections and superseded rows included, in append order."""
        return [o for o in self._rows if (o.instrument_id, o.field) == (instrument_id, field)]

    def visible(self, instrument_id: str, field: str, known_at: datetime, axis: Axis = "publication",
                kinds: Optional[Iterable[ValueKind | str]] = None, allow_inferred: bool = False) -> list[Observation]:
        """Rows known at ``known_at`` on ``axis``, minus known-superseded and rejected rows, by ``valid_time``."""
        _aware(known_at)
        wanted = None if kinds is None else {ValueKind(k) for k in kinds}
        when = {o.observation_id: _known_time(o, axis, allow_inferred) for o in self.history(instrument_id, field)}
        known = [o for o in self.history(instrument_id, field)
                 if when[o.observation_id] is not None and when[o.observation_id] <= known_at]
        hidden = {o.supersedes for o in known if o.supersedes}
        rows = [o for o in known if o.observation_id not in hidden and o.epistemic_class is not EpistemicClass.REJECTED
                and (wanted is None or o.kind in wanted)]
        order = {o.observation_id: i for i, o in enumerate(self._rows)}
        return sorted(rows, key=lambda o: (o.times.valid_time, when[o.observation_id], order[o.observation_id]))

    def as_of(self, instrument_id: str, field: str, valid_at: datetime, known_at: datetime,
              axis: Axis = "publication", kinds: Optional[Iterable[ValueKind | str]] = None,
              allow_inferred: bool = False) -> Optional[Observation]:
        """Latest row with ``valid_time <= valid_at`` as known at ``known_at`` (None when nothing is known)."""
        _aware(valid_at)
        rows = [o for o in self.visible(instrument_id, field, known_at, axis, kinds, allow_inferred)
                if o.times.valid_time <= valid_at]
        return rows[-1] if rows else None

    def series(self, instrument_id: str, field: str, known_at: datetime, axis: Axis = "publication",
               kinds: Optional[Iterable[ValueKind | str]] = None, allow_inferred: bool = False) -> list[Observation]:
        """One row per ``valid_time`` (the most recently known), as known at ``known_at``."""
        latest: dict[datetime, Observation] = {}
        for obs in self.visible(instrument_id, field, known_at, axis, kinds, allow_inferred):
            latest[obs.times.valid_time] = obs
        return [latest[t] for t in sorted(latest)]



def _parse(text: str, where: str) -> dict[str, Any]:
    try:
        record = json.loads(text)
    except ValueError as exc:
        raise StoreIntegrityError(f"{where}: unreadable record") from exc
    if not isinstance(record, dict) or not isinstance(record.get("event"), dict):
        raise StoreIntegrityError(f"{where}: not a ledger record")
    return record


def _replay(backend: StoreBackend) -> tuple[list[Observation], list[str], list[str]]:
    """Rebuild rows from the backend, stopping at the first damaged record: (rows, record hashes, problems)."""
    rows: list[Observation] = []
    hashes: list[str] = []
    seen: set[str] = set()
    try:
        records = backend.load()
    except (StoreIntegrityError, sqlite3.DatabaseError) as exc:
        return rows, hashes, [str(exc)]
    for seq, record in enumerate(records):
        event, previous = record["event"], record.get("previous_hash")
        digest = ProvenanceRecord(event=event, previous_hash=previous).digest()
        if event.get("seq") != seq or previous != (hashes[-1] if hashes else None) or digest != record.get("record_hash"):
            return rows, hashes, [f"row {seq}: hash chain broken"]
        try:
            obs = Observation.model_validate(event["observation"])
        except (KeyError, TypeError, ValueError) as exc:
            return rows, hashes, [f"row {seq}: invalid observation ({exc.__class__.__name__})"]
        if obs.observation_id != event.get("observation_id") or obs.observation_id in seen:
            return rows, hashes, [f"row {seq}: observation_id mismatch or duplicate"]
        rows.append(obs)
        hashes.append(digest)
        seen.add(obs.observation_id)
    return rows, hashes, []


def _unterminated(path: Path) -> bool:
    """True when a hand-edited file lost its final newline (the next record would join that line)."""
    with path.open("rb") as fh:
        if fh.seek(0, 2) == 0:
            return False
        fh.seek(-1, 2)
        return fh.read(1) != b"\n"


def _aware(value: datetime) -> None:
    if value.tzinfo is None:
        raise ValueError("as_of times must be timezone-aware")


def _known_time(obs: Observation, axis: Axis, allow_inferred: bool) -> Optional[datetime]:
    t = obs.times
    if axis == "system":
        return t.recorded_time
    if axis != "publication":
        raise ValueError(f"unknown axis {axis!r}")
    if t.publication_basis is PublicationBasis.INFERRED and not allow_inferred:
        return None
    return t.publication_time or (t.issued_time if obs.kind is ValueKind.FORECAST else None)
