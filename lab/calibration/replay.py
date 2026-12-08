"""Layer 3 calibration replay (Path B, ADR-004). Replays a frozen case set of historical forecasts with realized
outcomes and derives out-of-sample calibration skill per agent:

* binary cases   — Brier score vs. the in-sample climatological base rate (Brier skill score, BSS);
* continuous     — ensemble CRPS vs. the in-sample climatological ensemble of the same ``target`` (CRPSS).

Cases dated after ``split_as_of`` are scored; the reference uses only earlier cases whose outcome had resolved by
the split (``resolved_as_of``, defaulting to ``as_of``). Skill is computed per scoring rule and continuous target, so
units never mix; weight is the case-weighted mean skill clipped to ``[0, max_weight]``. Duplicate case ids or
duplicate agent forecasts within a case fail the replay. Self-reported confidence is never read: a forecast is a
probability ``p`` or an ``ensemble``; any confidence field is ignored and recorded as a fault.

``schemas/calibration_registry.json`` is a protected asset. ``--write`` replaces its ``agents`` map and
``replay_provenance`` block only when the case set is frozen (``SHA256SUMS``) and its ``epistemic_class`` is allowed
by the registry ``replay`` policy. The harness never touches ``config/trusted_manifest.json``: after Tier 2 review,
run ``uv run adam verify --write-manifest``. Exit codes: 0 PASS, 2 HOLD, 4 FAIL.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import stat
import sys
import tempfile
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

from src.adam.core.adapters.local import FileHaltLatch
from src.adam.core.consensus import REGISTRY, load_registry

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIDENCE_KEYS = ("confidence", "self_reported_confidence", "conviction", "confidence_score")
PASS, HOLD, FAIL = 0, 2, 4


class ReplayError(RuntimeError):
    """The case set is not frozen or is malformed (Layer 0 FAIL)."""


def brier(p: float, outcome: float) -> float:
    return (p - outcome) ** 2


def crps_ensemble(members: Sequence[float], outcome: float) -> float:
    """CRPS of an ensemble: E|X - y| - 0.5 E|X - X'| (Gneiting & Raftery 2007, eq. 20)."""
    n = len(members)
    spread = sum(abs(a - b) for a in members for b in members) / (2 * n * n)
    return sum(abs(x - outcome) for x in members) / n - spread


def load_frozen_cases(path: Path) -> tuple[dict[str, Any], str]:
    """Return ``(case_set, sha256)``; the file digest must match its sibling ``SHA256SUMS`` entry."""
    sums = path.parent / "SHA256SUMS"
    if not path.is_file() or not sums.is_file():
        raise ReplayError(f"case set is not frozen (missing file or SHA256SUMS): {path}")
    raw = path.read_bytes()  # read once: the digest always covers the bytes that are parsed
    digest = hashlib.sha256(raw).hexdigest()
    pinned = {name.strip(): d for d, _, name in
              (line.partition("  ") for line in sums.read_text(encoding="utf-8").splitlines() if line.strip())}
    if pinned.get(path.name) != digest:
        raise ReplayError(f"frozen digest mismatch for {path.name}")
    case_set = json.loads(raw.decode("utf-8"), parse_constant=_reject_constant)
    if not isinstance(case_set, dict) or not isinstance(case_set.get("cases"), list) or not case_set.get("split_as_of"):
        raise ReplayError(f"{path.name}: expected an object with 'cases' and 'split_as_of'")
    return case_set, digest


def _reject_constant(name: str) -> float:
    raise ReplayError(f"non-finite JSON constant {name}")


def _finite(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ReplayError(f"{what}: expected a finite number, got {value!r}")
    return float(value)


def _references(cases: Sequence[Mapping[str, Any]], split: str) -> tuple[float, dict[str, list[float]]]:
    """Climatology known at the split: binary base rate (0.5 when unseen) and per-target outcome ensembles."""
    binary, ensembles = [], defaultdict(list)
    for case in cases:
        if str(case["as_of"]) > split or str(case.get("resolved_as_of", case["as_of"])) > split:
            continue
        outcome = _outcome(case)
        if case.get("kind") == "binary":
            binary.append(outcome)
        else:
            ensembles[str(case.get("target"))].append(outcome)
    return (sum(binary) / len(binary) if binary else 0.5), dict(ensembles)


def _outcome(case: Mapping[str, Any]) -> float:
    cid, kind = case.get("case_id"), case.get("kind")
    if kind not in ("binary", "continuous"):
        raise ReplayError(f"{cid}: unknown kind {kind!r}")
    outcome = _finite(case.get("outcome"), f"{cid}.outcome")
    if kind == "binary" and outcome not in (0.0, 1.0):
        raise ReplayError(f"{cid}: binary outcome must be 0 or 1")
    return outcome


def _forecasts(case: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    cid, forecasts = case.get("case_id"), case.get("forecasts", [])
    if not isinstance(forecasts, list) or not all(isinstance(f, dict) for f in forecasts):
        raise ReplayError(f"{cid}: forecasts must be a list of objects")
    for forecast in forecasts:
        agent = forecast.get("agent_id")
        if not isinstance(agent, str) or not agent.strip():
            raise ReplayError(f"{cid}: every forecast needs a non-empty string agent_id")
    return forecasts


def _score_case(case: Mapping[str, Any], base_rate: float, ensembles: Mapping[str, list[float]],
                totals: dict, faults: list) -> None:
    cid, kind = case.get("case_id"), case.get("kind")
    outcome = _outcome(case)
    forecasts = _forecasts(case)  # validated even when the case cannot be scored
    target = str(case.get("target"))
    if kind == "binary":
        reference, rule, key = brier(base_rate, outcome), "brier", "brier"
    elif kind == "continuous" and ensembles.get(target):
        reference, rule, key = crps_ensemble(ensembles[target], outcome), "crps", f"crps:{target}"
    elif kind == "continuous":
        faults.append({"case_id": cid, "fault": "no_in_sample_reference"})
        return
    seen: set[str] = set()
    for forecast in forecasts:
        agent = forecast["agent_id"]
        if agent in seen:
            raise ReplayError(f"{cid}: duplicate forecast for agent {agent!r}")
        seen.add(agent)
        if any(key in forecast for key in CONFIDENCE_KEYS):
            faults.append({"case_id": cid, "agent_id": agent, "fault": "self_reported_confidence_ignored"})
        if rule == "brier" and "p" in forecast:
            p = _finite(forecast["p"], f"{cid}/{agent}.p")
            if not 0.0 <= p <= 1.0:
                raise ReplayError(f"{cid}/{agent}: p outside [0, 1]")
            score = brier(p, outcome)
        elif rule == "crps" and forecast.get("ensemble"):
            score = crps_ensemble([_finite(x, f"{cid}/{agent}.ensemble") for x in forecast["ensemble"]], outcome)
        else:
            faults.append({"case_id": cid, "agent_id": agent, "fault": f"no_{rule}_forecast"})
            continue
        t = totals[agent][key]
        t[0], t[1], t[2] = t[0] + score, t[1] + reference, t[2] + 1


def replay(case_set: Mapping[str, Any], digest: str, policy: Mapping[str, Any]) -> dict[str, Any]:
    """Score out-of-sample cases; return the report including the proposed ``agents`` registry map."""
    split = str(case_set["split_as_of"])
    cases = sorted(case_set["cases"], key=lambda c: (str(c.get("as_of")), str(c.get("case_id"))))
    if any("as_of" not in c for c in cases):
        raise ReplayError("every case needs an as_of date")
    ids = [c.get("case_id") for c in cases]
    if len(set(ids)) != len(ids):
        raise ReplayError("duplicate case_id in case set")
    base_rate, ensembles = _references(cases, split)
    totals: dict = defaultdict(lambda: defaultdict(lambda: [0.0, 0.0, 0]))
    faults: list = []
    for case in cases:
        if str(case["as_of"]) > split:
            _score_case(case, base_rate, ensembles, totals, faults)
    min_cases, max_weight = int(policy["min_oos_cases"]), float(policy["max_weight"])
    agents, scores = {}, {}
    for agent in sorted(totals):
        skills = {key: (1.0 - s / r if r > 0 else 0.0, n) for key, (s, r, n) in sorted(totals[agent].items())}
        n_oos = sum(n for _, n in skills.values())
        skill = sum(k * n for k, n in skills.values()) / n_oos
        weight = round(min(max_weight, max(0.0, skill)), 6)
        entry = {"oos_cases": n_oos, "skill": round(skill, 6),
                 "skills": {key: round(k, 6) for key, (k, _) in skills.items()}}
        scores[agent] = {**entry, "weight": weight, "eligible": n_oos >= min_cases}
        if n_oos >= min_cases and weight > 0:
            agents[agent] = {"weight": weight, "calibration": {**entry, "case_set_sha256": digest}}
    return {
        "case_set_id": case_set.get("case_set_id"),
        "case_set_sha256": digest,
        "epistemic_class": case_set.get("epistemic_class"),
        "split_as_of": split,
        "in_sample_cases": sum(1 for c in cases if str(c["as_of"]) <= split),
        "out_of_sample_cases": sum(1 for c in cases if str(c["as_of"]) > split),
        "scores": scores,
        "agents": agents,
        "faults": faults,
    }


def writable(case_set: Mapping[str, Any], policy: Mapping[str, Any]) -> list[str]:
    """Reasons the registry must not be updated from this case set (empty = allowed)."""
    reasons = []
    cls = case_set.get("epistemic_class")
    if cls not in policy.get("allowed_epistemic_classes", []):
        reasons.append(f"epistemic_class {cls!r} not in replay policy allowed_epistemic_classes")
    if cls == "OBSERVED" and not str(case_set.get("canonical_uri", "")).startswith("https://"):
        reasons.append("OBSERVED case set requires an https:// canonical_uri")
    return reasons


def write_registry(report: Mapping[str, Any], registry: Mapping[str, Any], path: Path) -> dict[str, Any]:
    updated = {**registry, "agents": report["agents"], "replay_provenance": {
        "harness": "lab/calibration/replay.py",
        "case_set_id": report["case_set_id"],
        "case_set_sha256": report["case_set_sha256"],
        "epistemic_class": report["epistemic_class"],
        "split_as_of": report["split_as_of"],
        "out_of_sample_cases": report["out_of_sample_cases"],
    }}
    # Unique O_EXCL temp file (never follows a planted symlink, never shared by concurrent writers), then an
    # atomic replace: a failed write never leaves a truncated registry.
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        os.fchmod(fd, stat.S_IMODE(path.stat().st_mode) if path.exists() else 0o644)  # keep shared read access
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(json.dumps(updated, indent=2, ensure_ascii=False) + "\n")
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return updated


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="lab.calibration.replay", description=__doc__.split("\n\n")[0])
    parser.add_argument("--cases", type=Path, required=True, help="frozen case set JSON (sibling SHA256SUMS)")
    parser.add_argument("--registry", type=Path, default=REGISTRY, help="calibration registry to update")
    parser.add_argument("--write", action="store_true", help="write weights into the registry (protected asset)")
    args = parser.parse_args(argv)
    latch = FileHaltLatch(REPO_ROOT / ".adam_halt")
    if latch.is_halted():
        print(f"replay: HOLD — {latch.reason()}", file=sys.stderr)
        return HOLD
    try:
        registry = load_registry(args.registry)
        policy = registry["replay"]
        case_set, digest = load_frozen_cases(args.cases)
        report = replay(case_set, digest, policy)
    except (ReplayError, KeyError, ValueError, OSError) as exc:
        print(json.dumps({"status": "FAIL", "error": f"{type(exc).__name__}: {exc}"}))
        return FAIL
    blocked = writable(case_set, policy)
    status = "HOLD" if blocked else "PASS"
    if args.write and not blocked:
        write_registry(report, registry, args.registry)
        print(f"replay: wrote {args.registry}. Protected asset: Tier 2 sign-off, then "
              "`uv run adam verify --write-manifest`.", file=sys.stderr)
    print(json.dumps({"status": status, "write_blocked": blocked, **report}, indent=2, sort_keys=True))
    return HOLD if blocked else PASS


if __name__ == "__main__":
    sys.exit(main())
