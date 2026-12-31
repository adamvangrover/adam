#!/usr/bin/env python3
"""Manual Root Drop-In Publishing & Shard Ingest Pipeline (ADAM OS v30.next).

Accepts standalone ``.html`` terminals or ``.json`` shards dropped into the repository
root (or an optional ``dropin/`` folder), validates them with stdlib ``html.parser`` /
JSON schema rules and strict path confinement, computes POSIX + AFOS parity SHA-256
digests, stamps W3C PROV-O JSON-LD (``as_of_time`` vs ``known_at_time``), archives into
``workstation/shards/`` or ``data/publications/html/<slug>.html`` (compiled to
``_site/publications/<slug>.html``), registers under ``daily|weekly|quarterly`` in
``data/publications/cadence_registry.json``, optionally rebuilds Pages via
``scripts/build_pages_site.py``, and emits a Layer 0 ``PASS`` / ``HOLD`` / ``FAIL`` receipt.

Pure Python 3 standard library only.

Exit codes:
    0 PASS  Validated, sealed, archived, registered, and built cleanly.
    2 HOLD  Kill latch active (``.adam_halt`` / ``ADAM_HALT_FILE``) or no drop-in files found.
    4 FAIL  Safety, schema, path-confinement, or Pages build violation.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]

PASS, HOLD, FAIL = 0, 2, 4
VALID_CADENCES = ("daily", "weekly", "quarterly")
CANONICAL_EPISTEMIC_TAGS = ("LIVE_OBSERVED", "STRESS_SIM_TAIL", "FEED_REQ", "API_HYDRATE")
ALLOWED_EDITORIAL_TAGS = (
    "[OBSERVED]",
    "[CALCULATED]",
    "[MODEL EST.]",
    "[PENDING]",
    "[REJECTED]",
    "[REFRESHED]",
    "[REWRITTEN]",
    "[ERRATA]",
    "[ARCHIVED]",
    "[STALE-DATA]",
    "[CONNECTED]",
)

# Canonical root files that must never be swept as drop-ins when scanning repo root
PROTECTED_ROOT_FILES = frozenset(
    {
        "adam.manifest.json",
        "machine_index.json",
        "package.json",
        "package-lock.json",
        "mcp.json",
        "tsconfig.json",
        "index.html",
        "index_v30_1.html",
        "adam_os_v31_1_portal.html",
        "404.html",
    }
)

FORBIDDEN_HTML_TAGS = frozenset({"iframe", "object", "embed", "applet", "base", "frameset", "frame"})
DANGEROUS_URI_PREFIXES = ("javascript:", "vbscript:", "data:text/html")
UNSAFE_JS_PATTERNS = (
    ("eval(", "unsafe dynamic eval() call in inline script"),
    ("new Function(", "unsafe dynamic Function() constructor in inline script"),
    ("document.write(", "unsafe document.write() call in inline script"),
)
ISO_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(T\d{2}:\d{2}:\d{2}(\.\d+)?(Z|[+-]\d{2}:\d{2}))?$")


def compute_parity_digests(raw_bytes: bytes) -> tuple[str, str]:
    """Return ``(posix_sha256, afos_parity_sha256)`` for ``raw_bytes``.

    - ``posix_sha256`` matches ``sha256sum`` over exact file bytes.
    - ``afos_parity_sha256`` normalizes CRLF/CR to LF and strips leading/trailing whitespace.
    """
    posix_sha = hashlib.sha256(raw_bytes).hexdigest()
    normalized = raw_bytes.decode("utf-8").replace("\r\n", "\n").replace("\r", "\n").strip()
    afos_sha = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    return posix_sha, afos_sha


def _check_kill_latch(repo: Path) -> Path | None:
    env_halt = os.environ.get("ADAM_HALT_FILE", "").strip()
    halt_path = Path(env_halt) if env_halt else (repo / ".adam_halt")
    return halt_path if halt_path.exists() else None


def resolve_confined_path(repo: Path, raw_path: str | Path) -> Path:
    """Resolve ``raw_path`` strictly inside ``repo``; raise ValueError on traversal or escape."""
    raw_str = str(raw_path)
    if not raw_str or "\x00" in raw_str:
        raise ValueError(f"Invalid path: {raw_path!r}")
    p = Path(raw_str)
    if ".." in p.parts:
        raise ValueError(f"Path traversal forbidden: {raw_path!r}")
    repo_r = repo.resolve()
    candidate = (p if p.is_absolute() else (repo_r / p)).resolve()
    if not candidate.is_relative_to(repo_r):
        raise ValueError(f"Path escapes repository root: {raw_path!r}")
    return candidate


def slugify(name: str) -> str:
    """Convert a filename stem into a deterministic lowercase publication slug."""
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "-", name).strip("-").lower()
    if not cleaned:
        raise ValueError(f"Cannot derive valid slug from {name!r}")
    return cleaned


class _HtmlSafetyInspector(HTMLParser):
    """Stdlib HTMLParser safety validator (no regex-based HTML/script stripping)."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.errors: list[str] = []
        self.title_parts: list[str] = []
        self.has_main: bool = False
        self.has_jsonld: bool = False
        self.editorial_tag: str | None = None
        self.canonical_tag: str | None = None
        self._in_title: bool = False
        self._in_script: bool = False
        self._script_type: str = ""
        self._script_buf: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        t = tag.lower()
        attr_map = {k.lower(): (v or "") for k, v in attrs}

        if t in FORBIDDEN_HTML_TAGS:
            self.errors.append(f"Forbidden HTML tag <{t}> detected")

        if t == "main" or attr_map.get("role", "").lower() == "main":
            self.has_main = True

        if t == "title":
            self._in_title = True

        for attr_name, attr_val in attr_map.items():
            if attr_name.startswith("on"):
                self.errors.append(f"Inline event handler attribute '{attr_name}' forbidden on <{t}>")
            if attr_name in ("href", "src", "action", "formaction"):
                v_low = attr_val.strip().lower()
                if any(v_low.startswith(pref) for pref in DANGEROUS_URI_PREFIXES):
                    self.errors.append(f"Dangerous URI scheme in {attr_name}='{attr_val[:40]}' on <{t}>")
            if attr_name == "data-afos-tag" and attr_val.strip():
                val = attr_val.strip()
                if val not in CANONICAL_EPISTEMIC_TAGS:
                    self.errors.append(
                        f"Invalid canonical data-afos-tag={val!r}; expected one of {CANONICAL_EPISTEMIC_TAGS}"
                    )
                elif self.canonical_tag is None:
                    self.canonical_tag = val
            if attr_name == "data-editorial-tag" and attr_val.strip() and self.editorial_tag is None:
                self.editorial_tag = attr_val.strip()

        if t == "script":
            src = attr_map.get("src", "").strip().lower()
            if src.startswith(("http://", "https://", "//")):
                self.errors.append(f"External script dependency forbidden in standalone drop-in: {src[:60]}")
            self._in_script = True
            self._script_type = attr_map.get("type", "").strip().lower()
            self._script_buf = []
            if self._script_type == "application/ld+json":
                self.has_jsonld = True

        if t == "link":
            href = attr_map.get("href", "").strip().lower()
            rel = attr_map.get("rel", "").strip().lower()
            if rel == "stylesheet" and href.startswith(("http://", "https://", "//")):
                self.errors.append(f"External stylesheet forbidden in standalone drop-in: {href[:60]}")

        if t == "form":
            action = attr_map.get("action", "").strip().lower()
            if action.startswith(("http://", "https://", "//")):
                self.errors.append(f"External form submission action forbidden: {action[:60]}")

    def handle_endtag(self, tag: str) -> None:
        t = tag.lower()
        if t == "title":
            self._in_title = False
        elif t == "script" and self._in_script:
            body = "".join(self._script_buf)
            if self._script_type in ("", "text/javascript", "application/javascript", "module"):
                for needle, reason in UNSAFE_JS_PATTERNS:
                    if needle in body:
                        self.errors.append(reason)
            elif self._script_type in ("application/json", "application/ld+json"):
                try:
                    json.loads(body)
                except json.JSONDecodeError as exc:
                    self.errors.append(f"Malformed JSON in <script type='{self._script_type}'>: {exc}")
            self._in_script = False
            self._script_type = ""
            self._script_buf = []

    def handle_data(self, data: str) -> None:
        if self._in_title:
            self.title_parts.append(data)
        if self._in_script:
            self._script_buf.append(data)


def validate_html_safety(html_text: str) -> tuple[list[str], dict[str, Any]]:
    """Validate standalone HTML via stdlib ``HTMLParser``. Returns ``(errors, meta)``."""
    inspector = _HtmlSafetyInspector()
    inspector.feed(html_text)
    inspector.close()

    errors = list(inspector.errors)
    title = "".join(inspector.title_parts).strip()
    if not title:
        errors.append("Missing non-empty <title> element")
    if not inspector.has_main:
        errors.append("Missing HTML5 <main> landmark (or role='main')")

    return errors, {
        "title": title,
        "has_jsonld": inspector.has_jsonld,
        "canonical_epistemic_tag": inspector.canonical_tag or "LIVE_OBSERVED",
        "editorial_tag": inspector.editorial_tag or "[OBSERVED]",
    }


def validate_shard_json(data: Any) -> list[str]:
    """Validate a JSON shard payload against AFOS bitemporal & epistemic invariants."""
    errors: list[str] = []
    if not isinstance(data, dict):
        return ["Shard root must be a JSON object"]

    for req in ("shard_id", "schema_version", "as_of_time", "known_at_time"):
        val = data.get(req)
        if not isinstance(val, str) or not val.strip():
            errors.append(f"Missing required string field '{req}'")

    for ts_key in ("as_of_time", "known_at_time"):
        val = data.get(ts_key)
        if isinstance(val, str) and val.strip() and not ISO_TS_RE.match(val.strip()):
            errors.append(f"Invalid ISO-8601 timestamp in '{ts_key}': {val!r}")

    data_keys = ("listed_2026", "issuers", "items", "records", "pipeline_2027", "stack_benchmarks")
    if not any(isinstance(data.get(k), list) and len(data[k]) > 0 for k in data_keys):
        errors.append(f"Shard must include at least one non-empty data list among {data_keys}")

    canon = data.get("canonical_epistemic_tag")
    if canon is not None and canon not in CANONICAL_EPISTEMIC_TAGS:
        errors.append(f"Invalid canonical_epistemic_tag={canon!r}; expected one of {CANONICAL_EPISTEMIC_TAGS}")

    ed = data.get("epistemic_tag")
    if ed is not None:
        normalized_ed = ed if str(ed).startswith("[") else f"[{ed}]"
        if normalized_ed not in ALLOWED_EDITORIAL_TAGS:
            errors.append(f"Unsupported editorial epistemic_tag={ed!r}")

    return errors


def build_prov_sidecar(
    *,
    artifact_rel_path: str,
    cadence: str,
    as_of_time: str,
    known_at_time: str,
    posix_sha256: str,
    afos_parity_sha256: str,
    canonical_epistemic_tag: str = "LIVE_OBSERVED",
    editorial_tag: str = "[OBSERVED]",
    jsonlogic_version: str = "pdil_v30.next.2026-11-25",
    source_filename: str = "",
) -> dict[str, Any]:
    """Build W3C PROV-O JSON-LD sidecar with bitemporal timestamps and dual SHA-256 parity."""
    return {
        "@context": {
            "@vocab": "https://schema.org/",
            "prov": "http://www.w3.org/ns/prov#",
        },
        "@type": ["Dataset", "prov:Entity"],
        "record_type": "afos_dropin_assurance_seal",
        "schema_version": "afos-bitemporal-v1.0",
        "jsonLogic_version": jsonlogic_version,
        "cadence": cadence,
        "target_path": artifact_rel_path,
        "source_filename": source_filename,
        "as_of_time": as_of_time,
        "known_at_time": known_at_time,
        "canonical_epistemic_tag": canonical_epistemic_tag,
        "editorial_tag": editorial_tag,
        "materiality_tier": 2,
        "digests": {
            "artifact_posix_sha256": posix_sha256,
            "artifact_afos_parity_sha256": afos_parity_sha256,
        },
    }


def _stamp_html_prov_jsonld(html_text: str, prov_doc: dict[str, Any]) -> str:
    """Inject a W3C PROV-O JSON-LD block into ``<head>`` if none is present."""
    block = (
        '  <script type="application/ld+json">\n'
        + json.dumps(prov_doc, indent=2, sort_keys=True).replace("</", "<\\/")
        + "\n  </script>\n"
    )
    lower = html_text.lower()
    idx = lower.find("</head>")
    if idx != -1:
        return html_text[:idx] + block + html_text[idx:]
    return block + html_text


def _update_shard_manifest(shards_dir: Path, filename: str, posix_sha: str) -> Path:
    manifest_path = shards_dir / "manifest.sha256"
    entries: dict[str, str] = {}
    if manifest_path.is_file():
        for line in manifest_path.read_text(encoding="utf-8").splitlines():
            parts = line.strip().split(None, 1)
            if len(parts) == 2:
                entries[parts[1].strip()] = parts[0].strip()
    entries[filename] = posix_sha
    ordered = [f"{entries[k]}  {k}" for k in sorted(entries)]
    manifest_path.write_text("\n".join(ordered) + "\n", encoding="utf-8")
    return manifest_path


def _register_cadence_entry(repo: Path, cadence: str, entry: dict[str, Any]) -> Path:
    reg_path = repo / "data" / "publications" / "cadence_registry.json"
    reg_path.parent.mkdir(parents=True, exist_ok=True)
    if reg_path.is_file():
        reg = json.loads(reg_path.read_text(encoding="utf-8"))
    else:
        reg = {
            "schema_version": "afos-cadence-registry-v1.0",
            "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "cadences": {"daily": [], "weekly": [], "quarterly": []},
        }
    cadences = reg.setdefault("cadences", {"daily": [], "weekly": [], "quarterly": []})
    for slot in VALID_CADENCES:
        cadences.setdefault(slot, [])
        # Remove stale duplicate of same slug across slots before re-registering
        cadences[slot] = [x for x in cadences[slot] if x.get("slug") != entry["slug"]]
    cadences[cadence].insert(0, entry)
    reg["updated_at"] = entry.get("known_at_time") or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    reg_path.write_text(json.dumps(reg, indent=2) + "\n", encoding="utf-8")
    return reg_path


def discover_dropin_files(repo: Path) -> list[Path]:
    """Scan repo root and optional ``dropin/`` directory for candidate drop-in artifacts."""
    found: list[Path] = []
    for p in sorted(repo.iterdir()):
        if p.is_file() and p.suffix.lower() in (".html", ".json") and p.name not in PROTECTED_ROOT_FILES:
            found.append(p)
    dropin_dir = repo / "dropin"
    if dropin_dir.is_dir():
        for p in sorted(dropin_dir.iterdir()):
            if p.is_file() and p.suffix.lower() in (".html", ".json"):
                found.append(p)
    return found


def ingest_file(
    repo: Path,
    src_path: Path,
    *,
    cadence: str,
    as_of_time: str | None = None,
    keep_source: bool = False,
) -> dict[str, Any]:
    """Validate, seal, archive, and register a single ``.html`` or ``.json`` drop-in."""
    if cadence not in VALID_CADENCES:
        raise ValueError(f"Unsupported cadence {cadence!r}; expected one of {VALID_CADENCES}")

    confined = resolve_confined_path(repo, src_path)
    if not confined.is_file():
        raise FileNotFoundError(f"Drop-in file not found: {src_path}")

    suffix = confined.suffix.lower()
    if suffix not in (".html", ".json"):
        raise ValueError(f"Unsupported drop-in file type '{suffix}'; only .html and .json are allowed")

    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    raw_bytes = confined.read_bytes()
    raw_text = raw_bytes.decode("utf-8")

    if suffix == ".json":
        try:
            payload = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid JSON syntax in {confined.name}: {exc}") from exc

        errors = validate_shard_json(payload)
        if errors:
            raise ValueError("JSON shard validation failed: " + "; ".join(errors))

        shards_dir = repo / "workstation" / "shards"
        shards_dir.mkdir(parents=True, exist_ok=True)
        canonical_text = json.dumps(payload, indent=2) + "\n"
        canonical_bytes = canonical_text.encode("utf-8")
        posix_sha, afos_sha = compute_parity_digests(canonical_bytes)

        dest = shards_dir / confined.name
        dest.write_bytes(canonical_bytes)
        _update_shard_manifest(shards_dir, dest.name, posix_sha)

        prov = build_prov_sidecar(
            artifact_rel_path=f"workstation/shards/{dest.name}",
            cadence=cadence,
            as_of_time=as_of_time or str(payload["as_of_time"]),
            known_at_time=now_iso,
            posix_sha256=posix_sha,
            afos_parity_sha256=afos_sha,
            canonical_epistemic_tag=str(payload.get("canonical_epistemic_tag", "LIVE_OBSERVED")),
            editorial_tag=str(payload.get("epistemic_tag", "[OBSERVED]")),
            jsonlogic_version=str(payload.get("jsonLogic_version", "pdil_v30.next.2026-11-25")),
            source_filename=confined.name,
        )
        prov_dest = shards_dir / f"{dest.stem}.prov.jsonld"
        prov_dest.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

        slug = slugify(dest.stem)
        entry = {
            "slug": slug,
            "title": str(payload.get("title") or payload.get("shard_id") or dest.stem),
            "kind": "json_shard",
            "shard_path": f"workstation/shards/{dest.name}",
            "path": f"workstation/shards/{dest.name}",
            "url": f"/adam/workstation/shards/{dest.name}",
            "as_of_time": prov["as_of_time"],
            "known_at_time": now_iso,
            "epistemic_tag": prov["canonical_epistemic_tag"],
            "editorial_tag": prov["editorial_tag"],
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
        }
        _register_cadence_entry(repo, cadence, entry)
        if not keep_source and confined.resolve() != dest.resolve():
            confined.unlink()
        return {
            "status": "PASS",
            "kind": "json_shard",
            "cadence": cadence,
            "slug": slug,
            "destination": str(dest.relative_to(repo.resolve())),
            "prov_sidecar": str(prov_dest.relative_to(repo.resolve())),
            "artifact_posix_sha256": posix_sha,
            "artifact_afos_parity_sha256": afos_sha,
            "as_of_time": prov["as_of_time"],
            "known_at_time": now_iso,
        }

    # Standalone HTML terminal path
    errors, meta = validate_html_safety(raw_text)
    if errors:
        raise ValueError("HTML safety validation failed: " + "; ".join(errors))

    slug = slugify(confined.stem)
    pubs_html_dir = repo / "data" / "publications" / "html"
    pubs_html_dir.mkdir(parents=True, exist_ok=True)
    dest = pubs_html_dir / f"{slug}.html"

    effective_as_of = as_of_time or now_iso
    posix_pre, afos_pre = compute_parity_digests(raw_bytes)
    prov = build_prov_sidecar(
        artifact_rel_path=f"publications/{slug}.html",
        cadence=cadence,
        as_of_time=effective_as_of,
        known_at_time=now_iso,
        posix_sha256=posix_pre,
        afos_parity_sha256=afos_pre,
        canonical_epistemic_tag=meta["canonical_epistemic_tag"],
        editorial_tag=meta["editorial_tag"],
        source_filename=confined.name,
    )

    final_html = raw_text if meta["has_jsonld"] else _stamp_html_prov_jsonld(raw_text, prov)
    final_bytes = final_html.encode("utf-8")
    posix_sha, afos_sha = compute_parity_digests(final_bytes)
    prov["digests"]["artifact_posix_sha256"] = posix_sha
    prov["digests"]["artifact_afos_parity_sha256"] = afos_sha

    dest.write_bytes(final_bytes)
    prov_dest = pubs_html_dir / f"{slug}.prov.jsonld"
    prov_dest.write_text(json.dumps(prov, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    entry = {
        "slug": slug,
        "title": meta["title"],
        "kind": "html_terminal",
        "source_path": f"data/publications/html/{slug}.html",
        "path": f"publications/{slug}.html",
        "url": f"/adam/publications/{slug}.html",
        "as_of_time": effective_as_of,
        "known_at_time": now_iso,
        "epistemic_tag": meta["canonical_epistemic_tag"],
        "editorial_tag": meta["editorial_tag"],
        "artifact_posix_sha256": posix_sha,
        "artifact_afos_parity_sha256": afos_sha,
    }
    _register_cadence_entry(repo, cadence, entry)
    if not keep_source and confined.resolve() != dest.resolve():
        confined.unlink()
    return {
        "status": "PASS",
        "kind": "html_terminal",
        "cadence": cadence,
        "slug": slug,
        "destination": str(dest.relative_to(repo.resolve())),
        "published_url": f"/adam/publications/{slug}.html",
        "prov_sidecar": str(prov_dest.relative_to(repo.resolve())),
        "artifact_posix_sha256": posix_sha,
        "artifact_afos_parity_sha256": afos_sha,
        "as_of_time": effective_as_of,
        "known_at_time": now_iso,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate, seal, archive, and cadence-register drop-in HTML terminals or JSON shards."
    )
    parser.add_argument(
        "--cadence",
        required=True,
        choices=VALID_CADENCES,
        help="Target publication cadence slot in _site/site_map.json.",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory (defaults to current ADAM repo).",
    )
    parser.add_argument(
        "--as-of-time",
        default=None,
        help="Optional ISO-8601 as_of_time override for PROV-O stamping.",
    )
    parser.add_argument(
        "--keep-source",
        action="store_true",
        help="Keep the original drop-in file in place instead of moving it.",
    )
    parser.add_argument(
        "--skip-build",
        action="store_true",
        help="Skip invoking scripts/build_pages_site.py after archiving.",
    )
    parser.add_argument(
        "files",
        nargs="*",
        help="Specific drop-in file path(s) inside repo root or dropin/. If omitted, scans both.",
    )
    args = parser.parse_args(argv)

    repo = args.repo_root.resolve()
    halt_path = _check_kill_latch(repo)
    if halt_path is not None:
        receipt = {
            "layer0_verdict": "HOLD",
            "exit_code": HOLD,
            "reason": f"Kill latch active: {halt_path}",
            "ingested": [],
        }
        print(json.dumps(receipt, indent=2))
        return HOLD

    targets = [Path(f) for f in args.files] if args.files else discover_dropin_files(repo)
    if not targets:
        receipt = {
            "layer0_verdict": "HOLD",
            "exit_code": HOLD,
            "reason": "No drop-in .html or .json files found in repo root or dropin/.",
            "ingested": [],
        }
        print(json.dumps(receipt, indent=2))
        return HOLD

    ingested: list[dict[str, Any]] = []
    try:
        for t in targets:
            res = ingest_file(
                repo,
                t,
                cadence=args.cadence,
                as_of_time=args.as_of_time,
                keep_source=args.keep_source,
            )
            ingested.append(res)
    except (ValueError, FileNotFoundError, OSError) as exc:
        receipt = {
            "layer0_verdict": "FAIL",
            "exit_code": FAIL,
            "reason": str(exc),
            "ingested": ingested,
        }
        print(json.dumps(receipt, indent=2))
        return FAIL

    pages_build_rc: int | None = None
    if not args.skip_build:
        builder = repo / "scripts" / "build_pages_site.py"
        if builder.is_file():
            proc = subprocess.run(
                [sys.executable, str(builder), "--out", str(repo / "_site"), "--skip-npm", "--deterministic"],
                cwd=repo,
                capture_output=True,
                text=True,
            )
            pages_build_rc = proc.returncode
            if proc.returncode != 0:
                receipt = {
                    "layer0_verdict": "FAIL" if proc.returncode == FAIL else "HOLD",
                    "exit_code": proc.returncode if proc.returncode in (HOLD, FAIL) else FAIL,
                    "reason": f"scripts/build_pages_site.py failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}",
                    "ingested": ingested,
                }
                print(json.dumps(receipt, indent=2))
                return receipt["exit_code"]

    receipt = {
        "layer0_verdict": "PASS",
        "exit_code": PASS,
        "cadence": args.cadence,
        "pages_build_rc": pages_build_rc,
        "ingested": ingested,
    }
    print(json.dumps(receipt, indent=2))
    return PASS


if __name__ == "__main__":
    sys.exit(main())
