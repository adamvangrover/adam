#!/usr/bin/env python3
"""PR-07: Build strictly read-only machine/operator JSON endpoints under ``_site/api/``.

Emits:
  - ``_site/api/prompts_index.json``       (from ``prompt_library/top50_adam_prompts.yaml``)
  - ``_site/api/models_index.json``        (from ``evals/model_registry.yaml``)
  - ``_site/api/track_record_summary.json``(from ``state/track_record.jsonl``, preserving ``pre_baseline_gap``)
  - ``_site/api/a2a_inbox_status.json``    (read-only A2A inbox/contract status)
  - ``_site/api/index.html``               (lightweight HTML index linking operator surfaces + JSON-LD PROV-O)

Every JSON payload includes ``schema_version`` and ``as_of``, redacts any secrets
or PII, and is strictly read-only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SCHEMA_VERSION = "1.0.0"
DETERMINISTIC_AS_OF = "2026-12-27T00:00:00Z"

SECRET_KEY_RE = re.compile(r"(api[_-]?key|secret|token|password|passwd|credential|bearer|private[_-]?key)", re.IGNORECASE)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
SECRET_VALUE_RE = re.compile(
    r"((?<![A-Za-z0-9])sk-[A-Za-z0-9_-]{12,}|(?<![A-Za-z0-9])ghp_[A-Za-z0-9]{20,}|(?<![A-Za-z0-9])AKIA[0-9A-Z]{16}|(?<![A-Za-z0-9])Bearer\s+[A-Za-z0-9._-]+)"
)


def redact_value(obj: Any, *, key_hint: str = "") -> Any:
    """Recursively redact secrets and PII from JSON-serializable payloads."""
    if isinstance(obj, dict):
        out: dict[str, Any] = {}
        for k, v in obj.items():
            if SECRET_KEY_RE.search(str(k)):
                out[k] = "[REDACTED]"
            else:
                out[k] = redact_value(v, key_hint=str(k))
        return out
    if isinstance(obj, list):
        return [redact_value(item, key_hint=key_hint) for item in obj]
    if isinstance(obj, str):
        if SECRET_KEY_RE.search(key_hint):
            return "[REDACTED]"
        cleaned = SECRET_VALUE_RE.sub("[REDACTED]", obj)
        cleaned = EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
        return cleaned
    return obj


def _file_sha256(path: Path) -> str:
    if not path.is_file():
        return ""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build_prompts_index(repo: Path, as_of: str) -> dict[str, Any]:
    src = repo / "prompt_library" / "top50_adam_prompts.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8")) if src.is_file() else {}
    raw_prompts = data.get("prompts", []) if isinstance(data, dict) else []
    items = [
        {
            "id": p.get("id", ""),
            "title": p.get("title", ""),
            "group": p.get("group", ""),
            "tier": p.get("tier", ""),
            "profile": p.get("profile", ""),
            "hitl_required": bool(p.get("hitl_required", False)),
            "pdil_tools": list(p.get("pdil_tools") or []),
            "skill_bindings": list(p.get("skill_bindings") or []),
        }
        for p in raw_prompts
        if isinstance(p, dict)
    ]
    return redact_value(
        {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of,
            "read_only": True,
            "source": "prompt_library/top50_adam_prompts.yaml",
            "source_sha256": _file_sha256(src),
            "library_version": data.get("library_version", "") if isinstance(data, dict) else "",
            "jsonlogic_version": data.get("jsonlogic_version", "") if isinstance(data, dict) else "",
            "count": len(items),
            "prompts": items,
        }
    )


def build_models_index(repo: Path, as_of: str) -> dict[str, Any]:
    src = repo / "evals" / "model_registry.yaml"
    data = yaml.safe_load(src.read_text(encoding="utf-8")) if src.is_file() else {}
    raw_providers = data.get("providers", []) if isinstance(data, dict) else []
    providers = [
        {
            "alias": p.get("alias", ""),
            "family": p.get("family", ""),
            "tier": p.get("tier", ""),
            "status": p.get("status", ""),
            "context_window_tokens": p.get("context_window_tokens"),
            "license_class": p.get("license_class", ""),
            "mnpi_vpc_eligible": bool(p.get("mnpi_vpc_eligible", False)),
            "verifier_exclude_family": p.get("verifier_exclude_family", ""),
        }
        for p in raw_providers
        if isinstance(p, dict)
    ]
    return redact_value(
        {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of,
            "read_only": True,
            "source": "evals/model_registry.yaml",
            "source_sha256": _file_sha256(src),
            "registry_version": data.get("registry_version", "") if isinstance(data, dict) else "",
            "count": len(providers),
            "providers": providers,
        }
    )


def build_track_record_summary(repo: Path, as_of: str) -> dict[str, Any]:
    src = repo / "state" / "track_record.jsonl"
    total = 0
    pre_baseline_gap_count = 0
    instruments: set[str] = set()
    checkpoints: list[dict[str, Any]] = []
    if src.is_file():
        for raw_line in src.read_text(encoding="utf-8").splitlines():
            line = raw_line.strip()
            if not line:
                continue
            total += 1
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            ev = rec.get("event", rec) if isinstance(rec, dict) else {}
            is_gap = "pre_baseline_gap" in line or bool(rec.get("pre_baseline_gap")) or bool(ev.get("pre_baseline_gap"))
            if is_gap:
                pre_baseline_gap_count += 1
            inst = ev.get("instrument")
            if isinstance(inst, str) and inst:
                instruments.add(inst)
            fid = ev.get("forecast_id")
            if isinstance(fid, str) and fid and len(checkpoints) < 25:
                checkpoints.append(
                    {
                        "forecast_id": fid,
                        "instrument": inst or "",
                        "issued_at": ev.get("issued_at", ""),
                        "resolution_date": ev.get("resolution_date", ""),
                        "record_hash": rec.get("record_hash", "") if isinstance(rec, dict) else "",
                        "pre_baseline_gap": is_gap,
                    }
                )
    return redact_value(
        {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of,
            "read_only": True,
            "source": "state/track_record.jsonl",
            "source_sha256": _file_sha256(src),
            "total_records": total,
            "pre_baseline_gap_count": pre_baseline_gap_count,
            "preserve_pre_baseline_gap": True,
            "instruments": sorted(instruments),
            "checkpoints": checkpoints,
        }
    )


def build_a2a_inbox_status(repo: Path, as_of: str) -> dict[str, Any]:
    inbox_candidates = [repo / "state" / "a2a_inbox.jsonl", repo / "state" / "a2a" / "inbox.jsonl"]
    inbox_file = next((p for p in inbox_candidates if p.is_file()), None)
    pending_count = 0
    if inbox_file is not None:
        pending_count = sum(1 for ln in inbox_file.read_text(encoding="utf-8").splitlines() if ln.strip())

    return redact_value(
        {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of,
            "read_only": True,
            "protocol": "a2a/1.0",
            "pr1564_contracts_preserved": True,
            "inbox_mode": "static-read-only",
            "pending_count": pending_count,
            "endpoints": {
                "agent_card": "/adam/.well-known/agent.json",
                "ag_ui_manifest": "/adam/ag-ui.json",
                "eval_traces": "/adam/eval_traces.json",
                "site_map": "/adam/site_map.json",
            },
        }
    )


def build_skills_index(repo: Path, as_of: str) -> dict[str, Any]:
    prompts_src = repo / "prompt_library" / "top50_adam_prompts.yaml"
    prompts_raw = yaml.safe_load(prompts_src.read_text(encoding="utf-8")) if prompts_src.is_file() else {}
    prompt_map: dict[str, list[str]] = {}
    if isinstance(prompts_raw, dict):
        for p in prompts_raw.get("prompts", []):
            if not isinstance(p, dict):
                continue
            pid = str(p.get("id", ""))
            for s in p.get("skill_bindings", []) or []:
                prompt_map.setdefault(str(s), []).append(pid)

    skills_entries: list[dict[str, Any]] = []
    agents_dir = repo / ".agents" / "skills"
    if agents_dir.is_dir():
        for link in sorted(agents_dir.iterdir(), key=lambda p: p.name):
            skill_md = link / "SKILL.md"
            if not skill_md.is_file():
                continue
            text = skill_md.read_text(encoding="utf-8")
            meta: dict[str, Any] = {}
            if text.startswith("---\n") and "---\n" in text[4:]:
                fm_text = text.split("---\n", 2)[1]
                parsed = yaml.safe_load(fm_text) if yaml is not None else {}
                if isinstance(parsed, dict):
                    meta = parsed
            resolved_dir = link.resolve()
            rel_src = resolved_dir.relative_to(repo.resolve()).as_posix() if resolved_dir.is_relative_to(repo.resolve()) else link.name
            scripts = sorted(p.relative_to(resolved_dir).as_posix() for p in resolved_dir.rglob("*.py"))
            desc = str(meta.get("description", "")).strip()
            skills_entries.append(
                {
                    "slug": link.name,
                    "name": str(meta.get("name", link.name)),
                    "description": desc,
                    "source_path": f"{rel_src}/SKILL.md",
                    "authority_level": "proposal_only",
                    "scripts": scripts,
                    "bound_prompts": sorted(prompt_map.get(link.name, [])),
                }
            )

    return redact_value(
        {
            "schema_version": SCHEMA_VERSION,
            "as_of": as_of,
            "read_only": True,
            "authority_level": "proposal_only",
            "discovery_clients": [".agents/skills", ".claude/skills", ".devin/skills"],
            "count": len(skills_entries),
            "total_description_chars": sum(len(s["description"]) for s in skills_entries),
            "skills": skills_entries,
        }
    )


def _render_api_index_html(as_of: str) -> str:
    jsonld = {
        "@context": ["https://schema.org", {"prov": "http://www.w3.org/ns/prov#"}],
        "@type": ["Dataset", "prov:Entity"],
        "@id": "https://adamvangrover.github.io/adam/api/",
        "name": "ADAM OS Read-Only Operator & Machine API Index",
        "dateModified": as_of,
        "prov:wasGeneratedBy": {
            "@type": "prov:Activity",
            "name": "scripts/build_readonly_endpoints.py",
        },
        "distribution": [
            {"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": "https://adamvangrover.github.io/adam/api/prompts_index.json"},
            {"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": "https://adamvangrover.github.io/adam/api/skills_index.json"},
            {"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": "https://adamvangrover.github.io/adam/api/models_index.json"},
            {"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": "https://adamvangrover.github.io/adam/api/track_record_summary.json"},
            {"@type": "DataDownload", "encodingFormat": "application/json", "contentUrl": "https://adamvangrover.github.io/adam/api/a2a_inbox_status.json"},
        ],
    }
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>ADAM OS // Machine &amp; Operator Read-Only API Index</title>
  <link rel="stylesheet" href="../shared/ui/adam_tokens.css" />
  <link rel="stylesheet" href="../shared/ui/adam_print.css" media="print" />
  <script src="../shared/ui/adam_shell.js" defer></script>
  <script type="application/ld+json">{json.dumps(jsonld, indent=2)}</script>
</head>
<body>
  <main id="main-content" class="adam-container" style="max-width:960px;margin:2rem auto;padding:0 1rem;">
    <h1>Machine &amp; Operator Read-Only Surfaces</h1>
    <p data-editorial-tag="[CONNECTED]">Static read-only JSON indexes (secrets/PII redacted) and operator consoles.</p>
    <section aria-label="Operator Consoles">
      <h2>Operator Consoles</h2>
      <ul>
        <li><a href="/adam/analytical-os/">ADAM Studio / Analytical OS</a> (<code>apps/studio/</code>)</li>
        <li><a href="/adam/data/terminal/SOIT_v30.2.html">Sovereign Obligor Intelligence Terminal (SOIT v30.2)</a></li>
        <li><a href="/adam/adam_os_v31_1_portal.html">ADAM OS v31.1 Institutional Portal</a></li>
      </ul>
    </section>
    <section aria-label="Read-Only JSON Endpoints">
      <h2>Read-Only JSON Endpoints</h2>
      <ul>
        <li><a href="./prompts_index.json"><code>/adam/api/prompts_index.json</code></a> — Top 50 ADAM prompts index</li>
        <li><a href="./skills_index.json"><code>/adam/api/skills_index.json</code></a> — Governed agent skills index (cross-linked to prompts)</li>
        <li><a href="./models_index.json"><code>/adam/api/models_index.json</code></a> — Multi-family model registry index</li>
        <li><a href="./track_record_summary.json"><code>/adam/api/track_record_summary.json</code></a> — Append-only track record summary (<code>pre_baseline_gap</code> preserved)</li>
        <li><a href="./a2a_inbox_status.json"><code>/adam/api/a2a_inbox_status.json</code></a> — Read-only A2A inbox &amp; contract status</li>
      </ul>
    </section>
  </main>
</body>
</html>
"""


def build_readonly_endpoints(
    *,
    repo: Path = REPO_ROOT,
    out_dir: Path | None = None,
    deterministic: bool = False,
) -> dict[str, Path]:
    target = (out_dir if out_dir is not None else repo / "_site" / "api")
    target.mkdir(parents=True, exist_ok=True)
    as_of = DETERMINISTIC_AS_OF if deterministic else datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

    payloads = {
        "prompts_index.json": build_prompts_index(repo, as_of),
        "skills_index.json": build_skills_index(repo, as_of),
        "models_index.json": build_models_index(repo, as_of),
        "track_record_summary.json": build_track_record_summary(repo, as_of),
        "a2a_inbox_status.json": build_a2a_inbox_status(repo, as_of),
    }

    written: dict[str, Path] = {}
    for filename, payload in payloads.items():
        dest = target / filename
        dest.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        written[filename] = dest

    index_path = target / "index.html"
    index_path.write_text(_render_api_index_html(as_of), encoding="utf-8")
    written["index.html"] = index_path
    return written


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Build strictly read-only _site/api/*.json endpoints.")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "_site" / "api", help="Target API directory.")
    parser.add_argument("--deterministic", action="store_true", help="Use deterministic as_of timestamp.")
    args = parser.parse_args(argv)
    written = build_readonly_endpoints(repo=REPO_ROOT, out_dir=args.out_dir, deterministic=args.deterministic)
    print(f"PASS: wrote {len(written)} read-only API artifact(s) to {args.out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
