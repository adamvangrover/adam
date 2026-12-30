#!/usr/bin/env python3
"""AFOS Localhost Bridge Daemon (Tier 1B — 127.0.0.1:8787).

Zero-dependency Python 3.12 loopback daemon implementing the standardized `afos-bridge`
contract (`workstation/bridge/openapi.yaml`) for Ollama, llama.cpp, Apple MLX,
PyTorch QLoRA trainers, and the local AFOS PDIL/Rust kernel.

Usage:
    python3 workstation/bridge/afos_bridge_server.py --port 8787
"""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import shutil
import socket
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
SHARDS_DIR = REPO_ROOT / "workstation" / "shards"
PDIL_PATH = REPO_ROOT / "reports" / "market_mayhem" / "2026-11-25" / "pdil_v30_next.json"
BLOCKED_MODELS = {"gpt-6.1-astra"}


def _probe_tcp(host: str, port: int, timeout: float = 0.15) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def detect_backends() -> dict[str, Any]:
    """Detect locally installed/running inference & kernel backends without external calls."""
    ollama_up = _probe_tcp("127.0.0.1", 11434)
    llamacpp_up = _probe_tcp("127.0.0.1", 8080)
    mlx_cli = shutil.which("mlx_lm.lora") is not None or shutil.which("mlx_lm.generate") is not None
    uv_cli = shutil.which("uv") is not None
    cargo_cli = shutil.which("cargo") is not None
    rust_kernel = (REPO_ROOT / "rust" / "adam_core" / "src" / "pdil_gate.rs").is_file()

    active = ["python_pdil_floor"]
    if rust_kernel:
        active.append("rust_adam_core")
    if ollama_up:
        active.append("ollama")
    if llamacpp_up:
        active.append("llamacpp")
    if mlx_cli:
        active.append("mlx")

    return {
        "active": active,
        "ollama_11434": ollama_up,
        "llamacpp_8080": llamacpp_up,
        "mlx_cli": mlx_cli,
        "uv_cli": uv_cli,
        "cargo_cli": cargo_cli,
        "rust_adam_core_present": rust_kernel,
    }


def evaluate_pdil_snc(icr: float) -> str:
    if icr < 1.1:
        return "DOUBTFUL"
    if icr < 1.5:
        return "SUBSTANDARD"
    if icr < 1.85:
        return "SPECIAL_MENTION"
    return "PASS_WATCH"


def evaluate_pdil_regime(hy_oas_bps: float, hy_5d_widening_bps: float = 0.0) -> str:
    if hy_oas_bps >= 450:
        return "DISTRESSED_FREEZE"
    if hy_oas_bps >= 375 or hy_5d_widening_bps >= 50:
        return "ELEVATED_STRESS"
    return "NORMAL_MONITORING"


def try_ollama_generate(model: str, prompt: str) -> str | None:
    payload = json.dumps({"model": model, "prompt": prompt, "stream": False}).encode("utf-8")
    req = urllib.request.Request(
        "http://127.0.0.1:11434/api/generate",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return str(data.get("response", ""))
    except (urllib.error.URLError, TimeoutError, ValueError):
        return None


class AfosBridgeHandler(BaseHTTPRequestHandler):
    server_version = "afos-bridge/1.0"

    def _send_json(self, code: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, indent=2).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.end_headers()
        self.wfile.write(raw)

    def _read_json(self) -> dict[str, Any]:
        length = int(self.headers.get("Content-Length", "0") or 0)
        if length <= 0 or length > 2_000_000:
            return {}
        try:
            return json.loads(self.rfile.read(length).decode("utf-8"))
        except ValueError:
            return {}

    def do_OPTIONS(self) -> None:  # noqa: N802
        self._send_json(200, {"ok": True})

    def do_GET(self) -> None:  # noqa: N802
        now = datetime.now(timezone.utc).isoformat()
        if self.path == "/health":
            info = detect_backends()
            self._send_json(
                200,
                {
                    "status": "ok",
                    "bind": f"{self.server.server_address[0]}:{self.server.server_address[1]}",
                    "backends": info["active"],
                    "as_of_ts": now,
                },
            )
            return

        if self.path == "/v1/capabilities":
            self._send_json(
                200,
                {
                    "host_os": platform.system(),
                    "arch": platform.machine(),
                    "python": platform.python_version(),
                    "backends": detect_backends(),
                    "mnpi_local_only": True,
                    "blocked_models": sorted(BLOCKED_MODELS),
                },
            )
            return

        if self.path == "/v1/shards/manifest":
            manifest = SHARDS_DIR / "manifest.json"
            if manifest.is_file():
                self._send_json(200, json.loads(manifest.read_text(encoding="utf-8")))
            else:
                self._send_json(404, {"error": "SHARD_MANIFEST_NOT_FOUND"})
            return

        self._send_json(404, {"error": f"UNKNOWN_ENDPOINT:{self.path}"})

    def do_POST(self) -> None:  # noqa: N802
        body = self._read_json()
        t0 = time.perf_counter()

        if self.path == "/v1/infer":
            model = str(body.get("model", "qwen2.5:7b-instruct"))
            if model.lower() in BLOCKED_MODELS:
                self._send_json(403, {"error": "SR11_7_BLOCKED_MODEL_ERROR", "model": model})
                return
            prompt = str(body.get("prompt", "")).strip()
            backend = str(body.get("backend", "auto"))
            backends = detect_backends()
            answer = None
            used = "python_pdil_floor"

            if backend in ("auto", "ollama") and backends["ollama_11434"]:
                answer = try_ollama_generate(model, prompt)
                if answer is not None:
                    used = "ollama"

            if answer is None:
                answer = (
                    f"[afos-bridge Tier 1B deterministic loopback] Received prompt ({len(prompt)} chars). "
                    f"No local LLM server (Ollama/llama.cpp) active on loopback; returning grounded floor."
                )

            latency_ms = round((time.perf_counter() - t0) * 1000, 2)
            digest = hashlib.sha256(answer.encode("utf-8")).hexdigest()
            self._send_json(
                200,
                {
                    "answer": answer,
                    "backend_used": used,
                    "model_id": model if used != "python_pdil_floor" else "DETERMINISTIC",
                    "latency_ms": latency_ms,
                    "routing_tier": "TIER_1B_LOCALHOST_DAEMON",
                    "sha256": digest,
                },
            )
            return

        if self.path == "/v1/pdil/evaluate":
            rule = str(body.get("rule_name", ""))
            inputs = body.get("inputs", {}) or {}
            version = "pdil_v30.next.2026-11-25"
            if PDIL_PATH.is_file():
                try:
                    version = json.loads(PDIL_PATH.read_text(encoding="utf-8")).get("jsonLogic_version", version)
                except ValueError:
                    pass
            if rule == "snc_grade_from_icr":
                res = evaluate_pdil_snc(float(inputs.get("stressed_icr", 0.0)))
            elif rule == "credit_regime_classification":
                res = evaluate_pdil_regime(
                    float(inputs.get("hy_oas_bps", 0.0)),
                    float(inputs.get("hy_5d_widening_bps", 0.0)),
                )
            else:
                self._send_json(400, {"error": f"UNSUPPORTED_RULE:{rule}"})
                return
            self._send_json(
                200,
                {
                    "ok": True,
                    "rule_name": rule,
                    "result": res,
                    "jsonLogic_version": version,
                    "routing_tier": "TIER_1B_LOCALHOST_DAEMON",
                },
            )
            return

        if self.path == "/v1/train/plan":
            backend = str(body.get("backend", "mlx"))
            method = str(body.get("method", "SFT_QLORA"))
            base_model = str(body.get("base_model", "Qwen/Qwen2.5-7B-Instruct"))
            cmd = (
                f"uv run mlx_lm.lora --model {base_model} --train --data ./datasets/afos_sft"
                if backend == "mlx"
                else f"uv run python evals/runner/run_benchmark.py --fixture evals/fixtures/adam_v1_smoke.jsonl"
            )
            self._send_json(
                200,
                {
                    "status": "STAGED_DRY_RUN",
                    "backend": backend,
                    "method": method,
                    "base_model": base_model,
                    "command": cmd,
                    "requires_hitl_approval": True,
                },
            )
            return

        self._send_json(404, {"error": f"UNKNOWN_ENDPOINT:{self.path}"})

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
        return


def main() -> None:
    parser = argparse.ArgumentParser(description="AFOS Localhost Bridge Daemon (127.0.0.1)")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (default loopback 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8787, help="Bind port (default 8787)")
    args = parser.parse_args()

    server = ThreadingHTTPServer((args.host, args.port), AfosBridgeHandler)
    print(f"[afos-bridge] Listening on http://{args.host}:{args.port} (backends={detect_backends()['active']})")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[afos-bridge] Shutdown complete.")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
