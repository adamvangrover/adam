#!/usr/bin/env python3
"""Create an approver key, or sign one order for policy_gate_check. Run this on the approver's own machine.

    python scripts/sign_order_approval.py keygen --key ~/.adam/approver.pem
    python scripts/sign_order_approval.py sign --key ~/.adam/approver.pem --approver NAME --order order.json --sentinel CLEAR
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from cryptography.hazmat.primitives import serialization as ser  # noqa: E402
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey  # noqa: E402

from src.adam.core.tools.common import canonical_sha256  # noqa: E402
from src.adam.core.tools.trade_policy import signing_bytes  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    keygen, sign = sub.add_parser("keygen"), sub.add_parser("sign")
    for command in (keygen, sign):
        command.add_argument("--key", type=Path, required=True)
    sign.add_argument("--approver", required=True)
    sign.add_argument("--order", type=Path, required=True)
    sign.add_argument("--sentinel", required=True, choices=["CLEAR", "BLOCKED"], help="the AFOS-SNT-01 result you checked")
    args = parser.parse_args()
    path = args.key.expanduser()
    if args.command == "keygen":
        private = Ed25519PrivateKey.generate()
        path.parent.mkdir(parents=True, exist_ok=True)
        with os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as handle:
            handle.write(private.private_bytes(ser.Encoding.PEM, ser.PrivateFormat.PKCS8, ser.NoEncryption()))
        public = private.public_key().public_bytes(ser.Encoding.Raw, ser.PublicFormat.Raw)
        print(base64.b64encode(public).decode())
        return 0
    private = ser.load_pem_private_key(path.read_bytes(), password=None)
    envelope = {"approver": args.approver, "order_sha256": canonical_sha256(json.loads(args.order.read_text(encoding="utf-8"))),
                "approved_at": datetime.now(timezone.utc).isoformat(), "sentinel_clearance": args.sentinel}
    print(json.dumps({**envelope, "signature": base64.b64encode(private.sign(signing_bytes(envelope))).decode()}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
