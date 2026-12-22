"""Ed25519 and optional Sigstore (Fulcio/Rekor) manifest signature primitives (L0-SIG-07).

Signatures bind cryptographically to:
    sha256(canonical_manifest || schema_version || ruleset_version)
so that an ADAM OS signature attests to the validated bitemporal record set under
a specific schema and ruleset version, not merely raw file bytes.
"""
from __future__ import annotations

import base64
import hashlib
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any, Callable, Dict, Optional

DEFAULT_PUBKEY = "config/seal_pubkey.pem"
DEFAULT_SCHEMA_VERSION = "afos-bitemporal-v1.0"
DEFAULT_RULESET_VERSION = "pdil_v30.next.2026-11-25"
TIER2_APPROVAL_REQUIRED_FIELDS = (
    "approved_by",
    "approval_sig",
    "ts_utc",
    "manifest_digest",
    "schema_version",
    "ruleset_version",
)


class ManifestSignatureError(RuntimeError):
    """Fail-closed L0-SIG-07 signature verification or attestation error."""


def canonicalize_manifest_bytes(raw: bytes | str) -> bytes:
    """LF-normalize and strip blank/trailing-whitespace lines from a SHA-256 manifest."""
    text = raw.decode("utf-8") if isinstance(raw, bytes) else raw
    lines = [
        ln.strip()
        for ln in text.replace("\r\n", "\n").replace("\r", "\n").splitlines()
        if ln.strip()
    ]
    return "\n".join(lines).encode("utf-8")


def compute_manifest_binding_digest(
    manifest_bytes: bytes | str,
    schema_version: str = DEFAULT_SCHEMA_VERSION,
    ruleset_version: str = DEFAULT_RULESET_VERSION,
) -> bytes:
    """Return 32-byte digest ``sha256(canonical_manifest || schema_version || ruleset_version)``."""
    if not schema_version or not str(schema_version).strip():
        raise ManifestSignatureError("L0-SIG-07: schema_version must be non-empty")
    if not ruleset_version or not str(ruleset_version).strip():
        raise ManifestSignatureError("L0-SIG-07: ruleset_version must be non-empty")
    canonical = canonicalize_manifest_bytes(manifest_bytes)
    if not canonical:
        raise ManifestSignatureError("L0-SIG-07: canonical manifest is empty")
    h = hashlib.sha256()
    h.update(canonical)
    h.update(str(schema_version).encode("utf-8"))
    h.update(str(ruleset_version).encode("utf-8"))
    return h.digest()


def _decode_sig_bytes(raw_sig: bytes) -> bytes:
    """Accept either raw 64-byte Ed25519 signature or base64-encoded UTF-8 signature."""
    if len(raw_sig) == 64:
        return raw_sig
    try:
        decoded = base64.b64decode(raw_sig.strip(), validate=True)
    except Exception as exc:
        raise ManifestSignatureError(f"L0-SIG-07: malformed signature encoding: {exc}") from exc
    if len(decoded) != 64:
        raise ManifestSignatureError(
            f"L0-SIG-07: invalid Ed25519 signature length ({len(decoded)} bytes, expected 64)"
        )
    return decoded


def sign_digest_ed25519(digest_bytes: bytes, private_key_pem: bytes | str) -> bytes:
    """Sign ``digest_bytes`` with an Ed25519 private key PEM (memory-only; never written to repo)."""
    pem_bytes = private_key_pem.encode("utf-8") if isinstance(private_key_pem, str) else private_key_pem
    try:
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
        from cryptography.hazmat.primitives.serialization import load_pem_private_key

        key = load_pem_private_key(pem_bytes, password=None)
        if not isinstance(key, Ed25519PrivateKey):
            raise ManifestSignatureError("L0-SIG-07: signing key is not an Ed25519 private key")
        return key.sign(digest_bytes)
    except ImportError:
        pass

    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        raise ManifestSignatureError("L0-SIG-07: neither cryptography nor openssl is available to sign")
    with tempfile.TemporaryDirectory() as tmp:
        key_file = Path(tmp) / "key.pem"
        msg_file = Path(tmp) / "msg.bin"
        sig_file = Path(tmp) / "msg.sig"
        key_file.write_bytes(pem_bytes)
        key_file.chmod(0o600)
        msg_file.write_bytes(digest_bytes)
        proc = subprocess.run(
            [openssl_bin, "pkeyutl", "-sign", "-inkey", str(key_file), "-rawin", "-in", str(msg_file), "-out", str(sig_file)],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ManifestSignatureError(f"L0-SIG-07: openssl Ed25519 sign failed: {proc.stderr.strip()}")
        return sig_file.read_bytes()


def verify_ed25519_signature(digest_bytes: bytes, sig_bytes: bytes, pubkey_pem: bytes | str) -> None:
    """Verify an Ed25519 signature over ``digest_bytes`` against ``pubkey_pem``; fail closed."""
    pem_bytes = pubkey_pem.encode("utf-8") if isinstance(pubkey_pem, str) else pubkey_pem
    raw_sig = _decode_sig_bytes(sig_bytes)
    try:
        from cryptography.exceptions import InvalidSignature
        from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
        from cryptography.hazmat.primitives.serialization import load_pem_public_key

        try:
            pub = load_pem_public_key(pem_bytes)
        except Exception as exc:
            raise ManifestSignatureError(f"L0-SIG-07: invalid public key PEM: {exc}") from exc
        if not isinstance(pub, Ed25519PublicKey):
            raise ManifestSignatureError("L0-SIG-07: pinned key is not an Ed25519 public key")
        try:
            pub.verify(raw_sig, digest_bytes)
        except InvalidSignature as exc:
            raise ManifestSignatureError("L0-SIG-07: Ed25519 signature verification failed") from exc
        return
    except ImportError:
        pass

    openssl_bin = shutil.which("openssl")
    if not openssl_bin:
        raise ManifestSignatureError("L0-SIG-07: neither cryptography nor openssl is available to verify")
    with tempfile.TemporaryDirectory() as tmp:
        pub_file = Path(tmp) / "pub.pem"
        msg_file = Path(tmp) / "msg.bin"
        sig_file = Path(tmp) / "msg.sig"
        pub_file.write_bytes(pem_bytes)
        msg_file.write_bytes(digest_bytes)
        sig_file.write_bytes(raw_sig)
        proc = subprocess.run(
            [
                openssl_bin, "pkeyutl", "-verify", "-pubin", "-inkey", str(pub_file),
                "-rawin", "-in", str(msg_file), "-sigfile", str(sig_file),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        if proc.returncode != 0:
            raise ManifestSignatureError(f"L0-SIG-07: openssl Ed25519 verify failed: {proc.stderr.strip()}")


def verify_sigstore_bundle(
    manifest_resolved: Path,
    digest_bytes: bytes,
    *,
    sigstore_identity: Optional[str] = None,
    sigstore_issuer: Optional[str] = None,
) -> None:
    """Optional keyless Fulcio/Rekor Tier 2 verification via cosign/sigstore CLI (fail closed)."""
    bundle_path = manifest_resolved.with_name(manifest_resolved.name + ".sigstore.json")
    if not bundle_path.is_file():
        raise ManifestSignatureError(f"L0-SIG-07 (--sigstore): missing Sigstore bundle {bundle_path.name}")
    cosign_bin = shutil.which("cosign")
    sigstore_bin = shutil.which("sigstore")
    with tempfile.TemporaryDirectory() as tmp:
        payload_file = Path(tmp) / "binding.digest"
        payload_file.write_bytes(digest_bytes)
        if cosign_bin:
            cmd = [cosign_bin, "verify-blob", "--bundle", str(bundle_path)]
            if sigstore_identity:
                cmd += ["--certificate-identity", sigstore_identity]
            else:
                cmd += ["--certificate-identity-regexp", ".*"]
            if sigstore_issuer:
                cmd += ["--certificate-oidc-issuer", sigstore_issuer]
            else:
                cmd += ["--certificate-oidc-issuer-regexp", ".*"]
            cmd.append(str(payload_file))
        elif sigstore_bin:
            if not sigstore_identity or not sigstore_issuer:
                raise ManifestSignatureError(
                    "L0-SIG-07 (--sigstore): --sigstore-identity and --sigstore-issuer required for sigstore CLI"
                )
            cmd = [
                sigstore_bin, "verify", "identity",
                "--bundle", str(bundle_path),
                "--cert-identity", sigstore_identity,
                "--cert-oidc-issuer", sigstore_issuer,
                str(payload_file),
            ]
        else:
            raise ManifestSignatureError(
                "L0-SIG-07 (--sigstore): neither 'cosign' nor 'sigstore' CLI found in PATH"
            )
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise ManifestSignatureError(
                f"L0-SIG-07 (--sigstore): keyless Fulcio/Rekor verification failed: {proc.stderr.strip()}"
            )


def load_private_key_material(raw_key: str) -> bytes:
    """Resolve ``ADAM_SEAL_KEY`` from either an inline PEM string or a local PEM file path."""
    cleaned = raw_key.strip()
    if "BEGIN" in cleaned and "PRIVATE KEY" in cleaned:
        return cleaned.encode("utf-8")
    key_path = Path(cleaned).expanduser()
    if key_path.is_file():
        return key_path.read_bytes()
    raise ManifestSignatureError("L0-SIG-07: ADAM_SEAL_KEY is neither a PEM block nor a readable file")


def sign_manifest_file(
    manifest_resolved: Path,
    private_key_pem: bytes | str,
    *,
    schema_version: str = DEFAULT_SCHEMA_VERSION,
    ruleset_version: str = DEFAULT_RULESET_VERSION,
    sig_resolved: Optional[Path] = None,
) -> tuple[Path, str, str]:
    """Sign ``manifest_resolved`` and write base64 Ed25519 signature to ``manifest.sha256.sig``."""
    digest_bytes = compute_manifest_binding_digest(
        manifest_resolved.read_bytes(), schema_version=schema_version, ruleset_version=ruleset_version
    )
    sig_raw = sign_digest_ed25519(digest_bytes, private_key_pem)
    sig_b64 = base64.b64encode(sig_raw).decode("ascii")
    out_sig = sig_resolved or manifest_resolved.with_name(manifest_resolved.name + ".sig")
    out_sig.write_text(sig_b64 + "\n", encoding="utf-8")
    return out_sig, digest_bytes.hex(), sig_b64


def verify_tier2_approval_block(
    approval: Dict[str, Any],
    pubkey_pem: bytes | str,
    *,
    expected_manifest_digest: Optional[str] = None,
    parse_iso_fn: Optional[Callable[[str], Any]] = None,
) -> str:
    """Verify a ledger ``tier2_approval`` block cryptographically against ``pubkey_pem``."""
    if not isinstance(approval, dict):
        raise ManifestSignatureError("L0-SIG-07: tier2_approval must be a JSON object")
    missing = [f for f in TIER2_APPROVAL_REQUIRED_FIELDS if not approval.get(f)]
    if missing:
        raise ManifestSignatureError(f"L0-SIG-07: tier2_approval missing required fields: {missing}")
    manifest_digest = str(approval["manifest_digest"]).strip().lower()
    if len(manifest_digest) != 64:
        raise ManifestSignatureError("L0-SIG-07: tier2_approval.manifest_digest must be a 64-char hex SHA-256")
    try:
        digest_bytes = bytes.fromhex(manifest_digest)
    except ValueError as exc:
        raise ManifestSignatureError(f"L0-SIG-07: invalid hex in tier2_approval.manifest_digest: {exc}") from exc
    if expected_manifest_digest is not None and manifest_digest != expected_manifest_digest.lower():
        raise ManifestSignatureError(
            f"L0-SIG-07: tier2_approval.manifest_digest mismatch "
            f"(expected {expected_manifest_digest}, got {manifest_digest})"
        )
    if parse_iso_fn is not None:
        try:
            parse_iso_fn(str(approval["ts_utc"]))
        except Exception as exc:
            raise ManifestSignatureError(f"L0-SIG-07: invalid tier2_approval.ts_utc: {exc}") from exc
    verify_ed25519_signature(digest_bytes, str(approval["approval_sig"]).encode("ascii"), pubkey_pem)
    return manifest_digest
