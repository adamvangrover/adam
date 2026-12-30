# AFOS Universal Workstation — Native Tauri v2 Shell

Lightweight Rust native wrapper targeting **macOS (Apple Silicon & Intel)**, **Windows**, **Linux**, **iOS**, and **Android** directly from the compiled `_site/workstation/` bundle.

## Prerequisites (Local Machine)
1. Node.js >= 20 (`node workstation/scripts/build_workstation.mjs`)
2. Rust toolchain (`rustup`, `cargo`)
3. Tauri v2 CLI: `cargo install tauri-cli --version "^2"` (or `pnpm dlx @tauri-apps/cli`)

## Build & Run Commands
```bash
# 1. Compile the modular workstation bundles into _site/workstation/
node workstation/scripts/build_workstation.mjs

# 2. Launch native desktop dev window (macOS / Windows / Linux)
cargo tauri dev --manifest-path workstation/native/tauri/Cargo.toml

# 3. Build signed/distributable native desktop installers (.dmg / .msi / .AppImage)
cargo tauri build --manifest-path workstation/native/tauri/Cargo.toml

# 4. Mobile targets (macOS for iOS, Android SDK for Android)
cargo tauri ios init && cargo tauri ios build
cargo tauri android init && cargo tauri android build
```

## Exposed Rust IPC Commands (`window.__TAURI__.core.invoke`)
| Command | Purpose |
| :--- | :--- |
| `list_native_shards(shardsDir)` | Enumerate local shard packs with live SHA-256 checksums |
| `read_native_shard(shardsDir, filename)` | Path-traversal-guarded binary streaming of `.json.gz` shards |
| `keychain_store_secret(account, secret)` | Persist Tier 2 BYOK or Tier 3 VPC tokens in macOS Keychain / Windows Credential Manager / Secret Service |
| `keychain_get_secret(account)` | Retrieve stored credential at runtime (never written to repo or localStorage) |
| `eval_pdil_snc_native(stressedIcr)` | Execute deterministic PDIL SNC grading natively in Rust (optional `adam_core` FFI via `--features native-kernel`) |
| `launch_local_training_job(program, args, dryRun)` | Dispatch allowlisted `uv`, `python3`, `mlx_lm.lora`, `cargo`, or `node` jobs directly from Studio D |
