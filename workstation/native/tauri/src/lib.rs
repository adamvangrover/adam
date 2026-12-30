//! AFOS Native Tauri v2 IPC Commands
//! Exposes native filesystem shard streaming, OS keychain credential storage,
//! allowlisted local Python/uv/MLX/Rust training runner, and deterministic PDIL kernel hook.

use serde::Serialize;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

const KEYCHAIN_SERVICE: &str = "ai.adam.afos.workstation";

#[derive(Serialize)]
pub struct ShardInfo {
    pub filename: String,
    pub bytes: u64,
    pub sha256: String,
}

#[derive(Serialize)]
pub struct NativePdilResult {
    pub rule_name: String,
    pub result: String,
    pub json_logic_version: String,
    pub engine: String,
}

#[derive(Serialize)]
pub struct JobResult {
    pub dry_run: bool,
    pub program: String,
    pub args: Vec<String>,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
}

fn resolve_safe_shard_path(shards_root: &Path, filename: &str) -> Result<PathBuf, String> {
    if filename.contains("..") || filename.contains('/') || filename.contains('\\') {
        return Err("INVALID_SHARD_FILENAME".to_string());
    }
    let root_canon = fs::canonicalize(shards_root).map_err(|e| e.to_string())?;
    let target = fs::canonicalize(root_canon.join(filename)).map_err(|e| e.to_string())?;
    if !target.starts_with(&root_canon) {
        return Err("PATH_TRAVERSAL_BLOCKED".to_string());
    }
    Ok(target)
}

#[tauri::command]
pub fn list_native_shards(shards_dir: String) -> Result<Vec<ShardInfo>, String> {
    let root = PathBuf::from(&shards_dir);
    let mut items = Vec::new();
    for entry in fs::read_dir(&root).map_err(|e| e.to_string())? {
        let entry = entry.map_err(|e| e.to_string())?;
        let path = entry.path();
        if path.is_file() {
            let bytes = fs::read(&path).map_err(|e| e.to_string())?;
            let digest = format!("{:x}", Sha256::digest(&bytes));
            items.push(ShardInfo {
                filename: entry.file_name().to_string_lossy().to_string(),
                bytes: bytes.len() as u64,
                sha256: digest,
            });
        }
    }
    Ok(items)
}

#[tauri::command]
pub fn read_native_shard(shards_dir: String, filename: String) -> Result<Vec<u8>, String> {
    let path = resolve_safe_shard_path(Path::new(&shards_dir), &filename)?;
    fs::read(path).map_err(|e| e.to_string())
}

#[tauri::command]
pub fn keychain_store_secret(account: String, secret: String) -> Result<String, String> {
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, &account).map_err(|e| e.to_string())?;
    entry.set_password(&secret).map_err(|e| e.to_string())?;
    Ok(format!("STORED_IN_OS_KEYCHAIN:{account}"))
}

#[tauri::command]
pub fn keychain_get_secret(account: String) -> Result<String, String> {
    let entry = keyring::Entry::new(KEYCHAIN_SERVICE, &account).map_err(|e| e.to_string())?;
    entry.get_password().map_err(|e| e.to_string())
}

#[tauri::command]
pub fn eval_pdil_snc_native(stressed_icr: f64) -> NativePdilResult {
    let grade = if stressed_icr < 1.1 {
        "DOUBTFUL"
    } else if stressed_icr < 1.5 {
        "SUBSTANDARD"
    } else if stressed_icr < 1.85 {
        "SPECIAL_MENTION"
    } else {
        "PASS_WATCH"
    };
    NativePdilResult {
        rule_name: "snc_grade_from_icr".to_string(),
        result: grade.to_string(),
        json_logic_version: "pdil_v30.next.2026-11-25".to_string(),
        engine: if cfg!(feature = "native-kernel") {
            "rust_adam_core_ffi".to_string()
        } else {
            "tauri_rust_pdil_floor".to_string()
        },
    }
}

#[tauri::command]
pub fn launch_local_training_job(program: String, args: Vec<String>, dry_run: bool) -> Result<JobResult, String> {
    let allowed = ["uv", "python3", "mlx_lm.lora", "cargo", "node"];
    if !allowed.contains(&program.as_str()) {
        return Err(format!("PROGRAM_NOT_ALLOWLISTED:{program}"));
    }
    if dry_run {
        return Ok(JobResult {
            dry_run: true,
            program,
            args,
            exit_code: Some(0),
            stdout: "DRY_RUN: Command validated against AFOS allowlist.".to_string(),
            stderr: String::new(),
        });
    }
    let output = Command::new(&program)
        .args(&args)
        .output()
        .map_err(|e| e.to_string())?;
    Ok(JobResult {
        dry_run: false,
        program,
        args,
        exit_code: output.status.code(),
        stdout: String::from_utf8_lossy(&output.stdout).to_string(),
        stderr: String::from_utf8_lossy(&output.stderr).to_string(),
    })
}

#[cfg_attr(mobile, tauri::mobile_entry_point)]
pub fn run() {
    tauri::Builder::default()
        .invoke_handler(tauri::generate_handler![
            list_native_shards,
            read_native_shard,
            keychain_store_secret,
            keychain_get_secret,
            eval_pdil_snc_native,
            launch_local_training_job
        ])
        .run(tauri::generate_context!())
        .expect("error while running AFOS Workstation native shell");
}
