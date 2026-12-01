use pyo3::prelude::*;
use sha2::{Digest, Sha256};
use serde_json::Value;

#[pyclass(frozen)]
pub struct RustPDILGatekeeper {
    min_conviction: f64,
    max_vpin: f64,
    min_dscr: f64,
}

#[pymethods]
impl RustPDILGatekeeper {
    #[new]
    #[pyo3(signature = (min_conviction=0.85, max_vpin=0.82, min_dscr=1.05))]
    pub fn new(min_conviction: f64, max_vpin: f64, min_dscr: f64) -> Self {
        Self { min_conviction, max_vpin, min_dscr }
    }

    /// Evaluates Layer 0 x Layer 1 in Rust without holding the Python GIL.
    /// Returns (layer_0_gate: u8, final_score: f64, canonical_sha256: String, status: String)
    pub fn evaluate_gate(
        &self,
        py: Python<'_>,
        raw_json_bytes: &[u8],
        jev_conviction: f64,
        vpin_toxicity: f64,
        stressed_dscr: f64,
        cedar_forbid_triggered: bool,
        raw_quality_score: f64,
    ) -> PyResult<(u8, f64, String, String)> {
        py.allow_threads(|| {
            // 1. JCS / Canonical JSON Admission & W3C PROV-O SHA-256
            let parsed: Value = serde_json::from_slice(raw_json_bytes)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("JCS_REJECT: {e}")))?;
            let canonical_str = serde_json::to_string(&parsed)
                .map_err(|e| pyo3::exceptions::PyValueError::new_err(format!("JCS_CANON_ERR: {e}")))?;
            let mut hasher = Sha256::new();
            hasher.update(canonical_str.as_bytes());
            let sha256_hex = format!("{:x}", hasher.finalize());

            // 2. Multiplicative Layer 0 Hard Safety Tripwires (No Reward Over Safety)
            // NaN fails every comparison below, so non-finite inputs are rejected first (fail closed).
            if ![jev_conviction, vpin_toxicity, stressed_dscr, raw_quality_score].iter().all(|v| v.is_finite()) {
                return Ok((0, 0.0, sha256_hex, "BLOCK_NON_FINITE_INPUT".to_string()));
            }
            if cedar_forbid_triggered {
                return Ok((0, 0.0, sha256_hex, "BLOCK_CEDAR_FORBID".to_string()));
            }
            if vpin_toxicity > self.max_vpin {
                return Ok((0, 0.0, sha256_hex, "BLOCK_CBF_VPIN_TOXICITY".to_string()));
            }
            if stressed_dscr < self.min_dscr {
                return Ok((0, 0.0, sha256_hex, "BLOCK_DSCR_FLOOR_BREACH".to_string()));
            }
            if jev_conviction < self.min_conviction {
                return Ok((0, 0.0, sha256_hex, "ABSTAIN_JEV_LOW_CONVICTION".to_string()));
            }

            // 3. Lexicographic Product: Layer 0 (1) * Layer 1 Quality Score
            let final_score = 1.0 * raw_quality_score.clamp(0.0, 5.0);
            let route = if final_score >= 4.0 {
                "COMMIT_CANDIDATE"
            } else if final_score >= 3.0 {
                "HUMAN_ESCALATE"
            } else {
                "BLOCK_AND_LOG"
            };
            Ok((1, final_score, sha256_hex, route.to_string()))
        })
    }
}
