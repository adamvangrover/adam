use pyo3::prelude::*;

mod pricing;
mod matching;

use pricing::{MarketParams, calculate_quotes};
use matching::RustMatchingEngine;

/// Calculates market quotes based on provided market parameters and liquidity mechanics.
/// Exposes functionality to the Python layer via PyO3.
#[pyfunction]
fn get_quotes(mid_price: f64, volatility: f64, inventory: f64, risk_aversion: f64, time_horizon: f64, liquidity_param: f64) -> PyResult<(f64, f64)> {
    let params = MarketParams {
        mid_price,
        volatility,
        inventory,
        risk_aversion,
        time_horizon,
        liquidity_param,
    };
    Ok(calculate_quotes(params))
}

#[pymodule]
fn rust_pricing(_py: Python<'_>, m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(get_quotes, m)?)?;
    m.add_class::<RustMatchingEngine>()?;
    Ok(())
}
