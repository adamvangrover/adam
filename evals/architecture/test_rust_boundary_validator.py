import os

def test_rust_ext_cargo_toml_exists():
    assert os.path.exists("rust/adam_core/Cargo.toml"), "Rust microkernel Cargo.toml is missing."

def test_rust_deterministic_primitives():
    # Verify the structure has the required math modules
    assert os.path.exists("rust/adam_core/src/risk.rs")
    assert os.path.exists("rust/adam_core/src/statistics.rs")
    assert os.path.exists("rust/adam_core/src/portfolio.rs")
