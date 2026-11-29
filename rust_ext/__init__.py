"""Compatibility shim: Python package for the PDIL Rust kernel built from rust/adam_core (maturin mixed layout)."""
from .rust_ext import *  # noqa: F401,F403

from . import rust_ext as _native

__doc__ = _native.__doc__
if hasattr(_native, "__all__"):
    __all__ = _native.__all__
