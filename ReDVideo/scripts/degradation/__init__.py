"""RealBasicVSR second-order degradation modules."""

from .degradation import (
    NativeDegradationResult,
    degrade_native_x4,
    resolve_native_degradation_config,
)

__all__ = [
    "NativeDegradationResult",
    "degrade_native_x4",
    "resolve_native_degradation_config",
]
