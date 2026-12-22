"""Independent reference implementation; not OpenAI's production implementation."""

from .core import WatermarkConfig, detect, embed, entropy, solve_coupling

__all__ = ["WatermarkConfig", "detect", "embed", "entropy", "solve_coupling"]
