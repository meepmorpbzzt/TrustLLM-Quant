"""Quantization methods. Importing this package registers the built-ins."""

from trustllm_quant.quantization import calibrated, methods  # noqa: F401
from trustllm_quant.quantization.primitives import fake_quantize, iter_linears

__all__ = ["fake_quantize", "iter_linears"]
