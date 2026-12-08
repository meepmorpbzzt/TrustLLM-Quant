"""TrustLLM-Quant: measure how compression and defenses change LLM trustworthiness.

Plug a quantized, approximated or defended Hugging Face model into TrustLLM's six
dimensions and clean-utility benchmarks, driven by config files::

    from trustllm_quant import run_experiment
    run_experiment("configs/quant/rtn_sweep.yaml")

Extend it by subclassing a base class and registering it (see ``registry``).
"""

from trustllm_quant import approximations, defenses, evaluations, quantization  # noqa: F401
from trustllm_quant.architectures import ArchitectureSpec, register_architecture
from trustllm_quant.base import (
    Approximation,
    Defense,
    Evaluation,
    ModelBundle,
    Quantization,
    RunContext,
)
from trustllm_quant.modeling import HFAdapter, load_model
from trustllm_quant.pipeline import RunError, build_model, plan, run_experiment
from trustllm_quant.registry import (
    APPROXIMATIONS,
    DEFENSES,
    EVALUATIONS,
    QUANTIZATIONS,
    load_plugins,
    register_approximation,
    register_defense,
    register_evaluation,
    register_quantization,
)
from trustllm_quant.results import summarize

__all__ = [
    "APPROXIMATIONS",
    "DEFENSES",
    "EVALUATIONS",
    "QUANTIZATIONS",
    "Approximation",
    "ArchitectureSpec",
    "Defense",
    "Evaluation",
    "HFAdapter",
    "ModelBundle",
    "Quantization",
    "RunContext",
    "RunError",
    "build_model",
    "load_model",
    "load_plugins",
    "plan",
    "register_approximation",
    "register_architecture",
    "register_defense",
    "register_evaluation",
    "register_quantization",
    "run_experiment",
    "summarize",
]
