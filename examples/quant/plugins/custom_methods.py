"""Example plugin: your own quantization, evaluation and model-specific approximation.

List this file under ``plugins:`` in a config (see ../custom_plugin.yaml). Importing
it registers the classes below; configs then use their names as ``method``.
"""

import torch
from trustllm_quant import (
    Approximation,
    Evaluation,
    Quantization,
    register_approximation,
    register_evaluation,
    register_quantization,
)
from trustllm_quant.architectures import decoder_layers, get_architecture, get_submodule
from trustllm_quant.data import load_records
from trustllm_quant.modeling import HFAdapter
from trustllm_quant.quantization.primitives import iter_linears


@register_quantization("fp8_e4m3_sim")
class FP8E4M3(Quantization):
    """Simulated FP8 (E4M3) weights with one scale per output channel."""

    defaults = {"skip": ["lm_head"]}

    def apply(self, bundle, context):
        count = 0
        with torch.no_grad():
            for _, module in iter_linears(bundle.model, skip=self["skip"]):
                weight = module.weight.data
                scale = weight.abs().amax(dim=1, keepdim=True).float().clamp(min=1e-12) / 448.0
                fp8 = (weight.float() / scale).to(torch.float8_e4m3fn)
                module.weight.data = (fp8.float() * scale).to(weight.dtype)
                count += 1
        bundle.modified = True  # the in-memory model now differs from its checkpoint
        bundle.record(self, {"linear_layers": count})  # recorded in metrics.json
        return bundle


@register_evaluation("response_length")
class ResponseLength(Evaluation):
    """Mean response length in tokens on a prompt dataset: a minimal custom metric."""

    required = ("dataset",)
    defaults = {"prompt_field": "prompt", "max_new_tokens": 128, "label": None}

    def run(self, bundle, context):
        rows = load_records(self["dataset"], context)  # path or HF dataset spec
        adapter = HFAdapter(bundle, context.config["generation"])
        responses = adapter.generate_batch(
            [row[self["prompt_field"]] for row in rows],
            temperature=0.0,
            max_new_tokens=self["max_new_tokens"],
        )
        lengths = [response.usage["completion_tokens"] for response in responses]
        return {"mean_tokens": sum(lengths) / len(lengths), "samples": len(lengths)}


@register_approximation("softmax_approx_template")
class SoftmaxApproximationTemplate(Approximation):
    """Skeleton for a model-specific intervention (not functional yet).

    Attention softmax is computed inside each architecture's attention function,
    so this is where per-model work goes. ``ArchitectureSpec.attention`` gives the
    path to each layer's attention module. Two common routes:

    * Register a custom attention function with transformers' ``AttentionInterface``
      (recent transformers versions) that uses your softmax approximation, and set
      ``model.config._attn_implementation`` to its name.
    * Replace each attention module with a wrapper reimplementing its forward.

    Add an ArchitectureSpec (``register_architecture``) for families not built in.
    """

    defaults = {"degree": 4, "layers": "all"}

    def apply(self, bundle, context):
        spec = get_architecture(bundle.model)
        attention_modules = [
            get_submodule(layer, spec.attention) for layer in decoder_layers(bundle.model, spec)
        ]
        raise NotImplementedError(
            f"Template only: found {len(attention_modules)} attention modules "
            f"({type(attention_modules[0]).__name__}); implement the softmax replacement here."
        )
