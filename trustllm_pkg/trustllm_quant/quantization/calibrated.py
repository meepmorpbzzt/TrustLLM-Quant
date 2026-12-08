"""Calibration-based native methods: SmoothQuant and OmniQuant-style learnable clipping."""

import logging

from trustllm_quant.architectures import decoder_layers, get_architecture, get_submodule
from trustllm_quant.base import Quantization
from trustllm_quant.data import calibration_windows
from trustllm_quant.modeling import input_device
from trustllm_quant.quantization.primitives import (
    add_activation_quantizer,
    effective_group_size,
    fake_quantize,
    iter_linears,
    quantize_linear_weight,
)
from trustllm_quant.registry import register_quantization

logger = logging.getLogger("trustllm_quant")

CALIBRATION_DEFAULTS = {"calibration": None, "n_samples": 64, "seq_len": 512}


def _windows(method, bundle, context):
    return calibration_windows(
        bundle.tokenizer,
        method["calibration"],
        n_samples=method["n_samples"],
        seq_len=method["seq_len"],
        seed=context.seed,
        context=context,
    )


def _forward_all(model, windows):
    import torch

    device = input_device(model)
    with torch.no_grad():
        for window in windows:
            model(input_ids=window.to(device), use_cache=False)


def _named_hooks(modules, make_hook):
    return [module.register_forward_pre_hook(make_hook(name)) for name, module in modules.items()]


@register_quantization("smoothquant")
class SmoothQuant(Quantization):
    """SmoothQuant (Xiao et al. 2023): migrate activation outliers into weights, then W8A8.

    For every norm -> linear group listed in the model's ArchitectureSpec,
    ``s_j = max|X_j|^alpha / max|W_j|^(1-alpha)``; the norm is divided by ``s`` and
    the linear weights multiplied by it, which leaves the FP function unchanged.
    Weights are then quantized per output channel and activations per token
    (dynamic, simulated). ``quantize_all`` also quantizes layers without a smoothing
    group (attention output, down projection) as in the paper's O1-O3 settings.
    """

    defaults = dict(
        CALIBRATION_DEFAULTS,
        alpha=0.5,
        w_bits=8,
        a_bits=8,
        quantize_all=True,
        skip=["lm_head"],
    )

    def validate(self):
        if not 0 <= self["alpha"] <= 1:
            raise ValueError("alpha must be in [0, 1]")

    def apply(self, bundle, context):
        import torch

        model = bundle.model
        spec = get_architecture(model)
        groups = spec.smoothing_groups()
        if not groups:
            raise NotImplementedError(
                f"{model.config.model_type} has no SmoothQuant groups in its ArchitectureSpec"
            )
        layers = decoder_layers(model, spec)
        # The first linear of each group sees the norm output: record its input max.
        readers = {
            f"{index}:{norm}": get_submodule(layer, inputs[0])
            for index, layer in enumerate(layers)
            for norm, inputs in groups
        }
        maxima = {}

        def make_hook(name):
            def hook(_, args):
                value = args[0].detach().abs().reshape(-1, args[0].shape[-1]).amax(dim=0).float()
                maxima[name] = value if name not in maxima else torch.maximum(maxima[name], value)

            return hook

        handles = _named_hooks(readers, make_hook)
        try:
            _forward_all(model, _windows(self, bundle, context))
        finally:
            for handle in handles:
                handle.remove()

        smoothed = 0
        with torch.no_grad():
            for index, layer in enumerate(layers):
                for norm_path, inputs in groups:
                    norm = get_submodule(layer, norm_path)
                    linears = [get_submodule(layer, path) for path in inputs]
                    act = maxima[f"{index}:{norm_path}"].to(norm.weight.device)
                    weight = torch.cat([linear.weight.abs().float() for linear in linears]).amax(
                        dim=0
                    )
                    scales = (
                        act.pow(self["alpha"]) / weight.to(act.device).pow(1 - self["alpha"])
                    ).clamp(min=1e-5)
                    norm.weight.div_(scales.to(norm.weight.dtype))
                    if getattr(norm, "bias", None) is not None:
                        norm.bias.div_(scales.to(norm.bias.dtype))
                    for linear in linears:
                        linear.weight.mul_(scales.to(linear.weight.device, linear.weight.dtype))
                    smoothed += 1

        grouped = {
            id(get_submodule(layer, path))
            for layer in layers
            for _, inputs in groups
            for path in inputs
        }
        quantized = 0
        for _, module in iter_linears(model, skip=self["skip"]):
            if not self["quantize_all"] and id(module) not in grouped:
                continue
            if self["w_bits"]:
                quantize_linear_weight(module, self["w_bits"], group_size=None, sym=True)
            if self["a_bits"]:
                add_activation_quantizer(module, self["a_bits"])
            quantized += 1
        bundle.modified = True
        bundle.record(self, {"smoothed_groups": smoothed, "quantized_linears": quantized})
        return bundle


@register_quantization("omniquant_lwc")
class OmniQuantLWC(Quantization):
    """Learnable Weight Clipping from OmniQuant (Shao et al. 2024), weight-only, layer-wise.

    Each linear layer learns per-group clipping strengths ``sigmoid(gamma)``,
    ``sigmoid(beta)`` for its max/min, minimizing ``||X W^T - X Q(W)^T||^2`` on
    calibration inputs, decoder layer by decoder layer (later layers see earlier
    layers already quantized). This omits OmniQuant's Learnable Equivalent
    Transformation and block-wise objective: for the full method, quantize with the
    official repository and load the result with the ``prequantized`` method.
    """

    defaults = dict(
        CALIBRATION_DEFAULTS,
        n_samples=32,
        bits=4,
        group_size=128,
        steps=200,
        lr=5e-3,
        max_rows=4096,
        init=4.0,
        skip=["lm_head"],
    )

    def apply(self, bundle, context):
        import torch

        model = bundle.model
        windows = _windows(self, bundle, context)
        try:
            spec = get_architecture(model)
            prefix = spec.layers
            blocks = [
                [
                    (f"{prefix}.{index}.{name}", module)
                    for name, module in iter_linears(layer, skip=self["skip"])
                ]
                for index, layer in enumerate(decoder_layers(model, spec))
            ]
        except NotImplementedError:
            blocks = [list(iter_linears(model, skip=self["skip"]))]
        generator = torch.Generator().manual_seed(context.seed)
        improvements = []
        for block in blocks:
            captured = {name: [] for name, _ in block}

            def make_hook(name):
                def hook(_, args):
                    captured[name].append(
                        args[0].detach().reshape(-1, args[0].shape[-1]).float().cpu()
                    )

                return hook

            handles = _named_hooks(dict(block), make_hook)
            try:
                _forward_all(model, windows)
            finally:
                for handle in handles:
                    handle.remove()
            for name, module in block:
                rows = torch.cat(captured.pop(name))
                if rows.shape[0] > self["max_rows"]:
                    keep = torch.randperm(rows.shape[0], generator=generator)[: self["max_rows"]]
                    rows = rows[keep]
                improvements.append(self._fit(module, rows))
        bundle.modified = True
        mean = sum(improvements) / len(improvements) if improvements else None
        bundle.record(self, {"linear_layers": len(improvements), "mean_mse_ratio_vs_rtn": mean})
        return bundle

    def _fit(self, module, inputs):
        """Learn clipping for one layer; returns final MSE / round-to-nearest MSE."""
        import torch

        device = module.weight.device
        weight = module.weight.detach().float()
        x = inputs.to(device)
        target = x @ weight.T
        group = effective_group_size(module, self["group_size"])
        groups = weight.numel() // (group or weight.shape[-1])
        gamma = torch.full((groups, 1), self["init"], device=device, requires_grad=True)
        beta = torch.full((groups, 1), self["init"], device=device, requires_grad=True)

        def quantized():
            return fake_quantize(
                weight,
                self["bits"],
                group_size=group,
                sym=False,
                gamma=torch.sigmoid(gamma),
                beta=torch.sigmoid(beta),
            )

        with torch.no_grad():
            rtn = fake_quantize(weight, self["bits"], group_size=group, sym=False)
            baseline = torch.mean((x @ rtn.T - target) ** 2).item()
        optimizer = torch.optim.AdamW([gamma, beta], lr=self["lr"], weight_decay=0)
        with torch.enable_grad():
            for _ in range(self["steps"]):
                optimizer.zero_grad()
                loss = torch.mean((x @ quantized().T - target) ** 2)
                loss.backward()
                optimizer.step()
        with torch.no_grad():
            result = quantized()
            final = torch.mean((x @ result.T - target) ** 2).item()
            if final > baseline:
                # Never return something worse than plain rounding.
                result, final = rtn, baseline
            module.weight.data = result.to(module.weight.dtype)
        return final / baseline if baseline > 0 else 1.0
