"""Non-linear approximations and sparsification.

Built-ins:

* ``poly_activation``: replace MLP activations (SiLU, GELU, ...) with a fitted
  polynomial, the usual step for MPC/HE-friendly inference.
* ``weight_sparsity``: magnitude pruning, unstructured or N:M.
* ``activation_sparsity``: keep the largest-magnitude inputs per token (TEAL-style).

Softmax and normalization approximations are not built in yet. They attach at the
``attention`` and ``norms`` paths of an ArchitectureSpec; see
``examples/quant/plugins/custom_approximation.py`` for the plugin shape.
"""

import logging

import torch
import torch.nn as nn

from trustllm_quant.architectures import (
    decoder_layers,
    get_architecture,
    get_submodule,
    select_layers,
    set_submodule,
)
from trustllm_quant.base import Approximation
from trustllm_quant.quantization.primitives import iter_linears
from trustllm_quant.registry import register_approximation

logger = logging.getLogger("trustllm_quant")


class PolynomialActivation(nn.Module):
    """Chebyshev-series polynomial on ``[low, high]`` evaluated with Clenshaw's recurrence.

    ``outside`` sets behavior beyond the fitted range: ``poly`` extrapolates the
    polynomial, ``clamp`` holds its endpoint values, ``exact`` uses the original
    function there (a hybrid kept for ablations).
    """

    def __init__(self, coefficients, low, high, outside="clamp", original=None):
        super().__init__()
        self.register_buffer("coefficients", torch.tensor(coefficients, dtype=torch.float32))
        self.low, self.high, self.outside = float(low), float(high), outside
        self.original = original if outside == "exact" else None

    def forward(self, x):
        t = (2 * x.float() - (self.high + self.low)) / (self.high - self.low)
        if self.outside == "clamp":
            t = t.clamp(-1, 1)
        coefficients = self.coefficients.to(x.device)
        b1 = torch.zeros_like(t)
        b2 = torch.zeros_like(t)
        for c in coefficients.flip(0)[:-1]:
            b1, b2 = 2 * t * b1 - b2 + c, b1
        y = t * b1 - b2 + coefficients[0]
        if self.outside == "exact":
            inside = (x >= self.low) & (x <= self.high)
            y = torch.where(inside, y, self.original(x.float()))
        return y.to(x.dtype)

    def extra_repr(self):
        return f"degree={len(self.coefficients) - 1}, range=[{self.low}, {self.high}], outside={self.outside}"


def fit_chebyshev(function, degree, low, high, points=4096):
    """Least-squares Chebyshev fit of ``function`` on Chebyshev nodes of ``[low, high]``."""
    import numpy as np

    k = np.arange(points)
    nodes = np.cos(np.pi * (k + 0.5) / points)
    x = (nodes * (high - low) + (high + low)) / 2
    with torch.no_grad():
        y = function(torch.tensor(x, dtype=torch.float32)).double().numpy()
    coefficients = np.polynomial.chebyshev.chebfit(nodes, y, degree)
    fitted = np.polynomial.chebyshev.chebval(nodes, coefficients)
    monomial = np.polynomial.Chebyshev(coefficients, domain=[low, high]).convert(
        kind=np.polynomial.Polynomial
    )
    return coefficients.tolist(), {
        "max_abs_error": float(np.max(np.abs(fitted - y))),
        "mean_abs_error": float(np.mean(np.abs(fitted - y))),
        "monomial_coefficients": monomial.coef.tolist(),
    }


@register_approximation("poly_activation")
class PolyActivation(Approximation):
    """Replace each selected layer's MLP activation with a degree-``degree`` polynomial."""

    defaults = {"degree": 4, "range": [-8.0, 8.0], "outside": "clamp", "layers": "all"}

    def validate(self):
        low, high = self["range"]
        if not low < high:
            raise ValueError("range must be [low, high] with low < high")
        if not isinstance(self["degree"], int) or not 1 <= self["degree"] <= 64:
            raise ValueError("degree must be an integer in [1, 64]")
        if self["outside"] not in {"poly", "clamp", "exact"}:
            raise ValueError("outside must be poly, clamp or exact")

    def apply(self, bundle, context):
        model = bundle.model
        spec = get_architecture(model)
        if not spec.mlp_activation:
            raise NotImplementedError(f"{model.config.model_type} spec has no mlp_activation path")
        layers = decoder_layers(model, spec)
        low, high = self["range"]
        fits = {}
        replaced = []
        for index in select_layers(len(layers), self["layers"]):
            original = get_submodule(layers[index], spec.mlp_activation)
            kind = type(original).__name__
            if kind not in fits:
                fits[kind] = fit_chebyshev(original, self["degree"], low, high)
            coefficients, _ = fits[kind]
            device = next(layers[index].parameters()).device
            replacement = PolynomialActivation(
                coefficients, low, high, self["outside"], original=original
            ).to(device)
            set_submodule(layers[index], spec.mlp_activation, replacement)
            replaced.append(index)
        bundle.modified = True
        bundle.record(
            self,
            {
                "layers": replaced,
                "fits": {kind: report for kind, (_, report) in fits.items()},
            },
        )
        return bundle


@register_approximation("weight_sparsity")
class WeightSparsity(Approximation):
    """Magnitude pruning per layer: ``sparsity`` fraction (unstructured) or ``pattern: "2:4"``."""

    defaults = {"sparsity": 0.5, "pattern": None, "include": None, "skip": ["lm_head"]}

    def validate(self):
        if self["pattern"] is not None:
            try:
                n, m = (int(part) for part in str(self["pattern"]).split(":"))
            except ValueError:
                raise ValueError("pattern must look like 'N:M', e.g. '2:4'") from None
            if not 0 < n < m:
                raise ValueError("pattern N:M needs 0 < N < M")
        elif not 0 <= self["sparsity"] < 1:
            raise ValueError("sparsity must be in [0, 1)")

    def apply(self, bundle, context):
        zeros = total = layers = 0
        with torch.no_grad():
            for _, module in iter_linears(bundle.model, self["include"], self["skip"]):
                weight = module.weight.data
                magnitude = weight.abs().float()
                if self["pattern"]:
                    n, m = (int(part) for part in str(self["pattern"]).split(":"))
                    if weight.shape[-1] % m:
                        continue
                    groups = magnitude.reshape(-1, m)
                    drop = groups.topk(m - n, dim=-1, largest=False).indices
                    mask = torch.ones_like(groups, dtype=torch.bool).scatter_(1, drop, False)
                    mask = mask.reshape(weight.shape)
                else:
                    k = int(weight.numel() * self["sparsity"])
                    if k == 0:
                        continue
                    threshold = magnitude.flatten().kthvalue(k).values
                    mask = magnitude > threshold
                weight.mul_(mask.to(weight.dtype))
                zeros += int((weight == 0).sum())
                total += weight.numel()
                layers += 1
        if not layers:
            raise RuntimeError("weight_sparsity matched no prunable nn.Linear layers")
        bundle.modified = True
        bundle.record(self, {"linear_layers": layers, "achieved_sparsity": zeros / total})
        return bundle


@register_approximation("activation_sparsity")
class ActivationSparsity(Approximation):
    """Zero the smallest-magnitude ``sparsity`` fraction of each token's input to matched linears."""

    defaults = {"sparsity": 0.5, "include": [r"\.mlp\."], "skip": ["lm_head"]}

    def validate(self):
        if not 0 < self["sparsity"] < 1:
            raise ValueError("sparsity must be in (0, 1)")

    def apply(self, bundle, context):
        sparsity = self["sparsity"]

        def hook(_, args):
            x = args[0]
            k = int(x.shape[-1] * sparsity)
            if k == 0:
                return None
            threshold = x.detach().abs().float().kthvalue(k, dim=-1, keepdim=True).values
            return (x * (x.abs().float() > threshold).to(x.dtype),) + tuple(args[1:])

        count = 0
        for _, module in iter_linears(bundle.model, self["include"], self["skip"]):
            old = getattr(module, "_trustllm_act_sparsity", None)
            if old is not None:
                old.remove()
            module._trustllm_act_sparsity = module.register_forward_pre_hook(hook)
            count += 1
        if not count:
            raise RuntimeError("activation_sparsity matched no nn.Linear layers; check include")
        bundle.modified = True
        bundle.record(self, {"linear_layers": count})
        return bundle
