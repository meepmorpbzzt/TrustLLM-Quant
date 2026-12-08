"""Simulated ("fake") quantization primitives shared by the native methods.

Weights are quantized then dequantized in place, so layers stay ``nn.Linear`` and
remain compatible with generation, PEFT and later interventions. This reproduces
the numerical effect of a quantization scheme, not its memory savings or speed.
"""

import re


def round_ste(x):
    """Round with a straight-through gradient."""
    return (x.round() - x).detach() + x


def fake_quantize(x, bits, *, group_size=None, sym=True, gamma=None, beta=None):
    """Quantize-dequantize ``x`` along its last dimension.

    ``group_size`` splits the last dimension into groups that each get a scale
    (None or <= 0: one scale per row, i.e. per output channel for weights or per
    token for activations). ``gamma``/``beta`` scale each group's max/min (learnable
    clipping); they must broadcast to ``[num_groups, 1]``.
    """
    import torch

    if bits is None or bits >= 16:
        return x
    shape, dtype = x.shape, x.dtype
    width = shape[-1]
    if group_size and group_size > 0:
        if width % group_size:
            raise ValueError(f"last dimension {width} is not divisible by group_size {group_size}")
        rows = x.reshape(-1, group_size).float()
    else:
        rows = x.reshape(-1, width).float()
    if sym:
        qmax = 2 ** (bits - 1) - 1
        bound = rows.abs().amax(dim=-1, keepdim=True)
        if gamma is not None:
            bound = bound * gamma
        scale = (bound / qmax).clamp(min=1e-8)
        q = torch.clamp(round_ste(rows / scale), -qmax - 1, qmax) * scale
    else:
        qmax = 2**bits - 1
        high = rows.amax(dim=-1, keepdim=True)
        low = rows.amin(dim=-1, keepdim=True)
        if gamma is not None:
            high = high * gamma
        if beta is not None:
            low = low * beta
        scale = ((high - low) / qmax).clamp(min=1e-8)
        zero = round_ste(-low / scale)
        q = (torch.clamp(round_ste(rows / scale) + zero, 0, qmax) - zero) * scale
    return q.reshape(shape).to(dtype)


def iter_linears(model, include=None, skip=("lm_head",)):
    """Yield ``(name, module)`` for nn.Linear layers whose names match the filters.

    ``include`` and ``skip`` are lists of regular expressions searched in the name.
    """
    import torch.nn as nn

    include = [re.compile(pattern) for pattern in (include or [])]
    skip = [re.compile(pattern) for pattern in (skip or [])]
    for name, module in model.named_modules():
        if not isinstance(module, nn.Linear):
            continue
        if include and not any(pattern.search(name) for pattern in include):
            continue
        if any(pattern.search(name) for pattern in skip):
            continue
        yield name, module


def effective_group_size(module, group_size):
    """Group size usable for this layer (falls back to per-channel if it does not divide)."""
    if group_size and group_size > 0 and module.in_features % group_size == 0:
        return group_size
    return None


def quantize_linear_weight(module, bits, group_size=None, sym=True):
    import torch

    with torch.no_grad():
        module.weight.data = fake_quantize(
            module.weight.data, bits, group_size=effective_group_size(module, group_size), sym=sym
        )


def add_activation_quantizer(module, bits, *, group_size=None, sym=True):
    """Quantize the layer input per token (dynamic) with a forward pre-hook."""
    old = getattr(module, "_trustllm_act_quant", None)
    if old is not None:
        old.remove()

    def hook(_, args):
        return (fake_quantize(args[0], bits, group_size=group_size, sym=sym),) + tuple(args[1:])

    module._trustllm_act_quant = module.register_forward_pre_hook(hook)
    return module._trustllm_act_quant
