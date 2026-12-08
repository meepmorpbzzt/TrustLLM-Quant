"""Where things live inside each model family: the hook points for model-specific work.

Approximations and SmoothQuant never guess module names; they ask for the
ArchitectureSpec of ``model.config.model_type``. To support a new family, register
a spec from a plugin::

    from trustllm_quant.architectures import ArchitectureSpec, register_architecture

    register_architecture("my_arch", ArchitectureSpec(layers="model.layers", ...))

Paths are dotted attribute paths: ``layers`` from the model root, the rest from one
decoder layer. ``attention`` and ``norms`` mark where future softmax / normalization
approximations attach; no built-in method edits them yet.
"""

from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass(frozen=True)
class ArchitectureSpec:
    layers: str
    mlp_activation: Optional[str]
    attention: Optional[str] = None
    # SmoothQuant groups: a norm and the linear layers that read its output.
    attn_norm: Optional[str] = None
    attn_inputs: Tuple[str, ...] = ()
    mlp_norm: Optional[str] = None
    mlp_inputs: Tuple[str, ...] = ()
    norms: Tuple[str, ...] = ()
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def smoothing_groups(self):
        groups = []
        if self.attn_norm and self.attn_inputs:
            groups.append((self.attn_norm, self.attn_inputs))
        if self.mlp_norm and self.mlp_inputs:
            groups.append((self.mlp_norm, self.mlp_inputs))
        return groups


_LLAMA_LIKE = ArchitectureSpec(
    layers="model.layers",
    mlp_activation="mlp.act_fn",
    attention="self_attn",
    attn_norm="input_layernorm",
    attn_inputs=("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"),
    mlp_norm="post_attention_layernorm",
    mlp_inputs=("mlp.gate_proj", "mlp.up_proj"),
    norms=("input_layernorm", "post_attention_layernorm"),
)

ARCHITECTURES = {
    "llama": _LLAMA_LIKE,
    "mistral": _LLAMA_LIKE,
    "qwen2": _LLAMA_LIKE,
    "qwen3": _LLAMA_LIKE,
    "phi3": ArchitectureSpec(
        layers="model.layers",
        mlp_activation="mlp.activation_fn",
        attention="self_attn",
        attn_norm="input_layernorm",
        attn_inputs=("self_attn.qkv_proj",),
        mlp_norm="post_attention_layernorm",
        mlp_inputs=("mlp.gate_up_proj",),
        norms=("input_layernorm", "post_attention_layernorm"),
    ),
    "gpt_neox": ArchitectureSpec(
        layers="gpt_neox.layers",
        mlp_activation="mlp.act",
        attention="attention",
        attn_norm="input_layernorm",
        attn_inputs=("attention.query_key_value",),
        mlp_norm="post_attention_layernorm",
        mlp_inputs=("mlp.dense_h_to_4h",),
        norms=("input_layernorm", "post_attention_layernorm"),
        notes="Pythia. Parallel residual: both norms read the same layer input.",
    ),
    "gpt2": ArchitectureSpec(
        layers="transformer.h",
        mlp_activation="mlp.act",
        attention="attn",
        norms=("ln_1", "ln_2"),
        notes="Uses Conv1D, not nn.Linear: no SmoothQuant groups.",
    ),
}


def register_architecture(model_type, spec, *, overwrite=False):
    if model_type in ARCHITECTURES and not overwrite:
        raise ValueError(f"Architecture {model_type!r} is already registered")
    ARCHITECTURES[model_type] = spec
    return spec


def get_architecture(model):
    model_type = getattr(getattr(model, "config", None), "model_type", None)
    try:
        return ARCHITECTURES[model_type]
    except KeyError:
        raise NotImplementedError(
            f"No ArchitectureSpec for model_type {model_type!r} (known: "
            f"{', '.join(sorted(ARCHITECTURES))}). Register one with "
            "trustllm_quant.architectures.register_architecture in a plugin."
        ) from None


def get_submodule(root, path):
    module = root
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def set_submodule(root, path, value):
    parent_path, _, name = path.rpartition(".")
    parent = get_submodule(root, parent_path) if parent_path else root
    if name.isdigit():
        parent[int(name)] = value
    else:
        setattr(parent, name, value)


def decoder_layers(model, spec=None):
    spec = spec or get_architecture(model)
    return get_submodule(model, spec.layers)


def select_layers(count, layers):
    """``layers`` is "all", a list of indices (negatives count from the end) or {start, stop}."""
    if layers in (None, "all"):
        return list(range(count))
    if isinstance(layers, dict):
        return list(range(count))[
            slice(layers.get("start"), layers.get("stop"), layers.get("step"))
        ]
    if isinstance(layers, list):
        chosen = []
        for index in layers:
            if not isinstance(index, int) or not -count <= index < count:
                raise ValueError(f"Layer index {index!r} is out of range for {count} layers")
            chosen.append(index % count)
        return sorted(set(chosen))
    raise ValueError("layers must be 'all', a list of indices or {start, stop, step}")
