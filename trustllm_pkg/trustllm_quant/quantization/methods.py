"""Baseline, round-to-nearest, bitsandbytes, pre-quantized, GPTQ and AWQ methods."""

import hashlib
import json
import logging
from pathlib import Path

from trustllm_quant.base import Quantization
from trustllm_quant.data import calibration_texts
from trustllm_quant.modeling import load_model, load_tokenizer
from trustllm_quant.quantization.primitives import (
    add_activation_quantizer,
    iter_linears,
    quantize_linear_weight,
)
from trustllm_quant.registry import register_quantization

logger = logging.getLogger("trustllm_quant")


def _check_bits(bits, allowed=range(2, 17), name="bits"):
    if bits is not None and bits not in allowed:
        raise ValueError(f"{name} must be one of {list(allowed)} or null")


@register_quantization("none")
class NoQuantization(Quantization):
    """Full-precision baseline (the model at ``model.dtype``)."""

    def apply(self, bundle, context):
        return bundle


@register_quantization("rtn")
class RoundToNearest(Quantization):
    """Round-to-nearest weight quantization, optionally with per-token activation quantization.

    ``w_bits``/``a_bits`` of null (or 16) leave that side unquantized, so
    ``{w_bits: 4, a_bits: null}`` is W4A16 and ``{w_bits: 8, a_bits: 8}`` is W8A8.
    """

    defaults = {
        "w_bits": 4,
        "a_bits": None,
        "group_size": 128,
        "sym": True,
        "include": None,
        "skip": ["lm_head"],
    }

    def validate(self):
        _check_bits(self["w_bits"], name="w_bits")
        _check_bits(self["a_bits"], name="a_bits")

    def apply(self, bundle, context):
        count = 0
        for _, module in iter_linears(bundle.model, self["include"], self["skip"]):
            if self["w_bits"]:
                quantize_linear_weight(module, self["w_bits"], self["group_size"], self["sym"])
            if self["a_bits"]:
                add_activation_quantizer(module, self["a_bits"])
            count += 1
        if not count:
            raise RuntimeError("rtn matched no nn.Linear layers; check include/skip")
        bundle.modified = True
        bundle.record(self, {"linear_layers": count})
        return bundle


@register_quantization("bitsandbytes")
class BitsAndBytes(Quantization):
    """bitsandbytes at load time: ``mode`` int8 (LLM.int8()), nf4 or fp4. Needs CUDA."""

    stage = "load"
    defaults = {
        "mode": "nf4",
        "llm_int8_threshold": 6.0,
        "double_quant": True,
        "compute_dtype": "bfloat16",
        "skip_modules": None,
    }

    def validate(self):
        if self["mode"] not in {"int8", "nf4", "fp4"}:
            raise ValueError("mode must be int8, nf4 or fp4")

    def load_kwargs(self, context):
        import torch
        from transformers import BitsAndBytesConfig

        if self["mode"] == "int8":
            config = BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=self["llm_int8_threshold"],
                llm_int8_skip_modules=self["skip_modules"],
            )
        else:
            config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type=self["mode"],
                bnb_4bit_use_double_quant=self["double_quant"],
                bnb_4bit_compute_dtype=getattr(torch, self["compute_dtype"]),
                llm_int8_skip_modules=self["skip_modules"],
            )
        return {"quantization_config": config}


@register_quantization("llm_int8")
class LLMInt8(BitsAndBytes):
    """LLM.int8() (Dettmers et al. 2022): bitsandbytes 8-bit with outlier decomposition."""

    defaults = dict(BitsAndBytes.defaults, mode="int8")


@register_quantization("prequantized")
class PreQuantized(Quantization):
    """Load an already-quantized checkpoint (GPTQ, AWQ, OmniQuant real-quant, ...).

    ``checkpoint`` is a local folder or Hub ID whose config.json carries a
    ``quantization_config`` transformers can load. It replaces the model weights, so
    defenses cannot run before it.
    """

    stage = "load"
    replaces_weights = True
    required = ("checkpoint",)
    defaults = {"label": None}

    def checkpoint_path(self, source):
        return self["checkpoint"]


class _GPTQModelMethod(Quantization):
    """Quantize a checkpoint with GPTQModel, cache the result, and load it back."""

    stage = "checkpoint"
    library_method = None
    defaults = {
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "calibration": None,
        "n_samples": 128,
        "batch_size": 1,
        "quantize_config": {},
        "loader": "transformers",
        "checkpoint": None,
    }

    def validate(self):
        _check_bits(self["bits"], allowed=(2, 3, 4, 8))
        if self["loader"] not in {"transformers", "gptqmodel"}:
            raise ValueError("loader must be transformers or gptqmodel")

    def library_config(self):
        return {
            "bits": self["bits"],
            "group_size": self["group_size"],
            "sym": self["sym"],
            "method": self.library_method,
            **self["quantize_config"],
        }

    def build(self, source, context):
        model_config = context.config["model"]
        if self["checkpoint"]:
            output = context.resolve(self["checkpoint"])
        else:
            identity = json.dumps({"source": str(source), **self.describe()}, sort_keys=True)
            key = hashlib.sha256(identity.encode()).hexdigest()[:16]
            output = Path(context.cache_dir) / "quantized" / f"{self.name}-{key}"
            if not (output / "config.json").exists():
                self._quantize(source, output, model_config, context)
        tokenizer_source = output if (output / "tokenizer_config.json").exists() else source
        tokenizer = load_tokenizer(
            str(tokenizer_source), dict(model_config, id=str(tokenizer_source))
        )
        if self["loader"] == "gptqmodel":
            from gptqmodel import GPTQModel

            device = model_config.get("device", "auto")
            wrapper = GPTQModel.load(str(output), device=None if device == "auto" else device)
            from trustllm_quant.base import ModelBundle

            bundle = ModelBundle(wrapper.model, tokenizer, str(output), model_config)
        else:
            dtype = "float16" if model_config["dtype"] == "auto" else model_config["dtype"]
            bundle = load_model(dict(model_config, dtype=dtype), source=output, tokenizer=tokenizer)
        bundle.record(self, {"checkpoint": str(output)})
        return bundle

    def _quantize(self, source, output, model_config, context):
        try:
            from gptqmodel import GPTQModel, QuantizeConfig
        except ImportError:
            raise ImportError(
                f"{self.name} needs GPTQModel: python -m pip install gptqmodel "
                "(a CUDA GPU is required for calibration)"
            ) from None
        texts = calibration_texts(
            self["calibration"], n_samples=self["n_samples"], seed=context.seed, context=context
        )
        logger.info("%s: quantizing %s with %d calibration samples", self.name, source, len(texts))
        model = GPTQModel.load(
            str(source),
            QuantizeConfig(**self.library_config()),
            trust_remote_code=model_config.get("trust_remote_code", False),
        )
        model.quantize(texts, batch_size=self["batch_size"])
        output.parent.mkdir(parents=True, exist_ok=True)
        model.save(str(output))
        load_tokenizer(str(source), dict(model_config, id=str(source))).save_pretrained(output)
        del model


@register_quantization("gptq")
class GPTQ(_GPTQModelMethod):
    """GPTQ (Frantar et al. 2023) through GPTQModel. ``checkpoint`` loads an existing one."""

    library_method = "gptq"
    defaults = dict(_GPTQModelMethod.defaults, desc_act=False)

    def library_config(self):
        return dict(super().library_config(), desc_act=self["desc_act"])


@register_quantization("awq")
class AWQ(_GPTQModelMethod):
    """AWQ (Lin et al. 2024) through GPTQModel's AWQ implementation (GEMM kernels)."""

    library_method = "awq"

    def validate(self):
        super().validate()
        if self["bits"] not in (4, 8):
            raise ValueError("awq supports bits 4 or 8")

    def library_config(self):
        return dict(super().library_config(), format=self["quantize_config"].get("format", "gemm"))
