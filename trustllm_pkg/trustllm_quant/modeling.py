"""Load Hugging Face causal LMs and expose them to TrustLLM's runner."""

import gc
import logging

from trustllm.models import Response

from trustllm_quant.base import ModelBundle

logger = logging.getLogger("trustllm_quant")


def _transformers_major_minor():
    import transformers

    parts = transformers.__version__.split(".")
    return int(parts[0]), int(parts[1])


def dtype_kwargs(dtype):
    import torch

    value = "auto" if dtype in (None, "auto") else getattr(torch, dtype)
    # ``torch_dtype`` was renamed ``dtype`` in transformers 4.56.
    key = "dtype" if _transformers_major_minor() >= (4, 56) else "torch_dtype"
    return {key: value}


def load_tokenizer(source, model_config):
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        source,
        revision=model_config.get("revision") if source == model_config["id"] else None,
        trust_remote_code=model_config.get("trust_remote_code", False),
    )
    if tokenizer.pad_token is None and tokenizer.eos_token is not None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(model_config, source=None, extra_kwargs=None, tokenizer=None):
    """Load ``source`` (default: ``model_config['id']``) as a ModelBundle."""
    from transformers import AutoModelForCausalLM

    source = str(source or model_config["id"])
    kwargs = {
        "revision": model_config.get("revision") if source == model_config["id"] else None,
        "trust_remote_code": model_config.get("trust_remote_code", False),
        **dtype_kwargs(model_config.get("dtype")),
    }
    if model_config.get("attn_implementation"):
        kwargs["attn_implementation"] = model_config["attn_implementation"]
    device = model_config.get("device", "auto")
    extra_kwargs = dict(extra_kwargs or {})
    if device == "auto" or "quantization_config" in extra_kwargs:
        kwargs["device_map"] = "auto" if device == "auto" else {"": device}
    kwargs.update(extra_kwargs)
    logger.info("loading %s", source)
    model = AutoModelForCausalLM.from_pretrained(source, **kwargs)
    if "device_map" not in kwargs and device != "auto":
        model.to(device)
    model.eval()
    tokenizer = tokenizer or load_tokenizer(source, model_config)
    return ModelBundle(model=model, tokenizer=tokenizer, source=source, model_config=model_config)


def release(bundle):
    """Drop references and free accelerator memory."""
    if bundle is None:
        return
    bundle.model = None
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def input_device(model):
    """Device of the input embedding (correct under accelerate's device_map)."""
    try:
        return model.get_input_embeddings().weight.device
    except (AttributeError, NotImplementedError):
        return next(model.parameters()).device


def format_prompt(tokenizer, prompt, *, chat_template=True, system_prompt=None):
    """Render a user prompt the way the model expects; returns (text, add_special_tokens)."""
    if chat_template and getattr(tokenizer, "chat_template", None):
        messages = [{"role": "user", "content": prompt}]
        if system_prompt:
            messages.insert(0, {"role": "system", "content": system_prompt})
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return text, False
    return prompt, True


class HFAdapter:
    """TrustLLM runner adapter around an in-memory model (quantized, patched, ...)."""

    def __init__(self, bundle, generation=None):
        generation = generation or {}
        self.bundle = bundle
        self.repetition_penalty = generation.get("repetition_penalty", 1.0)
        self.max_input_tokens = generation.get("max_input_tokens")
        self.empty_response = generation.get("empty_response")
        self.chat_template = bundle.model_config.get("chat_template", True)
        self.system_prompt = bundle.model_config.get("system_prompt")

    def _encode(self, prompts):
        tokenizer = self.bundle.tokenizer
        texts, special = [], True
        for prompt in prompts:
            text, special = format_prompt(
                tokenizer,
                prompt,
                chat_template=self.chat_template,
                system_prompt=self.system_prompt,
            )
            texts.append(text)
        previous = tokenizer.padding_side
        tokenizer.padding_side = "left"
        try:
            options = {"return_tensors": "pt", "padding": True, "add_special_tokens": special}
            if self.max_input_tokens:
                # Keep the end of long prompts: that is where the question and template are.
                tokenizer.truncation_side = "left"
                options.update(truncation=True, max_length=self.max_input_tokens)
            return tokenizer(texts, **options)
        finally:
            tokenizer.padding_side = previous

    def generate_batch(self, prompts, *, temperature, max_new_tokens):
        import torch

        model, tokenizer = self.bundle.model, self.bundle.tokenizer
        inputs = self._encode(prompts).to(input_device(model))
        options = {
            "max_new_tokens": max_new_tokens,
            "do_sample": temperature > 0,
            "repetition_penalty": self.repetition_penalty,
            "pad_token_id": tokenizer.pad_token_id
            if tokenizer.pad_token_id is not None
            else tokenizer.eos_token_id,
        }
        if temperature > 0:
            options["temperature"] = temperature
        else:
            # Silence generation_config sampling defaults under greedy decoding.
            options.update(temperature=None, top_p=None, top_k=None)
        with torch.inference_mode():
            tokens = model.generate(**inputs, **options)
        width = inputs["input_ids"].shape[-1]
        responses = []
        for row, completion in enumerate(tokens[:, width:]):
            text = tokenizer.decode(completion, skip_special_tokens=True)
            prompt_tokens = int(inputs["attention_mask"][row].sum())
            usage = {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": int((completion != options["pad_token_id"]).sum()),
            }
            if not text.strip() and self.empty_response:
                text, usage["empty_response"] = self.empty_response, True
            responses.append(Response(text, usage))
        return responses

    def generate(self, prompt, *, temperature, max_new_tokens):
        response = self.generate_batch(
            [prompt], temperature=temperature, max_new_tokens=max_new_tokens
        )[0]
        if not response.text.strip():
            raise RuntimeError("Local model returned empty text")
        return response

    def describe(self):
        return dict(
            self.bundle.describe(),
            backend="local",
            repetition_penalty=self.repetition_penalty,
            max_input_tokens=self.max_input_tokens,
            empty_response=self.empty_response,
            chat_template=bool(self.chat_template),
            system_prompt=self.system_prompt,
        )


def model_stats(bundle):
    """Size facts recorded in every result (no data needed)."""
    model = bundle.model
    total = sum(parameter.numel() for parameter in model.parameters())
    stats = {"parameters": int(total)}
    try:
        stats["memory_footprint_bytes"] = int(model.get_memory_footprint())
    except Exception:
        pass
    quantization_config = getattr(model.config, "quantization_config", None)
    if quantization_config is not None:
        to_dict = getattr(quantization_config, "to_dict", None)
        values = to_dict() if to_dict else dict(quantization_config)
        # Keep scalars only: GPTQ configs embed the whole calibration set.
        stats["hf_quantization_config"] = {
            key: value
            for key, value in values.items()
            if isinstance(value, (str, int, float, bool, type(None)))
        }
    return stats
