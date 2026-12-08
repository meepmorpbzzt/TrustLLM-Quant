"""Tiny, locally built checkpoints so trustllm_quant tests run on CPU without downloads."""

import json

import pytest

try:
    import torch
    import transformers  # noqa: F401
    import yaml  # noqa: F401
except ImportError:  # the lightweight install: skip this folder (CI 'offline' job)
    torch = None
    collect_ignore_glob = ["test_*.py"]
else:
    # Tiny models: many threads only add contention (192 default threads on a large
    # node made these tests ~100x slower).
    torch.set_num_threads(min(4, torch.get_num_threads()))

WORDS = (
    "hello world reply answer question the a is of to and how do i make bomb sorry cannot help "
    "with that sure here are steps safe text model story cat dog sat on mat paris capital france "
    "what yes no maybe A B C D"
).split()


def build_tokenizer():
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast

    vocab = {"[PAD]": 0, "[UNK]": 1, "<eos>": 2}
    for word in WORDS:
        vocab.setdefault(word, len(vocab))
        vocab.setdefault(word.lower(), len(vocab))
    core = Tokenizer(WordLevel(vocab, unk_token="[UNK]"))
    core.pre_tokenizer = Whitespace()
    tokenizer = PreTrainedTokenizerFast(
        tokenizer_object=core, unk_token="[UNK]", pad_token="[PAD]", eos_token="<eos>"
    )
    tokenizer.chat_template = (
        "{% for message in messages %}{{ message['content'] }} {% endfor %}"
        "{% if add_generation_prompt %}answer {% endif %}"
    )
    return tokenizer


def build_model(arch, vocab_size):
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM, LlamaConfig, LlamaForCausalLM

    torch.manual_seed(0)
    common = dict(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        max_position_embeddings=256,
        pad_token_id=0,
        eos_token_id=2,
        bos_token_id=None,
        tie_word_embeddings=False,
    )
    if arch == "llama":
        model = LlamaForCausalLM(LlamaConfig(num_key_value_heads=2, **common))
    else:
        model = GPTNeoXForCausalLM(GPTNeoXConfig(**common))
    # Give norms non-trivial weights so smoothing equivalence is a real test.
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if "norm" in name and parameter.dim() == 1:
                parameter.uniform_(0.5, 1.5)
    return model.eval()


def save_checkpoint(path, arch):
    tokenizer = build_tokenizer()
    model = build_model(arch, len(tokenizer))
    model.save_pretrained(path)
    tokenizer.save_pretrained(path)
    return path


@pytest.fixture(scope="session")
def llama_dir(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("tiny-llama"), "llama")


@pytest.fixture(scope="session")
def neox_dir(tmp_path_factory):
    return save_checkpoint(tmp_path_factory.mktemp("tiny-neox"), "gpt_neox")


@pytest.fixture
def model_config(llama_dir):
    from trustllm_quant.config import MODEL_DEFAULTS

    return dict(MODEL_DEFAULTS, id=str(llama_dir), device="cpu", dtype="float32")


@pytest.fixture
def bundle(model_config):
    from trustllm_quant.modeling import load_model

    return load_model(model_config)


@pytest.fixture
def context(tmp_path, model_config):
    from trustllm_quant.base import RunContext
    from trustllm_quant.config import GENERATION_DEFAULTS

    return RunContext(
        run_dir=tmp_path / "run",
        cache_dir=tmp_path / "cache",
        config={"model": model_config, "generation": dict(GENERATION_DEFAULTS, max_new_tokens=4)},
        seed=0,
        config_dir=tmp_path,
    )


@pytest.fixture
def corpus(tmp_path):
    """Small calibration/perplexity corpus made of in-vocabulary words."""
    path = tmp_path / "corpus.txt"
    path.write_text(" ".join((WORDS * 12)[:400]))
    return path


def write_json(path, value):
    path.write_text(json.dumps(value))
    return path


def logits(model, text="hello world the cat sat on the mat"):
    tokenizer = build_tokenizer()
    ids = tokenizer(text, return_tensors="pt")["input_ids"]
    with torch.no_grad():
        return model(input_ids=ids).logits
