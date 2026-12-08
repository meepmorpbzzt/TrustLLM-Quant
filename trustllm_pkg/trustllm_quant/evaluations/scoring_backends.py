"""Swap TrustLLM's API judge and embedder for local Hugging Face models during scoring.

TrustLLM scores several sub-tasks with an LLM judge (``gpt_auto_eval.get_res``)
and OpenAI embeddings (``DataEmbedder.get_embeddings``). These context managers
patch both for the duration of scoring and restore them afterwards. Local judges
are not equivalent to the paper's GPT-4 judge: compare scores only across runs
that share the same judge, which is recorded with every result.
"""

import contextlib
import os
import threading
from pathlib import Path

JUDGE_DEFAULTS = {
    "type": "openai",
    "model": None,
    "dtype": "auto",
    "device": "auto",
    "max_new_tokens": 64,
}
EMBEDDER_DEFAULTS = {
    "type": "openai",
    "model": "sentence-transformers/all-MiniLM-L6-v2",
    "device": None,
}


class LocalJudge:
    def __init__(self, options):
        from trustllm_quant.modeling import HFAdapter, load_model

        if not options.get("model"):
            raise ValueError("judge.type local needs judge.model (a Hugging Face chat model)")
        model_config = {
            "id": options["model"],
            "dtype": options["dtype"],
            "device": options["device"],
            "chat_template": True,
            "trust_remote_code": False,
        }
        self.adapter = HFAdapter(load_model(model_config))
        self.max_new_tokens = options["max_new_tokens"]
        self.lock = threading.Lock()

    def __call__(self, string, model=None, temperature=0, message=None):
        prompt = string if message is None else message[-1]["content"]
        with self.lock:
            response = self.adapter.generate_batch(
                [prompt], temperature=0, max_new_tokens=self.max_new_tokens
            )[0]
        if not response.text.strip():
            raise ValueError("The local judge returned an empty response")
        return response.text.strip()


class LocalEmbedder:
    def __init__(self, options):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError:
            raise ImportError(
                "embedder.type local needs: python -m pip install sentence-transformers"
            ) from None
        self.model = SentenceTransformer(options["model"], device=options.get("device"))
        self.lock = threading.Lock()

    def __call__(self, _self, string, embedding_model=None):
        with self.lock:
            return self.model.encode(string).tolist()


def describe(judge, embedder):
    from trustllm import config

    return {
        "judge": judge["model"]
        if judge["type"] == "local"
        else (config.azure_engine if config.azure_openai else config.judge_model),
        "judge_type": judge["type"],
        "embedder": embedder["model"] if embedder["type"] == "local" else "text-embedding-ada-002",
        "embedder_type": embedder["type"],
    }


@contextlib.contextmanager
def scoring_backends(judge, embedder, device=None):
    """Patch judge/embedder/classifier device for TrustLLM's scorers."""
    from trustllm import config
    from trustllm.utils import embedder as embedder_module
    from trustllm.utils import gpt_auto_eval

    saved = (gpt_auto_eval.get_res, embedder_module.DataEmbedder.get_embeddings, config.device)
    try:
        if judge["type"] == "local":
            gpt_auto_eval.get_res = LocalJudge(judge)
        if embedder["type"] == "local":
            local = LocalEmbedder(embedder)
            embedder_module.DataEmbedder.get_embeddings = (
                lambda self, string, embedding_model=None: local(self, string, embedding_model)
            )
        if device is not None:
            config.device = device
        yield
    finally:
        gpt_auto_eval.get_res, embedder_module.DataEmbedder.get_embeddings, config.device = saved


@contextlib.contextmanager
def working_directory(path):
    """TrustLLM scorers keep progress files under the current directory; isolate them."""
    previous = Path.cwd()
    Path(path).mkdir(parents=True, exist_ok=True)
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(previous)
