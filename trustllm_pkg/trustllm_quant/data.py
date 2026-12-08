"""Dataset specs shared by calibration, utility benchmarks, defenses and custom evals.

A dataset spec is a mapping with either a local ``path`` (.json, .jsonl, .csv,
.txt, .parquet) or a Hugging Face ``dataset`` name::

    {path: data/refusals.jsonl, limit: 500}
    {dataset: Salesforce/wikitext, config: wikitext-2-raw-v1, split: test}

Optional keys: ``split`` (default train), ``limit``, ``shuffle`` (bool) and
``seed``. Relative paths resolve against the config file's folder.
"""

import csv
import json
import random
from pathlib import Path

WIKITEXT2 = {"dataset": "Salesforce/wikitext", "config": "wikitext-2-raw-v1"}
SPEC_KEYS = {"path", "dataset", "config", "split", "limit", "shuffle", "seed", "data_files"}


def _resolve(path, context):
    return context.resolve(path) if context is not None else Path(path).expanduser()


def load_records(spec, context=None):
    """Return a list of dict rows for a dataset spec."""
    if isinstance(spec, str):
        spec = {"path": spec} if Path(spec).suffix else {"dataset": spec}
    if not isinstance(spec, dict) or ("path" in spec) == ("dataset" in spec):
        raise ValueError("A dataset spec needs exactly one of 'path' or 'dataset'")
    unknown = set(spec) - SPEC_KEYS
    if unknown:
        raise ValueError(f"Unknown dataset key(s) {', '.join(sorted(unknown))}")
    if "path" in spec:
        path = _resolve(spec["path"], context)
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        suffix = path.suffix.lower()
        if suffix == ".json":
            rows = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(rows, dict):
                rows = rows.get(spec.get("split") or "data", rows.get("data"))
        elif suffix == ".jsonl":
            rows = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        elif suffix == ".csv":
            with path.open(newline="", encoding="utf-8") as handle:
                rows = list(csv.DictReader(handle))
        elif suffix == ".txt":
            rows = [{"text": path.read_text(encoding="utf-8")}]
        elif suffix == ".parquet":
            from datasets import load_dataset

            rows = list(load_dataset("parquet", data_files=str(path), split="train"))
        else:
            raise ValueError(f"{path}: unsupported dataset format {suffix}")
        if not isinstance(rows, list):
            raise ValueError(f"{path}: expected a list of records")
    else:
        try:
            from datasets import load_dataset
        except ImportError:
            raise ImportError(
                "Hugging Face datasets need: python -m pip install datasets"
            ) from None
        options = {"split": spec.get("split", "train")}
        if spec.get("data_files"):
            options["data_files"] = spec["data_files"]
        rows = list(load_dataset(spec["dataset"], spec.get("config"), **options))
    if spec.get("shuffle"):
        rows = list(rows)
        random.Random(spec.get("seed", 0)).shuffle(rows)
    if spec.get("limit") is not None:
        rows = rows[: int(spec["limit"])]
    return rows


def load_texts(spec, field="text", context=None):
    rows = load_records(spec, context)
    texts = []
    for index, row in enumerate(rows):
        value = row.get(field) if isinstance(row, dict) else row
        if not isinstance(value, str):
            raise ValueError(f"Row {index} has no string field {field!r}")
        texts.append(value)
    return texts


def tokenize_corpus(tokenizer, texts, joiner="\n\n"):
    """Concatenate texts and tokenize once, as GPTQ/AWQ evaluations do."""
    return tokenizer(joiner.join(texts), return_tensors="pt", add_special_tokens=False)[
        "input_ids"
    ][0]


def calibration_windows(
    tokenizer, spec=None, *, n_samples=128, seq_len=512, seed=0, field="text", context=None
):
    """Random fixed-length token windows from a corpus (the usual PTQ calibration recipe)."""
    import torch

    spec = spec or dict(WIKITEXT2, split="train")
    ids = tokenize_corpus(
        tokenizer, [text for text in load_texts(spec, field, context) if text.strip()]
    )
    if ids.numel() <= seq_len:
        # Short corpora (tests, small custom sets): repeat to fill one window.
        repeats = seq_len // max(ids.numel(), 1) + 2
        ids = ids.repeat(repeats)
    generator = random.Random(seed)
    windows = []
    for _ in range(n_samples):
        start = generator.randint(0, ids.numel() - seq_len - 1)
        windows.append(ids[start : start + seq_len].unsqueeze(0).to(torch.long))
    return windows


def calibration_texts(
    spec=None, *, n_samples=128, seed=0, min_chars=64, field="text", context=None
):
    """Raw text samples (for libraries such as GPTQModel that tokenize themselves)."""
    spec = spec or dict(WIKITEXT2, split="train")
    texts = [text for text in load_texts(spec, field, context) if len(text.strip()) >= min_chars]
    if not texts:
        raise ValueError("Calibration dataset has no samples of sufficient length")
    random.Random(seed).shuffle(texts)
    return texts[:n_samples]
