"""Experiment configuration: YAML/JSON files, inheritance, overrides and sweeps.

A config describes one model, what to do to it, and what to measure::

    name: qwen05-rtn
    model: {id: Qwen/Qwen2.5-0.5B-Instruct, dtype: bfloat16}
    defenses: [{method: finetune, dataset: {path: data/sft.jsonl}}]
    quantization: {method: rtn, bits: 4, group_size: 128}
    approximations: [{method: poly_activation, degree: 8}]
    evaluations:
      - {method: perplexity}
      - {method: trustllm, dimensions: [safety, privacy], limit: 50}
    sweep:
      quantization.bits: [3, 4, 8]

``extends: base.yaml`` deep-merges this file over another. ``sweep`` maps dotted
paths (list items by index: ``approximations.0.degree``) to value lists; their
Cartesian product becomes separate runs.
"""

import copy
import hashlib
import itertools
import json
import re
from pathlib import Path

from trustllm_quant.registry import APPROXIMATIONS, DEFENSES, EVALUATIONS, QUANTIZATIONS

TOP_LEVEL = {
    "name",
    "description",
    "tags",
    "extends",
    "results_dir",
    "cache_dir",
    "plugins",
    "seed",
    "model",
    "defenses",
    "quantization",
    "approximations",
    "order",
    "generation",
    "evaluations",
    "sweep",
}
MODEL_DEFAULTS = {
    "id": None,
    "revision": None,
    "dtype": "auto",
    "device": "auto",
    "trust_remote_code": False,
    "attn_implementation": None,
    "chat_template": True,
    "system_prompt": None,
}
GENERATION_DEFAULTS = {
    "batch_size": 1,
    "max_new_tokens": 512,
    "repetition_penalty": 1.0,
    "max_input_tokens": None,
    "temperature": None,
    # null: an empty completion is a failed sample (TrustLLM's rule). A string: use it
    # as the response instead and flag the sample, so degraded models can be scored.
    "empty_response": None,
}
DEFAULT_ORDER = ["defenses", "quantization", "approximations"]
DTYPES = {"auto", "float32", "float16", "bfloat16"}


class ConfigError(ValueError):
    pass


def _read(path):
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    if path.suffix in {".yaml", ".yml"}:
        try:
            import yaml
        except ImportError:
            raise ImportError("YAML configs need PyYAML: python -m pip install pyyaml") from None
        data = yaml.safe_load(text)
    elif path.suffix == ".json":
        data = json.loads(text)
    else:
        raise ConfigError(f"{path}: config files must end in .yaml, .yml or .json")
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: the config must be a mapping")
    return data


def deep_merge(base, override):
    """Merge mappings recursively; lists and scalars in ``override`` replace."""
    result = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(result.get(key), dict):
            result[key] = deep_merge(result[key], value)
        else:
            result[key] = copy.deepcopy(value)
    return result


def _load_file(path, seen=()):
    path = Path(path).resolve()
    if path in seen:
        raise ConfigError(f"Circular extends: {' -> '.join(map(str, seen + (path,)))}")
    data = _read(path)
    parent = data.pop("extends", None)
    if parent:
        parent_path = Path(parent)
        if not parent_path.is_absolute():
            parent_path = path.parent / parent_path
        data = deep_merge(_load_file(parent_path, seen + (path,)), data)
    return data


def parse_value(text):
    """Parse an override value the way YAML would (numbers, bools, lists, null)."""
    try:
        import yaml

        return yaml.safe_load(text)
    except ImportError:
        try:
            return json.loads(text)
        except ValueError:
            return text


def _key(part):
    return int(part) if re.fullmatch(r"\d+", part) else part


def set_dotted(config, dotted, value):
    parts = [_key(part) for part in dotted.split(".")]
    node = config
    for position, part in enumerate(parts[:-1]):
        following = parts[position + 1]
        if isinstance(node, list):
            if not isinstance(part, int) or part >= len(node):
                raise ConfigError(f"{dotted}: index {part} is out of range")
            node = node[part]
            continue
        if node.get(part) is None:
            node[part] = [] if isinstance(following, int) else {}
        node = node[part]
    last = parts[-1]
    if isinstance(node, list):
        if not isinstance(last, int) or last > len(node):
            raise ConfigError(f"{dotted}: index {last} is out of range")
        if last == len(node):
            node.append(value)
        else:
            node[last] = value
    else:
        node[last] = value


def load_config(source, overrides=None):
    """Load a config path or mapping and apply ``key=value`` / mapping overrides.

    Returns the raw (unexpanded) config with ``_config_dir`` set for path resolution.
    """
    if isinstance(source, (str, Path)):
        config = _load_file(source)
        config_dir = str(Path(source).resolve().parent)
    elif isinstance(source, dict):
        config = copy.deepcopy(source)
        config_dir = config.pop("_config_dir", None)
        parent = config.pop("extends", None)
        if parent:
            base = Path(parent) if config_dir is None else Path(config_dir) / parent
            config = deep_merge(_load_file(base), config)
    else:
        raise ConfigError("config must be a file path or a mapping")
    if isinstance(overrides, dict):
        overrides = [f"{key}={json.dumps(value)}" for key, value in overrides.items()]
    for item in overrides or []:
        if "=" not in item:
            raise ConfigError(f"Override {item!r} must look like key.path=value")
        key, value = item.split("=", 1)
        set_dotted(config, key.strip(), parse_value(value))
    config["_config_dir"] = config_dir
    return config


def _slug(value):
    if isinstance(value, list):
        return "+".join(_slug(item) for item in value) or "none"
    if isinstance(value, dict):
        value = value.get("method", "") + "".join(
            f"-{k}{v}"
            for k, v in sorted(value.items())
            if k != "method" and not isinstance(v, (dict, list))
        )
    text = re.sub(r"[^A-Za-z0-9_.-]+", "-", str(value)).strip("-.")
    return text[:60] or "x"


def expand_sweep(config):
    """Return ``[(run_name, config)]``: one run per point of the sweep grid."""
    sweep = config.get("sweep") or {}
    if not isinstance(sweep, dict):
        raise ConfigError("sweep must map dotted keys to lists of values")
    base = {key: value for key, value in config.items() if key != "sweep"}
    if not sweep:
        return [("default", base)]
    keys = list(sweep)
    for key in keys:
        if not isinstance(sweep[key], list) or not sweep[key]:
            raise ConfigError(f"sweep.{key} must be a nonempty list")
    runs, names = [], set()
    for values in itertools.product(*(sweep[key] for key in keys)):
        run = copy.deepcopy(base)
        parts = []
        for key, value in zip(keys, values):
            set_dotted(run, key, copy.deepcopy(value))
            parts.append(f"{key.split('.')[-1]}={_slug(value)}")
        name = "__".join(parts)
        if name in names or len(name) > 150:
            name = name[:120] + "__" + config_hash(run)[:8]
        names.add(name)
        runs.append((name, run))
    return runs


def config_hash(config):
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    return hashlib.sha256(json.dumps(clean, sort_keys=True, default=str).encode()).hexdigest()


def normalize(config):
    """Fill defaults and check structure of one (already sweep-expanded) run config."""
    config = copy.deepcopy(config)
    unknown = set(config) - TOP_LEVEL - {"_config_dir"}
    if unknown:
        raise ConfigError(f"Unknown top-level key(s): {', '.join(sorted(unknown))}")
    model = config.get("model")
    if isinstance(model, str):
        model = {"id": model}
    if not isinstance(model, dict):
        raise ConfigError("model must be a model ID string or a mapping with 'id'")
    bad = set(model) - set(MODEL_DEFAULTS)
    if bad:
        raise ConfigError(f"Unknown model key(s): {', '.join(sorted(bad))}")
    model = {**MODEL_DEFAULTS, **model}
    if not isinstance(model["id"], str) or not model["id"].strip():
        raise ConfigError("model.id must be a Hugging Face model ID or local path")
    if model["dtype"] not in DTYPES:
        raise ConfigError(f"model.dtype must be one of {', '.join(sorted(DTYPES))}")
    config["model"] = model

    generation = config.get("generation") or {}
    bad = set(generation) - set(GENERATION_DEFAULTS)
    if bad:
        raise ConfigError(f"Unknown generation key(s): {', '.join(sorted(bad))}")
    config["generation"] = {**GENERATION_DEFAULTS, **generation}
    if config["generation"]["batch_size"] < 1 or config["generation"]["max_new_tokens"] < 1:
        raise ConfigError("generation.batch_size and max_new_tokens must be positive")

    quantization = config.get("quantization")
    if isinstance(quantization, str):
        quantization = {"method": quantization}
    config["quantization"] = quantization or {"method": "none"}
    for key in ("defenses", "approximations", "evaluations"):
        value = config.get(key) or []
        if isinstance(value, dict):
            value = [value]
        if not isinstance(value, list):
            raise ConfigError(f"{key} must be a list of mappings")
        config[key] = value
    order = config.get("order") or list(DEFAULT_ORDER)
    if sorted(order) != sorted(DEFAULT_ORDER):
        raise ConfigError(f"order must be a permutation of {DEFAULT_ORDER}")
    config["order"] = order
    config.setdefault("name", "experiment")
    config.setdefault("results_dir", "results")
    config.setdefault("plugins", [])
    config["seed"] = int(config.get("seed", 0))
    if not re.fullmatch(r"[A-Za-z0-9_.-]+", config["name"]):
        raise ConfigError("name may contain only letters, digits, '_', '.', '-'")
    return config


def build_components(config):
    """Instantiate (and so validate) every component of a normalized config."""
    try:
        components = {
            "defenses": [DEFENSES.build(spec) for spec in config["defenses"]],
            "quantization": QUANTIZATIONS.build(config["quantization"]),
            "approximations": [APPROXIMATIONS.build(spec) for spec in config["approximations"]],
            "evaluations": [EVALUATIONS.build(spec) for spec in config["evaluations"]],
        }
    except KeyError as exc:
        raise ConfigError(exc.args[0]) from None
    keys = [evaluation.key for evaluation in components["evaluations"]]
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    if duplicates:
        raise ConfigError(
            f"Evaluation(s) {', '.join(duplicates)} appear twice; give each a distinct 'label'"
        )
    order = config["order"]
    quantization = components["quantization"]
    if (
        components["defenses"]
        and getattr(quantization, "replaces_weights", False)
        and order.index("defenses") < order.index("quantization")
    ):
        raise ConfigError(
            f"{quantization.name} loads its own weights, so defenses before it would be "
            "discarded; put defenses after quantization in 'order'"
        )
    if quantization.stage in {"load", "checkpoint"}:
        # These reload weights from disk, which would discard in-memory approximations.
        if (
            order.index("approximations") < order.index("quantization")
            and components["approximations"]
        ):
            raise ConfigError(
                f"{quantization.name} reloads the checkpoint, so it must come before approximations"
            )
    return components
