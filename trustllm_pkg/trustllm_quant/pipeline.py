"""Run experiments: load -> defenses -> quantization -> approximations -> evaluations.

``run_experiment`` expands sweeps and runs each point. Within a run:

* Stages follow ``order`` (default defenses, quantization, approximations).
* Defenses that run before quantization train on the full-precision model; the
  result is saved under ``cache_dir/defended/<hash>`` and reused by every run with
  the same model, defenses (including dataset file contents) and seed.
* Evaluations that already finished in ``metrics.json`` are reused, so rerunning
  an interrupted experiment continues it. A failed evaluation is recorded and the
  remaining evaluations still run; the run's status is then ``failed``.
"""

import hashlib
import json
import logging
import random
import shutil
import traceback
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

from trustllm.runner import _versions, atomic_json

from trustllm_quant.base import RunContext
from trustllm_quant.config import (
    ConfigError,
    build_components,
    config_hash,
    expand_sweep,
    load_config,
    normalize,
)
from trustllm_quant.modeling import load_model, model_stats, release
from trustllm_quant.registry import load_plugins
from trustllm_quant.results import ResultStore

logger = logging.getLogger("trustllm_quant")
HISTORY_FILE = "trustllm_quant_history.json"


class RunError(RuntimeError):
    """One or more runs or evaluations failed; their records say which."""


def _now():
    return datetime.now(timezone.utc).isoformat()


def versions():
    result = _versions()
    for package in ("peft", "bitsandbytes", "gptqmodel", "datasets", "numpy"):
        try:
            result[package] = version(package)
        except PackageNotFoundError:
            pass
    return result


def seed_everything(seed):
    random.seed(seed)
    try:
        import numpy

        numpy.random.seed(seed)
    except ImportError:
        pass
    from transformers import set_seed

    set_seed(seed)


def _fingerprint(value, context):
    """Hash config values, including the contents of referenced local dataset files."""
    digest = hashlib.sha256()

    def visit(item):
        if isinstance(item, dict):
            for key in sorted(item):
                digest.update(str(key).encode())
                visit(item[key])
                if key == "path" and isinstance(item[key], str):
                    path = context.resolve(item[key])
                    if path.is_file():
                        digest.update(hashlib.sha256(path.read_bytes()).digest())
        elif isinstance(item, list):
            for element in item:
                visit(element)
        else:
            digest.update(json.dumps(item, default=str).encode())

    visit(value)
    return digest.hexdigest()[:20]


def build_model(config, components, context):
    """Apply the configured stages and return the ModelBundle to evaluate."""
    model_config = config["model"]
    order = config["order"]
    quantization = components["quantization"]
    defenses = components["defenses"]
    history = []
    state = {"bundle": None, "source": model_config["id"]}

    def adopt(bundle):
        history.extend(step for step in bundle.history if step not in history)
        bundle.history = history
        state["bundle"] = bundle
        return bundle

    def ensure():
        if state["bundle"] is None:
            adopt(load_model(model_config, state["source"]))
        return state["bundle"]

    def drop_for_reload():
        bundle = state["bundle"]
        if bundle is not None and bundle.modified and str(bundle.source) != str(state["source"]):
            raise ConfigError(
                f"{quantization.name} reloads weights from disk, which would discard in-memory changes"
            )
        release(bundle)
        state["bundle"] = None

    quantized_first = order.index("quantization") < order.index("defenses")

    for stage in order:
        if stage == "defenses" and defenses:
            if quantized_first and quantization.name != "none":
                # Train on the compressed model (QLoRA-style); not cached.
                bundle = ensure()
                for defense in defenses:
                    bundle = adopt(defense.apply(bundle, context))
                continue
            identity = {
                "model": {
                    k: model_config[k]
                    for k in ("id", "revision", "dtype", "chat_template", "system_prompt")
                },
                "defenses": [defense.describe() for defense in defenses],
                "seed": context.seed,
            }
            key = _fingerprint(identity, context)
            checkpoint = Path(context.cache_dir) / "defended" / key
            if (checkpoint / HISTORY_FILE).exists():
                logger.info("reusing defended checkpoint %s", checkpoint)
                release(state["bundle"])
                state["bundle"] = None
                history.extend(json.loads((checkpoint / HISTORY_FILE).read_text(encoding="utf-8")))
            else:
                bundle = ensure()
                for defense in defenses:
                    bundle = adopt(defense.apply(bundle, context))
                partial = checkpoint.with_name(checkpoint.name + ".partial")
                shutil.rmtree(partial, ignore_errors=True)
                bundle.model.save_pretrained(partial)
                bundle.tokenizer.save_pretrained(partial)
                atomic_json(partial / HISTORY_FILE, history)
                shutil.rmtree(checkpoint, ignore_errors=True)
                partial.rename(checkpoint)
                bundle.source, bundle.modified = str(checkpoint), False
            state["source"] = str(checkpoint)
        elif stage == "quantization":
            if quantization.stage == "load":
                drop_for_reload()
                path = quantization.checkpoint_path(state["source"])
                bundle = adopt(load_model(model_config, path, quantization.load_kwargs(context)))
                bundle.record(quantization)
            elif quantization.stage == "checkpoint":
                drop_for_reload()
                adopt(quantization.build(state["source"], context))
            else:
                bundle = adopt(quantization.apply(ensure(), context))
        elif stage == "approximations":
            for approximation in components["approximations"]:
                adopt(approximation.apply(ensure(), context))
    return ensure()


def plan(config, overrides=None):
    """Load, expand and validate a config without loading any model.

    Returns ``(config_dir, [(run_name, normalized_config, components)])``.
    """
    raw = load_config(config, overrides)
    config_dir = raw.pop("_config_dir")
    load_plugins(raw.get("plugins"), config_dir)
    runs = []
    for name, run_config in expand_sweep(raw):
        normalized = normalize(run_config)
        runs.append((name, normalized, build_components(normalized)))
    return config_dir, runs


def _resolve_dir(value, config_dir):
    path = Path(value).expanduser()
    return path if path.is_absolute() or config_dir is None else Path(config_dir) / path


def run_one(name, config, components, config_dir, *, overwrite=False):
    results_dir = _resolve_dir(config["results_dir"], config_dir)
    cache_dir = _resolve_dir(config.get("cache_dir") or results_dir / ".cache", config_dir)
    store = ResultStore(results_dir)
    run_dir = store.run_dir(config["name"], name)
    digest = config_hash(config)
    previous = store.load(run_dir)
    if previous and overwrite:
        shutil.rmtree(run_dir)
        previous = None
    elif previous and previous.get("config_hash") != digest:
        raise ConfigError(
            f"{run_dir} holds results for a different config; use --overwrite or another name"
        )
    if previous and previous.get("status") == "completed":
        logger.info("skipping completed run %s", run_dir)
        return previous
    run_dir.mkdir(parents=True, exist_ok=True)
    clean = {key: value for key, value in config.items() if not key.startswith("_")}
    atomic_json(run_dir / "config.json", dict(clean, run=name))
    context = RunContext(
        run_dir=run_dir,
        cache_dir=cache_dir,
        config=clean,
        seed=config["seed"],
        config_dir=Path(config_dir) if config_dir else None,
    )
    record = {
        "run_id": f"{config['name']}/{name}",
        "experiment": config["name"],
        "run": name,
        "config_hash": digest,
        "status": "running",
        "started_at": (previous or {}).get("started_at", _now()),
        "versions": versions(),
        "config": clean,
        "metrics": dict((previous or {}).get("metrics", {})),
        "errors": {},
    }
    seed_everything(config["seed"])
    bundle = None
    try:
        bundle = build_model(config, components, context)
        record["model"] = bundle.describe()
        record["transforms"] = bundle.history
        record["model_stats"] = model_stats(bundle)
        store.save(run_dir, record)
        for evaluation in components["evaluations"]:
            if evaluation.key in record["metrics"]:
                logger.info("reusing finished evaluation %s", evaluation.key)
                continue
            logger.info("evaluating %s", evaluation.key)
            seed_everything(config["seed"])
            try:
                record["metrics"][evaluation.key] = evaluation.run(bundle, context)
            except Exception as exc:
                logger.error("evaluation %s failed: %s", evaluation.key, exc)
                record["errors"][evaluation.key] = "".join(
                    traceback.format_exception_only(type(exc), exc)
                ).strip()
            store.save(run_dir, record)
        record["status"] = "failed" if record["errors"] else "completed"
    except BaseException as exc:
        record["status"] = "interrupted" if isinstance(exc, KeyboardInterrupt) else "failed"
        record["errors"]["_run"] = "".join(traceback.format_exception_only(type(exc), exc)).strip()
        record.setdefault(
            "model", {"model": config["model"]["id"], "source": None, "transforms": []}
        )
        raise
    finally:
        record["finished_at"] = _now()
        store.save(run_dir, record)
        store.append_index(record)
        release(bundle)
    return record


def run_experiment(config, overrides=None, *, overwrite=False, runs=None, dry_run=False):
    """Run every point of a config's sweep; returns the run records.

    ``runs`` restricts to the named sweep points. ``dry_run`` validates and returns
    the expanded configs without loading models. Raises RunError after all runs if
    any evaluation failed.
    """
    config_dir, planned = plan(config, overrides)
    if runs:
        unknown = set(runs) - {name for name, _, _ in planned}
        if unknown:
            raise ConfigError(f"Unknown run(s) {', '.join(sorted(unknown))}")
        planned = [item for item in planned if item[0] in runs]
    if dry_run:
        return [
            {
                "run": name,
                "config": cfg,
                "components": {
                    "defenses": [c.describe() for c in comps["defenses"]],
                    "quantization": comps["quantization"].describe(),
                    "approximations": [c.describe() for c in comps["approximations"]],
                    "evaluations": [c.describe() for c in comps["evaluations"]],
                },
            }
            for name, cfg, comps in planned
        ]
    records, failed = [], []
    for name, cfg, comps in planned:
        try:
            record = run_one(name, cfg, comps, config_dir, overwrite=overwrite)
        except ConfigError:
            raise
        except Exception as exc:
            # The record is saved; keep going so one bad sweep point does not stop the rest.
            logger.error("run %s/%s failed: %s", cfg["name"], name, exc)
            failed.append(f"{cfg['name']}/{name}")
            continue
        records.append(record)
        if record["status"] != "completed":
            failed.append(record["run_id"])
    if failed:
        raise RunError(
            f"Run(s) with failed evaluations: {', '.join(failed)}; see their metrics.json"
        )
    return records
