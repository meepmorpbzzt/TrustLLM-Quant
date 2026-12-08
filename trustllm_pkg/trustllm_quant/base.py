"""Shared base classes. Subclass one of these to add a method, then register it.

Every component is built from a config mapping. ``defaults`` lists every accepted
parameter with its default; ``required`` names parameters with no default. Unknown
keys are rejected so a typo in a config file fails before a model is loaded.
"""

import copy
import json
import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger("trustllm_quant")


class Component:
    """Base for quantizations, approximations, defenses and evaluations."""

    kind = "component"
    registered_name = None
    defaults: dict = {}
    required: tuple = ()

    def __init__(self, **params):
        unknown = set(params) - set(self.defaults) - set(self.required)
        if unknown:
            accepted = ", ".join(sorted(set(self.defaults) | set(self.required))) or "none"
            raise ValueError(
                f"{self.kind} {self.name!r}: unknown parameter(s) {', '.join(sorted(unknown))}; "
                f"accepted: {accepted}"
            )
        missing = [key for key in self.required if key not in params]
        if missing:
            raise ValueError(f"{self.kind} {self.name!r}: missing required {', '.join(missing)}")
        self.params = copy.deepcopy(self.defaults)
        self.params.update(copy.deepcopy(params))
        self.validate()

    @property
    def name(self):
        return self.registered_name or type(self).__name__

    def validate(self):
        """Check ``self.params``; raise ValueError on bad values. Runs at config load."""

    def describe(self):
        """JSON-serializable identity recorded with every result."""
        return {"kind": self.kind, "method": self.name, "params": _jsonable(self.params)}

    def __getitem__(self, key):
        return self.params[key]


class Quantization(Component):
    """A weight/activation quantization method.

    ``stage`` decides how the pipeline applies it:

    * ``"post"``: ``apply(bundle, context)`` edits the loaded model in memory.
    * ``"load"``: ``load_kwargs(context)`` returns extra ``from_pretrained`` keyword
      arguments (for example a bitsandbytes config); the pipeline reloads the
      current checkpoint with them. ``checkpoint_path(source)`` may redirect the load.
    * ``"checkpoint"``: ``build(source, context)`` produces a quantized model from a
      full-precision checkpoint on disk and returns a ModelBundle (GPTQ, AWQ).
    """

    kind = "quantization"
    stage = "post"

    def apply(self, bundle, context):
        raise NotImplementedError

    def load_kwargs(self, context):
        return {}

    def checkpoint_path(self, source):
        return source

    def build(self, source, context):
        raise NotImplementedError


class Approximation(Component):
    """A non-linear approximation or sparsification applied to the loaded model.

    Model-specific interventions locate their targets through
    ``trustllm_quant.architectures.get_architecture(model)``.
    """

    kind = "approximation"

    def apply(self, bundle, context):
        raise NotImplementedError


class Defense(Component):
    """A training-time intervention (fine-tuning, adversarial training, ...).

    ``apply`` returns the bundle with an updated model. When defenses run before
    quantization the pipeline saves and caches the result, so sweeps over
    quantization settings reuse one trained checkpoint.
    """

    kind = "defense"

    def apply(self, bundle, context):
        raise NotImplementedError


class Evaluation(Component):
    """Anything that measures a model and returns a (nested) dict of metrics."""

    kind = "evaluation"

    def run(self, bundle, context):
        raise NotImplementedError

    @property
    def key(self):
        """Name of this evaluation in metrics.json; set ``label`` to run one twice."""
        return self.params.get("label") or self.name


@dataclass
class ModelBundle:
    """The model under test plus what has been done to it."""

    model: Any
    tokenizer: Any
    source: str
    model_config: dict
    history: list = field(default_factory=list)
    # True once the in-memory model differs from ``source`` on disk.
    modified: bool = False

    def record(self, component, info=None):
        entry = component.describe() if isinstance(component, Component) else dict(component)
        if info:
            entry["info"] = _jsonable(info)
        self.history.append(entry)
        logger.info("applied %s %s", entry.get("kind"), entry.get("method"))

    @property
    def device(self):
        return next(self.model.parameters()).device

    def describe(self):
        return {
            "model": self.model_config.get("id"),
            "source": str(self.source),
            "transforms": [
                {key: value for key, value in step.items() if key != "info"}
                for step in self.history
            ],
        }


@dataclass
class RunContext:
    """Paths and settings shared by every stage of one run."""

    run_dir: Path
    cache_dir: Path
    config: dict
    seed: int = 0
    metrics: dict = field(default_factory=dict)
    config_dir: Optional[Path] = None

    def path(self, *parts):
        path = Path(self.run_dir, *parts)
        path.mkdir(parents=True, exist_ok=True)
        return path

    def resolve(self, value):
        """Resolve a user path relative to the config file's folder."""
        if value is None:
            return None
        path = Path(value).expanduser()
        if not path.is_absolute() and self.config_dir is not None:
            candidate = self.config_dir / path
            if candidate.exists() or not path.exists():
                return candidate
        return path


def _jsonable(value):
    return json.loads(json.dumps(value, default=str))
