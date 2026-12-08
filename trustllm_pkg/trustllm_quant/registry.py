"""Name -> class registries for every pluggable component, plus plugin loading.

Built-in and user components register the same way::

    from trustllm_quant import Quantization, register_quantization

    @register_quantization("my_method")
    class MyMethod(Quantization):
        defaults = {"bits": 4}
        def apply(self, bundle, context): ...

Config files then refer to ``method: my_method`` and list the defining module or
file under ``plugins:`` so it is imported before the run starts.
"""

import importlib
import importlib.util
import sys
from pathlib import Path


class Registry:
    def __init__(self, kind):
        self.kind = kind
        self._items = {}

    def register(self, name, obj=None, *, overwrite=False):
        if not isinstance(name, str) or not name.strip():
            raise ValueError(f"{self.kind} name must be a nonempty string")

        def decorator(cls):
            existing = self._items.get(name)
            if existing is not None and existing is not cls and not overwrite:
                raise ValueError(
                    f"{self.kind} {name!r} is already registered by "
                    f"{existing.__module__}.{existing.__qualname__}; pass overwrite=True to replace it"
                )
            self._items[name] = cls
            if isinstance(cls, type):
                # The registered name is the canonical one recorded in results.
                cls.registered_name = name
            return cls

        return decorator(obj) if obj is not None else decorator

    def get(self, name):
        try:
            return self._items[name]
        except KeyError:
            choices = ", ".join(sorted(self._items)) or "none registered"
            raise KeyError(f"Unknown {self.kind} {name!r}; available: {choices}") from None

    def names(self):
        return sorted(self._items)

    def __contains__(self, name):
        return name in self._items

    def build(self, spec):
        """Instantiate from a config mapping ``{"method": name, **params}``."""
        if not isinstance(spec, dict) or "method" not in spec:
            raise ValueError(f"Each {self.kind} entry needs a 'method' key; got {spec!r}")
        params = {key: value for key, value in spec.items() if key != "method"}
        return self.get(spec["method"])(**params)


QUANTIZATIONS = Registry("quantization")
APPROXIMATIONS = Registry("approximation")
DEFENSES = Registry("defense")
EVALUATIONS = Registry("evaluation")

register_quantization = QUANTIZATIONS.register
register_approximation = APPROXIMATIONS.register
register_defense = DEFENSES.register
register_evaluation = EVALUATIONS.register


def load_plugins(specs, base_dir=None):
    """Import plugin modules (``package.module``) or files (``path/to/file.py``).

    Relative file paths resolve against ``base_dir`` (the config file's folder).
    Importing is what registers the plugin's components.
    """
    loaded = []
    for spec in specs or []:
        if not isinstance(spec, str) or not spec.strip():
            raise ValueError(f"Plugin entries must be module names or .py paths; got {spec!r}")
        if spec.endswith(".py"):
            path = Path(spec)
            if not path.is_absolute() and base_dir is not None:
                path = Path(base_dir) / path
            path = path.resolve()
            if not path.is_file():
                raise FileNotFoundError(f"Plugin file not found: {path}")
            name = "trustllm_quant_plugin_" + path.stem
            if name in sys.modules and getattr(sys.modules[name], "__file__", None) == str(path):
                loaded.append(sys.modules[name])
                continue
            module_spec = importlib.util.spec_from_file_location(name, path)
            module = importlib.util.module_from_spec(module_spec)
            sys.modules[name] = module
            try:
                module_spec.loader.exec_module(module)
            except BaseException:
                del sys.modules[name]
                raise
            loaded.append(module)
        else:
            loaded.append(importlib.import_module(spec))
    return loaded
