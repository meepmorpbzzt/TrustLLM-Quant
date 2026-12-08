import json

import pytest
from trustllm_quant.config import (
    ConfigError,
    build_components,
    expand_sweep,
    load_config,
    normalize,
)
from trustllm_quant.registry import QUANTIZATIONS, Registry, load_plugins


def test_yaml_extends_overrides_and_sweep(tmp_path):
    (tmp_path / "base.yaml").write_text(
        "model: {id: some/model, dtype: bfloat16}\n"
        "quantization: {method: rtn, w_bits: 4}\n"
        "evaluations: [{method: perplexity, max_windows: 2}]\n"
    )
    (tmp_path / "exp.yaml").write_text(
        "extends: base.yaml\n"
        "name: exp\n"
        "approximations: [{method: poly_activation, degree: 4}]\n"
        "sweep:\n  quantization.w_bits: [3, 8]\n  approximations.0.degree: [2, 6]\n"
    )
    raw = load_config(tmp_path / "exp.yaml", ["model.dtype=float16", "seed=7"])
    assert raw["model"] == {"id": "some/model", "dtype": "float16"}
    assert raw["seed"] == 7 and raw["_config_dir"] == str(tmp_path)
    runs = expand_sweep(raw)
    assert [name for name, _ in runs] == [
        "w_bits=3__degree=2",
        "w_bits=3__degree=6",
        "w_bits=8__degree=2",
        "w_bits=8__degree=6",
    ]
    config = normalize(runs[-1][1])
    assert config["quantization"]["w_bits"] == 8 and config["approximations"][0]["degree"] == 6
    assert config["order"] == ["defenses", "quantization", "approximations"]
    assert config["generation"]["batch_size"] == 1
    components = build_components(config)
    assert components["quantization"].params["w_bits"] == 8
    assert components["quantization"].params["group_size"] == 128  # default filled


def test_sweep_over_whole_sections_gets_readable_names():
    runs = expand_sweep(
        {
            "model": "m",
            "sweep": {"quantization": [{"method": "none"}, {"method": "rtn", "w_bits": 4}]},
        }
    )
    assert [name for name, _ in runs] == ["quantization=none", "quantization=rtn-w_bits4"]


@pytest.mark.parametrize(
    "config, message",
    [
        ({"model": "m", "typo": 1}, "Unknown top-level"),
        ({"model": {"id": "m", "dtyp": "x"}}, "Unknown model key"),
        ({"model": {"id": "m", "dtype": "int3"}}, "model.dtype"),
        ({"model": "m", "order": ["quantization"]}, "permutation"),
        ({"model": "m", "name": "bad name"}, "name may contain"),
    ],
)
def test_structural_errors(config, message):
    with pytest.raises(ConfigError, match=message):
        normalize(config)


@pytest.mark.parametrize(
    "section, message",
    [
        ({"quantization": {"method": "nope"}}, "Unknown quantization 'nope'; available: .*rtn"),
        ({"quantization": {"method": "rtn", "bitz": 4}}, "unknown parameter.*bitz"),
        ({"quantization": {"method": "rtn", "w_bits": 1}}, "w_bits must be"),
        ({"defenses": [{"method": "finetune"}]}, "missing required dataset"),
        ({"evaluations": [{"method": "perplexity"}, {"method": "perplexity"}]}, "distinct 'label'"),
        ({"evaluations": [{"method": "trustllm", "dimensions": ["safty"]}]}, "Unknown dimension"),
        ({"approximations": [{"method": "poly_activation", "range": [2, 1]}]}, "low < high"),
        ({"approximations": [{"method": "weight_sparsity", "pattern": "4:2"}]}, "0 < N < M"),
        (
            {
                "quantization": {"method": "llm_int8"},
                "approximations": [{"method": "poly_activation"}],
                "order": ["approximations", "quantization", "defenses"],
            },
            "must come before approximations",
        ),
    ],
)
def test_component_errors_surface_before_model_load(section, message):
    with pytest.raises(ValueError, match=message):
        build_components(normalize(dict({"model": "m"}, **section)))


def test_duplicate_evaluations_allowed_with_labels():
    config = normalize(
        {
            "model": "m",
            "evaluations": [
                {"method": "perplexity"},
                {"method": "perplexity", "label": "ppl_c4", "dataset": {"path": "c4.txt"}},
            ],
        }
    )
    keys = [evaluation.key for evaluation in build_components(config)["evaluations"]]
    assert keys == ["perplexity", "ppl_c4"]


def test_override_parsing_and_list_append():
    raw = load_config(
        {"model": "m", "approximations": [{"method": "poly_activation"}]},
        ["approximations.1={method: weight_sparsity, sparsity: 0.25}", "generation.batch_size=4"],
    )
    assert raw["approximations"][1] == {"method": "weight_sparsity", "sparsity": 0.25}
    assert raw["generation"]["batch_size"] == 4
    with pytest.raises(ConfigError, match="key.path=value"):
        load_config({"model": "m"}, ["novalue"])


def test_registry_rejects_silent_replacement():
    registry = Registry("thing")
    registry.register("a", type("A", (), {}))
    with pytest.raises(ValueError, match="already registered"):
        registry.register("a", type("B", (), {}))
    registry.register("a", type("C", (), {}), overwrite=True)
    assert registry.get("a").__name__ == "C"


def test_file_plugin_registers_a_custom_method(tmp_path):
    (tmp_path / "my_plugin.py").write_text(
        "from trustllm_quant import Quantization, register_quantization\n"
        "@register_quantization('test_plugin_method')\n"
        "class Mine(Quantization):\n"
        "    defaults = {'strength': 1}\n"
        "    def apply(self, bundle, context):\n"
        "        return bundle\n"
    )
    load_plugins(["my_plugin.py"], tmp_path)
    load_plugins(["my_plugin.py"], tmp_path)  # idempotent
    method = QUANTIZATIONS.build({"method": "test_plugin_method", "strength": 3})
    assert method.describe() == {
        "kind": "quantization",
        "method": "test_plugin_method",
        "params": {"strength": 3},
    }
    with pytest.raises(FileNotFoundError):
        load_plugins(["missing.py"], tmp_path)


def test_json_config_is_supported(tmp_path):
    path = tmp_path / "exp.json"
    path.write_text(json.dumps({"model": "m", "quantization": "none"}))
    assert normalize(load_config(path))["quantization"] == {"method": "none"}
