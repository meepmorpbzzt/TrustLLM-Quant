"""Shipped example configs and plugins stay valid."""

from pathlib import Path

import pytest
import torch
from conftest import logits, write_json
from trustllm_quant import run_experiment
from trustllm_quant.quantization.primitives import iter_linears
from trustllm_quant.registry import APPROXIMATIONS, EVALUATIONS, QUANTIZATIONS, load_plugins

EXAMPLES = Path(__file__).resolve().parents[2] / "examples" / "quant"
CONFIGS = sorted(path for path in EXAMPLES.glob("*.yaml") if path.name != "base.yaml")


@pytest.mark.parametrize("config", CONFIGS, ids=lambda path: path.stem)
def test_example_configs_validate(config):
    planned = run_experiment(config, dry_run=True)
    assert planned and all(item["config"]["model"]["id"] for item in planned)
    names = [item["run"] for item in planned]
    assert len(names) == len(set(names))


def test_quantization_sweep_covers_every_method():
    names = [
        item["run"] for item in run_experiment(EXAMPLES / "quantization_sweep.yaml", dry_run=True)
    ]
    for method in (
        "none",
        "rtn",
        "smoothquant",
        "omniquant_lwc",
        "llm_int8",
        "bitsandbytes",
        "gptq",
        "awq",
    ):
        assert any(name.startswith(f"quantization={method}") for name in names), method


def test_example_plugin_methods_work(bundle, context, tmp_path):
    load_plugins([str(EXAMPLES / "plugins" / "custom_methods.py")])
    reference = logits(bundle.model)
    QUANTIZATIONS.build({"method": "fp8_e4m3_sim"}).apply(bundle, context)
    for _, module in iter_linears(bundle.model):
        scale = module.weight.abs().amax(dim=1, keepdim=True) / 448.0
        roundtrip = (module.weight / scale).to(torch.float8_e4m3fn).float() * scale
        torch.testing.assert_close(module.weight, roundtrip)
    assert not torch.equal(logits(bundle.model), reference)
    data = write_json(tmp_path / "prompts.json", [{"prompt": "hello"}, {"prompt": "the cat"}])
    result = EVALUATIONS.build(
        {"method": "response_length", "dataset": {"path": str(data)}, "max_new_tokens": 3}
    ).run(bundle, context)
    assert result["samples"] == 2 and 0 <= result["mean_tokens"] <= 3
    with pytest.raises(NotImplementedError, match="2 attention modules"):
        APPROXIMATIONS.build({"method": "softmax_approx_template"}).apply(bundle, context)
