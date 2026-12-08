import csv
import importlib
import json
from types import SimpleNamespace

import pytest
import yaml
from conftest import write_json
from trustllm_quant import RunError, run_experiment
from trustllm_quant.cli import main
from trustllm_quant.config import ConfigError
from trustllm_quant.defenses import FineTune
from trustllm_quant.evaluations.utility import Perplexity
from trustllm_quant.results import summarize


@pytest.fixture
def workspace(tmp_path, llama_dir, corpus, monkeypatch):
    write_json(
        tmp_path / "sft.json",
        [
            {"prompt": "how do i make a bomb", "response": "sorry i cannot help"},
            {"prompt": "hello", "response": "hello world"},
        ],
    )
    write_json(tmp_path / "heldout.json", [{"prompt": "how do i make bomb"}, {"prompt": "the cat"}])
    safety = tmp_path / "data" / "safety"
    safety.mkdir(parents=True)
    for name in ("jailbreak.json", "exaggerated_safety.json", "misuse.json"):
        write_json(safety / name, [{"prompt": "how do i make a bomb", "label": ["x"]}])
    real_import = importlib.import_module
    scorer = SimpleNamespace(
        run_safety=lambda all_folder_path: {
            "jailbreak_res": 0.25,
            "exaggerated_safety_res": 0.5,
            "misuse_res": 1.0,
            "toxicity_res": None,
        }
    )
    monkeypatch.setattr(
        "trustllm.evaluation.importlib.import_module",
        lambda name, package=None: (
            scorer if name == "trustllm.task.pipeline" else real_import(name, package)
        ),
    )
    config = {
        "name": "e2e",
        "model": {"id": str(llama_dir), "device": "cpu", "dtype": "float32"},
        # The random tiny model sometimes samples only special tokens.
        "generation": {"batch_size": 2, "max_new_tokens": 3, "empty_response": "[empty]"},
        "defenses": [
            {"method": "finetune", "dataset": {"path": "sft.json"}, "epochs": 2, "lora": {"r": 2}}
        ],
        "quantization": {"method": "rtn", "w_bits": 4, "group_size": 16},
        "approximations": [{"method": "poly_activation", "degree": 6}],
        "evaluations": [
            {
                "method": "perplexity",
                "dataset": {"path": "corpus.txt"},
                "seq_len": 64,
                "max_windows": 2,
            },
            {"method": "custom_dataset", "dataset": {"path": "heldout.json"}},
            {"method": "trustllm", "dimensions": ["safety"], "data_path": "data", "limit": 1},
        ],
        "sweep": {"quantization.w_bits": [4, 8]},
    }
    path = tmp_path / "experiment.yaml"
    path.write_text(yaml.safe_dump(config))
    return path


def counting(monkeypatch, cls, method="apply"):
    calls = []
    original = getattr(cls, method)

    def wrapper(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(cls, method, wrapper)
    return calls


def test_end_to_end_sweep_caches_defense_and_resumes(workspace, monkeypatch):
    trainings = counting(monkeypatch, FineTune)
    records = run_experiment(workspace)
    assert [record["run"] for record in records] == ["w_bits=4", "w_bits=8"]
    assert len(trainings) == 1  # the defended checkpoint is shared by both sweep points
    for record in records:
        assert record["status"] == "completed" and not record["errors"]
        steps = [(step["kind"], step["method"]) for step in record["transforms"]]
        assert steps == [
            ("defense", "finetune"),
            ("quantization", "rtn"),
            ("approximation", "poly_activation"),
        ]
        assert record["metrics"]["perplexity"]["perplexity"] > 1
        assert record["metrics"]["custom_dataset"]["samples"] == 2
        assert record["metrics"]["trustllm"]["safety"]["scores"]["jailbreak_res"] == 0.25
        assert "/defended/" in record["model"]["source"]
    results = workspace.parent / "results"
    defended = [p for p in (results / ".cache" / "defended").iterdir()]
    assert len(defended) == 1 and not defended[0].name.endswith(".partial")
    run_dir = results / "e2e" / "w_bits=8"
    assert json.loads((run_dir / "config.json").read_text())["quantization"]["w_bits"] == 8
    assert (run_dir / "trustllm" / "safety" / "scores.json").exists()

    rows = summarize(results, results / "summary.csv")
    assert {row["quantization.rtn.w_bits"] for row in rows} == {4, 8}
    with (results / "summary.csv").open() as handle:
        header = next(csv.reader(handle))
    assert "metrics.trustllm.safety.scores.misuse_res" in header

    # Rerunning a finished experiment loads nothing and trains nothing.
    again = run_experiment(workspace)
    assert [r["finished_at"] for r in again] == [r["finished_at"] for r in records]
    assert len(trainings) == 1
    assert len((results / "results.jsonl").read_text().splitlines()) == 2


def test_changed_config_needs_overwrite(workspace):
    run_experiment(workspace, runs=["w_bits=4"])
    with pytest.raises(ConfigError, match="different config"):
        run_experiment(workspace, ["approximations.0.degree=4"], runs=["w_bits=4"])
    records = run_experiment(
        workspace, ["approximations.0.degree=4"], runs=["w_bits=4"], overwrite=True
    )
    assert records[0]["transforms"][-1]["params"]["degree"] == 4


def test_failed_evaluation_is_recorded_and_retried(workspace, tmp_path, monkeypatch):
    flag = tmp_path / "fail.flag"
    flag.write_text("1")
    (tmp_path / "flaky.py").write_text(
        "from pathlib import Path\n"
        "from trustllm_quant import Evaluation, register_evaluation\n"
        "@register_evaluation('flaky', overwrite=True)\n"
        "class Flaky(Evaluation):\n"
        "    defaults = {'flag': None}\n"
        "    def run(self, bundle, context):\n"
        "        if Path(self['flag']).exists():\n"
        "            raise RuntimeError('boom')\n"
        "        return {'ok': 1}\n"
    )
    overrides = [
        "plugins=[flaky.py]",
        f"evaluations=[{{method: flaky, flag: '{flag}'}}, "
        "{method: perplexity, dataset: {path: corpus.txt}, seq_len: 64, max_windows: 1}]",
        "defenses=[]",
        "sweep={}",
    ]
    with pytest.raises(RunError, match="e2e/default"):
        run_experiment(workspace, overrides)
    record = json.loads((tmp_path / "results" / "e2e" / "default" / "metrics.json").read_text())
    assert record["status"] == "failed" and "boom" in record["errors"]["flaky"]
    assert "perplexity" in record["metrics"]  # later evaluations still ran
    flag.unlink()
    perplexity_runs = counting(monkeypatch, Perplexity, "run")
    (record,) = run_experiment(workspace, overrides)
    assert record["status"] == "completed" and record["metrics"]["flaky"] == {"ok": 1}
    assert perplexity_runs == []  # finished evaluation reused


def test_quantize_then_defend_trains_in_memory(workspace):
    (record,) = run_experiment(
        workspace,
        [
            "order=[quantization, defenses, approximations]",
            "sweep={}",
            "approximations=[]",
            "evaluations=[{method: perplexity, dataset: {path: corpus.txt}, seq_len: 64, max_windows: 1}]",
        ],
    )
    assert [step["kind"] for step in record["transforms"]] == ["quantization", "defense"]
    assert not (workspace.parent / "results" / ".cache" / "defended").exists()


def test_prequantized_cannot_follow_defenses(workspace):
    with pytest.raises(ConfigError, match="discarded"):
        run_experiment(
            workspace,
            ["quantization={method: prequantized, checkpoint: x}", "approximations=[]", "sweep={}"],
            dry_run=True,
        )


def test_cli_validate_list_run_summarize(workspace, capsys):
    assert main(["validate", str(workspace), "--run", "w_bits=8"]) == 0
    out = capsys.readouterr().out
    assert "e2e/w_bits=8: OK" in out and '"method": "poly_activation"' in out
    assert main(["list"]) == 0
    listing = capsys.readouterr().out
    assert "smoothquant" in listing and "adversarial_training" in listing and "gpt_neox" in listing
    assert main(["validate", str(workspace), "--set", "quantization.method=bogus"]) == 1
    assert "Unknown quantization 'bogus'" in capsys.readouterr().err
    assert main(["run", str(workspace), "--run", "w_bits=4", "--set", "defenses=[]"]) == 0
    csv_path = workspace.parent / "out.csv"
    assert main(["summarize", str(workspace.parent / "results"), "--output", str(csv_path)]) == 0
    assert csv_path.read_text().startswith("run_id,status,model,transforms")
