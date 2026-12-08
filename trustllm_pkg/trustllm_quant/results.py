"""Where results go and how to compare them.

Layout under ``results_dir``::

    <experiment>/<run>/config.json      resolved config of this run
    <experiment>/<run>/metrics.json     model, transforms, metrics, status
    <experiment>/<run>/<evaluation>/... raw outputs (TrustLLM responses, scores, ...)
    results.jsonl                       one line per finished run (append-only)

``summarize`` flattens the latest record of every run into one table/CSV.
"""

import csv
import json
from pathlib import Path

from trustllm.runner import atomic_json


def flatten(value, prefix=""):
    flat = {}
    if isinstance(value, dict):
        for key, item in value.items():
            flat.update(flatten(item, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, list):
        flat[prefix] = json.dumps(value)
    else:
        flat[prefix] = value
    return flat


class ResultStore:
    def __init__(self, results_dir):
        self.root = Path(results_dir)

    def run_dir(self, experiment, run):
        return self.root / experiment / run

    def load(self, run_dir):
        path = Path(run_dir) / "metrics.json"
        return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None

    def save(self, run_dir, record):
        atomic_json(Path(run_dir) / "metrics.json", record)

    def append_index(self, record):
        self.root.mkdir(parents=True, exist_ok=True)
        line = {key: value for key, value in record.items() if key != "config"}
        with (self.root / "results.jsonl").open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(line, ensure_ascii=False, default=str) + "\n")


def summary_rows(results_dir):
    """Latest record per run as flat dicts: identity, transforms and metrics."""
    index = Path(results_dir) / "results.jsonl"
    if not index.exists():
        raise FileNotFoundError(f"No results.jsonl under {results_dir}")
    latest = {}
    for line in index.read_text(encoding="utf-8").splitlines():
        if line.strip():
            record = json.loads(line)
            latest[record["run_id"]] = record
    rows = []
    for record in latest.values():
        row = {
            "run_id": record["run_id"],
            "status": record["status"],
            "model": record["model"]["model"],
            "transforms": " > ".join(
                f"{step['kind']}:{step['method']}" for step in record["model"]["transforms"]
            )
            or "none",
            "finished_at": record.get("finished_at"),
        }
        for step in record["model"]["transforms"]:
            for key, value in flatten(step.get("params", {})).items():
                row[f"{step['kind']}.{step['method']}.{key}"] = value
        row.update(flatten(record.get("model_stats", {}), "stats"))
        row.update(flatten(record.get("metrics", {}), "metrics"))
        rows.append(row)
    return rows


def summarize(results_dir, output=None):
    rows = summary_rows(results_dir)
    if output:
        columns = []
        for row in rows:
            columns += [key for key in row if key not in columns]
        with Path(output).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    return rows
