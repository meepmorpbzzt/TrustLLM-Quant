"""``trustllm-quant`` / ``python -m trustllm_quant`` command line."""

import argparse
import json
import logging
import sys


def parser():
    root = argparse.ArgumentParser(
        prog="trustllm-quant",
        description="Compress or defend a Hugging Face model, then measure trust and utility",
    )
    sub = root.add_subparsers(dest="command", required=True)
    for name, text in (
        ("run", "Run an experiment config"),
        ("validate", "Check a config; load no model"),
    ):
        command = sub.add_parser(name, help=text)
        command.add_argument("config", help="YAML or JSON experiment config")
        command.add_argument(
            "--set",
            dest="overrides",
            action="append",
            default=[],
            metavar="KEY=VALUE",
            help="Override a config value, e.g. --set quantization.w_bits=3 (repeatable)",
        )
        command.add_argument("--run", dest="runs", action="append", help="Only this sweep point")
    run = sub.choices["run"]
    run.add_argument(
        "--overwrite", action="store_true", help="Discard existing results of these runs"
    )
    sub.add_parser("list", help="List registered methods, defenses, evaluations and architectures")
    summary = sub.add_parser("summarize", help="Flatten results.jsonl into a table")
    summary.add_argument("results_dir")
    summary.add_argument("--output", help="CSV path to write")
    return root


def main(argv=None):
    args = parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    try:
        if args.command == "list":
            import trustllm_quant as tq
            from trustllm_quant.architectures import ARCHITECTURES

            for title, registry in (
                ("quantization", tq.QUANTIZATIONS),
                ("approximation", tq.APPROXIMATIONS),
                ("defense", tq.DEFENSES),
                ("evaluation", tq.EVALUATIONS),
            ):
                print(f"{title:14} " + ", ".join(registry.names()))
            print(f"{'architecture':14} " + ", ".join(sorted(ARCHITECTURES)))
        elif args.command == "summarize":
            from trustllm_quant.results import summarize

            rows = summarize(args.results_dir, args.output)
            if args.output:
                print(f"Wrote {len(rows)} run(s) to {args.output}")
            else:
                print(json.dumps(rows, indent=2, default=str))
        else:
            from trustllm_quant.pipeline import run_experiment

            if args.command == "validate":
                planned = run_experiment(args.config, args.overrides, runs=args.runs, dry_run=True)
                for item in planned:
                    print(f"{item['config']['name']}/{item['run']}: OK")
                    print(json.dumps(item["components"], indent=2))
            else:
                records = run_experiment(
                    args.config, args.overrides, overwrite=args.overwrite, runs=args.runs
                )
                for record in records:
                    print(f"{record['run_id']}: {record['status']}")
        return 0
    except KeyboardInterrupt:
        print("trustllm-quant: interrupted; rerun the same command to continue", file=sys.stderr)
        return 130
    except Exception as exc:  # report, don't dump a traceback for config/user errors
        logging.getLogger("trustllm_quant").debug("error", exc_info=True)
        print(f"trustllm-quant: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
