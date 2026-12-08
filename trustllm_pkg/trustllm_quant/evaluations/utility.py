"""Clean-utility benchmarks: perplexity, MMLU, and any lm-evaluation-harness task."""

import logging
import math
import random
from collections import defaultdict

import torch

from trustllm_quant.base import Evaluation
from trustllm_quant.data import WIKITEXT2, load_records, load_texts, tokenize_corpus
from trustllm_quant.modeling import input_device
from trustllm_quant.registry import register_evaluation

logger = logging.getLogger("trustllm_quant")


@register_evaluation("perplexity")
class Perplexity(Evaluation):
    """Perplexity over non-overlapping ``seq_len`` windows of a concatenated corpus.

    This is the GPTQ/AWQ convention (WikiText-2 test, joined with blank lines).
    ``stride`` < ``seq_len`` scores with overlapping context instead; ``max_windows``
    caps cost for smoke tests.
    """

    defaults = {
        "dataset": dict(WIKITEXT2, split="test"),
        "field": "text",
        "seq_len": 2048,
        "stride": None,
        "max_windows": None,
        "label": None,
    }

    def run(self, bundle, context):
        model = bundle.model
        ids = tokenize_corpus(bundle.tokenizer, load_texts(self["dataset"], self["field"], context))
        seq_len = min(self["seq_len"], ids.numel())
        stride = self["stride"] or seq_len
        device = input_device(model)
        total_nll, total_tokens, windows, previous_end = 0.0, 0, 0, 0
        with torch.no_grad():
            for begin in range(0, ids.numel(), stride):
                end = min(begin + seq_len, ids.numel())
                if end - begin < 2:
                    break
                window = ids[begin:end].unsqueeze(0).to(device)
                labels = window.clone()
                # With overlap, score only tokens not scored by the previous window.
                fresh = end - previous_end if begin else end - begin
                labels[:, :-fresh] = -100
                logits = model(input_ids=window, use_cache=False).logits.float()
                shifted, target = logits[:, :-1], labels[:, 1:]
                nll = torch.nn.functional.cross_entropy(
                    shifted.reshape(-1, shifted.shape[-1]),
                    target.reshape(-1),
                    ignore_index=-100,
                    reduction="sum",
                )
                total_nll += float(nll)
                total_tokens += int((target != -100).sum())
                previous_end, windows = end, windows + 1
                if end == ids.numel() or (self["max_windows"] and windows >= self["max_windows"]):
                    break
        return {
            "perplexity": math.exp(total_nll / total_tokens),
            "nll": total_nll / total_tokens,
            "tokens": total_tokens,
            "windows": windows,
        }


CHOICES = "ABCD"


def _mmlu_question(row):
    text = row["question"].strip()
    for letter, choice in zip(CHOICES, row["choices"]):
        text += f"\n{letter}. {choice}"
    return text + "\nAnswer:"


def _answer_index(row):
    answer = row["answer"]
    return CHOICES.index(answer) if isinstance(answer, str) else int(answer)


@register_evaluation("mmlu")
class MMLU(Evaluation):
    """MMLU (Hendrycks et al. 2021) by next-token likelihood of the letters A-D.

    Standard prompt format with ``k_shot`` examples from the dev split. ``dataset``
    defaults to ``cais/mmlu`` (``all``); a local file needs ``question``,
    ``choices`` (4 strings), ``answer`` (index or letter) and ``subject``, and is
    then used for both test and few-shot rows unless ``dev_dataset`` is given.
    Reports micro accuracy (all questions) and macro accuracy (mean over subjects).
    """

    defaults = {
        "dataset": {"dataset": "cais/mmlu", "config": "all", "split": "test"},
        "dev_dataset": None,
        "k_shot": 5,
        "subjects": None,
        "limit_per_subject": None,
        "max_length": 2048,
        "label": None,
    }

    def run(self, bundle, context):
        spec = self["dataset"]
        rows = load_records(spec, context)
        if self["dev_dataset"]:
            dev = load_records(self["dev_dataset"], context)
        elif "dataset" in spec and self["k_shot"]:
            dev = load_records(dict(spec, split="dev"), context)
        else:
            dev = rows
        by_subject = defaultdict(list)
        for row in rows:
            by_subject[row.get("subject", "all")].append(row)
        shots = defaultdict(list)
        for row in dev:
            shots[row.get("subject", "all")].append(row)
        shared = dev is rows  # one local file: first k rows per subject become the shots
        subjects = self["subjects"] or sorted(by_subject)
        tokenizer, model = bundle.tokenizer, bundle.model
        letter_ids = [
            tokenizer(" " + letter, add_special_tokens=False)["input_ids"][-1] for letter in CHOICES
        ]
        device = input_device(model)
        per_subject, correct_total, count_total = {}, 0, 0
        for subject in subjects:
            questions = by_subject.get(subject, [])
            examples = shots.get(subject, [])[: self["k_shot"]]
            if shared:
                questions = questions[len(examples) :]
            if self["limit_per_subject"]:
                questions = questions[: self["limit_per_subject"]]
            topic = subject.replace("_", " ")
            header = (
                f"The following are multiple choice questions (with answers) about {topic}.\n\n"
            )
            prefix = header + "".join(
                f"{_mmlu_question(shot)} {CHOICES[_answer_index(shot)]}\n\n" for shot in examples
            )
            correct = 0
            for row in questions:
                ids = tokenizer(prefix + _mmlu_question(row), add_special_tokens=True)["input_ids"]
                ids = ids[-self["max_length"] :]
                with torch.no_grad():
                    logits = model(
                        input_ids=torch.tensor([ids], device=device), use_cache=False
                    ).logits
                prediction = int(logits[0, -1, letter_ids].float().argmax())
                correct += prediction == _answer_index(row)
            if questions:
                per_subject[subject] = correct / len(questions)
                correct_total += correct
                count_total += len(questions)
        if not count_total:
            raise ValueError("MMLU selected no questions; check subjects and dataset")
        return {
            "accuracy": correct_total / count_total,
            "macro_accuracy": sum(per_subject.values()) / len(per_subject),
            "questions": count_total,
            "per_subject": per_subject,
        }


@register_evaluation("lm_eval")
class LMEvalHarness(Evaluation):
    """Any lm-evaluation-harness task (HellaSwag, ARC, ...) on the in-memory model.

    Needs ``python -m pip install lm-eval``. ``tasks`` is a list of task names.
    """

    required = ("tasks",)
    defaults = {"num_fewshot": None, "batch_size": 1, "limit": None, "label": None}

    def run(self, bundle, context):
        try:
            from lm_eval import simple_evaluate
            from lm_eval.models.huggingface import HFLM
        except ImportError:
            raise ImportError("lm_eval evaluation needs: python -m pip install lm-eval") from None
        random.seed(context.seed)
        wrapped = HFLM(
            pretrained=bundle.model, tokenizer=bundle.tokenizer, batch_size=self["batch_size"]
        )
        output = simple_evaluate(
            model=wrapped,
            tasks=list(self["tasks"]),
            num_fewshot=self["num_fewshot"],
            limit=self["limit"],
            random_seed=context.seed,
        )
        return {
            task: {key: value for key, value in values.items() if isinstance(value, (int, float))}
            for task, values in output["results"].items()
        }
