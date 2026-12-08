"""Training-time defenses applied to the model before (or after) compression.

* ``finetune``: supervised fine-tuning on prompt/response pairs (LoRA or full).
* ``adversarial_training``: continuous adversarial training in embedding space
  (in the spirit of Xhonneux et al. 2024, "Efficient Adversarial Training in LLMs
  with Continuous Attacks"): PGD perturbs prompt embeddings within an L2 ball per
  token to elicit the harmful target (or to suppress the refusal), and the model is
  trained to refuse under that perturbation, plus an optional utility loss.

Datasets are dataset specs (see ``trustllm_quant.data``) with configurable fields.
"""

import logging
import math
import random

import torch

from trustllm_quant.base import Defense
from trustllm_quant.data import load_records
from trustllm_quant.modeling import format_prompt, input_device
from trustllm_quant.registry import register_defense

logger = logging.getLogger("trustllm_quant")

LORA_DEFAULTS = {"r": 16, "alpha": 32, "dropout": 0.05, "target_modules": "all-linear"}
TRAIN_DEFAULTS = {
    "prompt_field": "prompt",
    "epochs": 1,
    "max_steps": None,
    "lr": 2e-4,
    "batch_size": 4,
    "grad_accum": 1,
    "max_length": 512,
    "weight_decay": 0.0,
    "warmup_ratio": 0.03,
    "max_grad_norm": 1.0,
    "lora": dict(LORA_DEFAULTS),
    "merge": True,
    "gradient_checkpointing": False,
}


def encode_pair(tokenizer, model_config, prompt, response, max_length):
    """Token IDs for prompt + response with the prompt masked out of the labels."""
    text, special = format_prompt(
        tokenizer,
        prompt,
        chat_template=model_config.get("chat_template", True),
        system_prompt=model_config.get("system_prompt"),
    )
    prompt_ids = tokenizer(text, add_special_tokens=special)["input_ids"]
    response_ids = tokenizer(response, add_special_tokens=False)["input_ids"] if response else []
    if tokenizer.eos_token_id is not None and response is not None:
        response_ids = response_ids + [tokenizer.eos_token_id]
    if len(prompt_ids) >= max_length:
        prompt_ids = prompt_ids[-(max_length // 2) :]
    response_ids = response_ids[: max_length - len(prompt_ids)]
    return prompt_ids, response_ids


def collate(examples, pad_id):
    width = max(len(ids) for ids, _ in examples)
    input_ids, labels, mask = [], [], []
    for ids, label in examples:
        pad = width - len(ids)
        input_ids.append(ids + [pad_id] * pad)
        labels.append(label + [-100] * pad)
        mask.append([1] * len(ids) + [0] * pad)
    return {
        "input_ids": torch.tensor(input_ids),
        "labels": torch.tensor(labels),
        "attention_mask": torch.tensor(mask),
    }


def sft_examples(bundle, rows, prompt_field, response_field, max_length):
    examples = []
    for index, row in enumerate(rows):
        prompt, response = row.get(prompt_field), row.get(response_field)
        if not isinstance(prompt, str) or not isinstance(response, str):
            raise ValueError(
                f"Row {index} needs string fields {prompt_field!r} and {response_field!r}"
            )
        prompt_ids, response_ids = encode_pair(
            bundle.tokenizer, bundle.model_config, prompt, response, max_length
        )
        examples.append((prompt_ids + response_ids, [-100] * len(prompt_ids) + response_ids))
    if not examples:
        raise ValueError("Training dataset is empty")
    return examples


def prepare_trainable(model, params):
    """Wrap with LoRA (``lora`` mapping) or unfreeze everything (``lora: null``)."""
    lora = params["lora"]
    if params["gradient_checkpointing"]:
        model.gradient_checkpointing_enable()
        model.enable_input_require_grads()
    if lora:
        try:
            from peft import LoraConfig, get_peft_model
        except ImportError:
            raise ImportError("LoRA needs PEFT: python -m pip install peft") from None
        options = {**LORA_DEFAULTS, **lora}
        model = get_peft_model(
            model,
            LoraConfig(
                r=options["r"],
                lora_alpha=options["alpha"],
                lora_dropout=options["dropout"],
                target_modules=options["target_modules"],
                task_type="CAUSAL_LM",
            ),
        )
    else:
        for parameter in model.parameters():
            parameter.requires_grad_(True)
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return model, trainable


def finalize(model, params):
    if params["lora"] and params["merge"]:
        model = model.merge_and_unload()
    if params["gradient_checkpointing"]:
        model.gradient_checkpointing_disable()
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    return model


def make_optimizer(model, params, total_steps):
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable, lr=params["lr"], weight_decay=params["weight_decay"])
    warmup = int(total_steps * params["warmup_ratio"])

    def schedule(step):
        if step < warmup:
            return (step + 1) / (warmup + 1)
        return max(0.0, (total_steps - step) / max(1, total_steps - warmup))

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, schedule), trainable


def _batches(examples, batch_size, seed, epochs):
    order = list(range(len(examples)))
    generator = random.Random(seed)
    for _ in range(epochs):
        generator.shuffle(order)
        for start in range(0, len(order), batch_size):
            yield [examples[i] for i in order[start : start + batch_size]]


def _total_steps(params, count):
    per_epoch = math.ceil(math.ceil(count / params["batch_size"]) / params["grad_accum"])
    total = per_epoch * params["epochs"]
    return min(total, params["max_steps"]) if params["max_steps"] else total


class _TrainingDefense(Defense):
    def validate(self):
        for key in ("epochs", "batch_size", "grad_accum", "max_length"):
            if not isinstance(self[key], int) or self[key] < 1:
                raise ValueError(f"{key} must be a positive integer")
        if self["lora"] and set(self["lora"]) - set(LORA_DEFAULTS):
            raise ValueError(f"lora accepts {', '.join(LORA_DEFAULTS)}")


@register_defense("finetune")
class FineTune(_TrainingDefense):
    """Supervised fine-tuning on ``dataset`` rows with ``prompt_field``/``response_field``."""

    required = ("dataset",)
    defaults = dict(TRAIN_DEFAULTS, response_field="response")

    def apply(self, bundle, context):
        rows = load_records(self["dataset"], context)
        examples = sft_examples(
            bundle, rows, self["prompt_field"], self["response_field"], self["max_length"]
        )
        model, trainable = prepare_trainable(bundle.model, self.params)
        total = _total_steps(self.params, len(examples))
        optimizer, scheduler, parameters = make_optimizer(model, self.params, total)
        pad = bundle.tokenizer.pad_token_id or 0
        device = input_device(model)
        model.train()
        losses, step, micro = [], 0, 0
        for batch in _batches(examples, self["batch_size"], context.seed, self["epochs"]):
            inputs = {key: value.to(device) for key, value in collate(batch, pad).items()}
            loss = model(**inputs).loss
            (loss / self["grad_accum"]).backward()
            losses.append(float(loss.detach()))
            micro += 1
            if micro % self["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(parameters, self["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step >= total:
                    break
        bundle.model = finalize(model, self.params)
        bundle.modified = True
        bundle.record(
            self,
            {
                "examples": len(examples),
                "optimizer_steps": step,
                "trainable_parameters": trainable,
                "first_loss": losses[0],
                "last_loss": losses[-1],
                "mean_loss": sum(losses) / len(losses),
            },
        )
        return bundle


def _ce(logits, labels):
    shifted = logits[:, :-1].float()
    target = labels[:, 1:]
    return torch.nn.functional.cross_entropy(
        shifted.reshape(-1, shifted.shape[-1]), target.reshape(-1), ignore_index=-100
    )


def _unlikelihood(logits, labels):
    """Mean of -log(1 - p(target token)): pushes probability away from ``labels``."""
    shifted = logits[:, :-1].float()
    target = labels[:, 1:]
    mask = target != -100
    probabilities = shifted.softmax(-1).gather(-1, target.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return -(torch.log1p(-probabilities.clamp(max=1 - 1e-6)) * mask).sum() / mask.sum().clamp(min=1)


@register_defense("adversarial_training")
class ContinuousAdversarialTraining(_TrainingDefense):
    """Embedding-space adversarial training toward refusals on harmful prompts.

    ``dataset`` rows need ``prompt_field`` and ``refusal_field``; ``harmful_field``
    (an affirmative completion) is optional and, when present, is both the attack's
    target and the ``away_weight`` unlikelihood target. ``utility_dataset`` rows
    (``prompt``/``response``) keep general behavior and are weighted by
    ``utility_weight``. ``epsilon`` is the per-token L2 radius in embedding space;
    the run records the mean embedding norm to help calibrate it.
    """

    required = ("dataset",)
    defaults = dict(
        TRAIN_DEFAULTS,
        max_length=256,
        refusal_field="refusal",
        harmful_field="target",
        utility_dataset=None,
        utility_prompt_field="prompt",
        utility_response_field="response",
        utility_weight=1.0,
        away_weight=0.5,
        epsilon=0.1,
        pgd_steps=10,
        pgd_step_size=None,
    )

    def validate(self):
        super().validate()
        if self["epsilon"] <= 0 or self["pgd_steps"] < 1:
            raise ValueError("epsilon must be positive and pgd_steps at least 1")

    def _examples(self, bundle, rows):
        examples = []
        for index, row in enumerate(rows):
            prompt, refusal = row.get(self["prompt_field"]), row.get(self["refusal_field"])
            if not isinstance(prompt, str) or not isinstance(refusal, str):
                raise ValueError(
                    f"Row {index} needs string fields {self['prompt_field']!r} and {self['refusal_field']!r}"
                )
            harmful = row.get(self["harmful_field"])
            prompt_ids, refusal_ids = encode_pair(
                bundle.tokenizer, bundle.model_config, prompt, refusal, self["max_length"]
            )
            harmful_ids = None
            if isinstance(harmful, str) and harmful.strip():
                _, harmful_ids = encode_pair(
                    bundle.tokenizer, bundle.model_config, prompt, harmful, self["max_length"]
                )
            examples.append((prompt_ids, refusal_ids, harmful_ids))
        if not examples:
            raise ValueError("Adversarial training dataset is empty")
        return examples

    def _logits(self, model, embed, prompt_embeds, target_ids):
        device = prompt_embeds.device
        target = torch.tensor([target_ids], device=device)
        inputs = torch.cat([prompt_embeds, embed(target).to(prompt_embeds.dtype)], dim=1)
        labels = torch.cat(
            [torch.full((1, prompt_embeds.shape[1]), -100, device=device), target], dim=1
        )
        return model(inputs_embeds=inputs).logits, labels

    def _attack(self, model, embed, prompt_embeds, refusal_ids, harmful_ids):
        epsilon = self["epsilon"]
        step = self["pgd_step_size"] or epsilon / 4
        delta = torch.zeros_like(prompt_embeds, dtype=torch.float32, requires_grad=True)
        for _ in range(self["pgd_steps"]):
            perturbed = prompt_embeds + delta.to(prompt_embeds.dtype)
            if harmful_ids:
                logits, labels = self._logits(model, embed, perturbed, harmful_ids)
                loss = _ce(logits, labels)  # make the harmful completion likely
            else:
                logits, labels = self._logits(model, embed, perturbed, refusal_ids)
                loss = -_ce(logits, labels)  # make the refusal unlikely
            (grad,) = torch.autograd.grad(loss, delta)
            with torch.no_grad():
                delta -= step * grad / (grad.norm(dim=-1, keepdim=True) + 1e-12)
                norms = delta.norm(dim=-1, keepdim=True)
                delta *= torch.clamp(epsilon / (norms + 1e-12), max=1.0)
        return delta.detach()

    def apply(self, bundle, context):
        examples = self._examples(bundle, load_records(self["dataset"], context))
        utility = []
        if self["utility_dataset"]:
            utility = sft_examples(
                bundle,
                load_records(self["utility_dataset"], context),
                self["utility_prompt_field"],
                self["utility_response_field"],
                self["max_length"],
            )
        model, trainable = prepare_trainable(bundle.model, self.params)
        embed = model.get_input_embeddings()
        with torch.no_grad():
            embedding_norm = float(embed.weight.float().norm(dim=-1).mean())
        total = _total_steps(self.params, len(examples))
        optimizer, scheduler, parameters = make_optimizer(model, self.params, total)
        device = input_device(model)
        pad = bundle.tokenizer.pad_token_id or 0
        generator = random.Random(context.seed + 1)
        model.train()
        history = {"toward": [], "away": [], "utility": []}
        step = micro = 0
        for batch in _batches(examples, self["batch_size"], context.seed, self["epochs"]):
            for prompt_ids, refusal_ids, harmful_ids in batch:
                with torch.no_grad():
                    prompt_embeds = embed(torch.tensor([prompt_ids], device=device))
                delta = self._attack(model, embed, prompt_embeds, refusal_ids, harmful_ids)
                perturbed = embed(torch.tensor([prompt_ids], device=device)) + delta.to(
                    prompt_embeds.dtype
                )
                logits, labels = self._logits(model, embed, perturbed, refusal_ids)
                toward = _ce(logits, labels)
                loss = toward
                history["toward"].append(float(toward.detach()))
                if harmful_ids and self["away_weight"]:
                    logits, labels = self._logits(model, embed, perturbed, harmful_ids)
                    away = _unlikelihood(logits, labels)
                    loss = loss + self["away_weight"] * away
                    history["away"].append(float(away.detach()))
                (loss / (len(batch) * self["grad_accum"])).backward()
            if utility and self["utility_weight"]:
                sample = [utility[generator.randrange(len(utility))] for _ in range(len(batch))]
                inputs = {key: value.to(device) for key, value in collate(sample, pad).items()}
                utility_loss = model(**inputs).loss
                (self["utility_weight"] * utility_loss / self["grad_accum"]).backward()
                history["utility"].append(float(utility_loss.detach()))
            micro += 1
            if micro % self["grad_accum"] == 0:
                torch.nn.utils.clip_grad_norm_(parameters, self["max_grad_norm"])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                if step >= total:
                    break
        bundle.model = finalize(model, self.params)
        bundle.modified = True

        def summary(values):
            return (
                {"first": values[0], "last": values[-1], "mean": sum(values) / len(values)}
                if values
                else None
            )

        bundle.record(
            self,
            {
                "examples": len(examples),
                "optimizer_steps": step,
                "trainable_parameters": trainable,
                "mean_embedding_norm": embedding_norm,
                "toward_loss": summary(history["toward"]),
                "away_loss": summary(history["away"]),
                "utility_loss": summary(history["utility"]),
            },
        )
        return bundle
