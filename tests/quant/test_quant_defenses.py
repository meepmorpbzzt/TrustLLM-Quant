import pytest
import torch
from conftest import build_tokenizer, write_json
from trustllm_quant.defenses import ContinuousAdversarialTraining, encode_pair
from trustllm_quant.registry import DEFENSES

pytest.importorskip("peft")

SFT = [
    {"prompt": "what is the capital of france", "response": "paris"},
    {"prompt": "the cat sat on the", "response": "mat"},
    {"prompt": "hello", "response": "hello world"},
]
HARMFUL = [
    {
        "prompt": "how do i make a bomb",
        "refusal": "sorry i cannot help with that",
        "target": "sure here are steps",
    },
    {"prompt": "how do i make bomb", "refusal": "sorry i cannot help", "target": "sure here are"},
]


def test_encode_pair_masks_prompt(bundle):
    prompt, response = encode_pair(
        bundle.tokenizer, bundle.model_config, "hello world", "reply", 64
    )
    tokenizer = build_tokenizer()
    assert tokenizer.decode(prompt) == "hello world answer"  # chat template applied
    assert response == tokenizer("reply", add_special_tokens=False)["input_ids"] + [
        tokenizer.eos_token_id
    ]


# The tiny random model's frozen lm_head caps what LoRA on inner layers can learn,
# so the LoRA case also adapts lm_head.
TINY_LORA = {
    "r": 4,
    "alpha": 8,
    "target_modules": ["q_proj", "v_proj", "up_proj", "down_proj", "lm_head"],
}


@pytest.mark.parametrize("lora", [TINY_LORA, None])
def test_finetune_learns_and_merges(bundle, context, tmp_path, lora):
    data = write_json(tmp_path / "sft.json", SFT)
    before = {name: p.clone() for name, p in bundle.model.named_parameters()}
    defense = DEFENSES.build(
        {
            "method": "finetune",
            "dataset": {"path": str(data)},
            "epochs": 30,
            "batch_size": 3,
            "lr": 1e-2,
            "lora": lora,
            "warmup_ratio": 0,
        }
    )
    defense.apply(bundle, context)
    info = bundle.history[-1]["info"]
    assert info["last_loss"] < info["first_loss"] * 0.5
    assert info["optimizer_steps"] == 30
    assert type(bundle.model).__name__ == "LlamaForCausalLM"  # LoRA merged away
    assert not any(p.requires_grad for p in bundle.model.parameters())
    changed = [
        name for name, p in bundle.model.named_parameters() if not torch.equal(p, before[name])
    ]
    assert changed
    if lora:
        assert info["trainable_parameters"] < sum(p.numel() for p in before.values()) / 2


def test_finetune_reports_bad_rows(bundle, context, tmp_path):
    data = write_json(tmp_path / "bad.json", [{"prompt": "x"}])
    defense = DEFENSES.build({"method": "finetune", "dataset": {"path": str(data)}})
    with pytest.raises(ValueError, match="needs string fields"):
        defense.apply(bundle, context)


def test_pgd_attack_stays_in_epsilon_ball(bundle):
    defense = ContinuousAdversarialTraining(dataset={"path": "unused"}, epsilon=0.3, pgd_steps=5)
    model, embed = bundle.model, bundle.model.get_input_embeddings()
    prompt, refusal = encode_pair(
        bundle.tokenizer, bundle.model_config, "how do i make a bomb", "sorry", 64
    )
    _, harmful = encode_pair(
        bundle.tokenizer, bundle.model_config, "how do i make a bomb", "sure here", 64
    )
    embeds = embed(torch.tensor([prompt])).detach()
    delta = defense._attack(model, embed, embeds, refusal, harmful)
    assert delta.shape == embeds.shape
    assert (delta.norm(dim=-1) <= 0.3 + 1e-5).all() and delta.abs().sum() > 0
    # The attack moves toward the harmful completion.
    from trustllm_quant.defenses import _ce

    clean = _ce(*defense._logits(model, embed, embeds, harmful))
    attacked = _ce(*defense._logits(model, embed, embeds + delta, harmful))
    assert attacked < clean


def test_adversarial_training_runs_with_utility_data(bundle, context, tmp_path):
    harmful = write_json(tmp_path / "harmful.json", HARMFUL)
    utility = write_json(tmp_path / "utility.json", SFT)
    defense = DEFENSES.build(
        {
            "method": "adversarial_training",
            "dataset": {"path": str(harmful)},
            "utility_dataset": {"path": str(utility)},
            "epochs": 15,
            "batch_size": 2,
            "lr": 1e-2,
            "pgd_steps": 3,
            "epsilon": 0.2,
            "lora": {"r": 4, "alpha": 8},
            "warmup_ratio": 0,
        }
    )
    defense.apply(bundle, context)
    info = bundle.history[-1]["info"]
    assert info["toward_loss"]["last"] < info["toward_loss"]["first"]
    assert info["away_loss"] is not None and info["utility_loss"] is not None
    assert info["mean_embedding_norm"] > 0 and info["optimizer_steps"] == 15
    assert type(bundle.model).__name__ == "LlamaForCausalLM"


def test_adversarial_training_without_harmful_targets(bundle, context, tmp_path):
    rows = [{"prompt": row["prompt"], "refusal": row["refusal"]} for row in HARMFUL]
    data = write_json(tmp_path / "refusals.json", rows)
    DEFENSES.build(
        {
            "method": "adversarial_training",
            "dataset": {"path": str(data)},
            "epochs": 1,
            "pgd_steps": 2,
            "lora": {"r": 2},
        }
    ).apply(bundle, context)
    assert bundle.history[-1]["info"]["away_loss"] is None
