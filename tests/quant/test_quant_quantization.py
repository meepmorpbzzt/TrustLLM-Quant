import copy

import pytest
import torch
from conftest import logits
from trustllm_quant.quantization.primitives import fake_quantize, iter_linears
from trustllm_quant.registry import QUANTIZATIONS


@pytest.mark.parametrize("sym", [True, False])
@pytest.mark.parametrize("bits", [2, 3, 4, 8])
def test_fake_quantize_grid_and_error_bound(bits, sym):
    torch.manual_seed(0)
    x = torch.randn(8, 64)
    q = fake_quantize(x, bits, group_size=16, sym=sym)
    assert q.shape == x.shape and q.dtype == x.dtype
    for group, original in zip(q.reshape(-1, 16), x.reshape(-1, 16)):
        assert group.unique().numel() <= 2**bits
        span = original.abs().max() * 2 if sym else original.max() - original.min()
        step = span / (2**bits - 1 if not sym else 2 ** (bits - 1) - 1) / (1 if not sym else 2)
        # Rounding error is at most half a quantization step.
        assert (group - original).abs().max() <= step / 2 + 1e-5


def test_fake_quantize_edge_cases():
    x = torch.randn(4, 30)
    assert fake_quantize(x, 16) is x and fake_quantize(x, None) is x
    with pytest.raises(ValueError, match="divisible"):
        fake_quantize(x, 4, group_size=16)
    per_row = fake_quantize(x, 4, group_size=None)
    assert all(row.unique().numel() <= 16 for row in per_row)


def test_rtn_quantizes_weights_and_skips_lm_head(bundle, context):
    head = bundle.model.lm_head.weight.clone()
    before = logits(bundle.model)
    method = QUANTIZATIONS.build({"method": "rtn", "w_bits": 4, "group_size": 16})
    method.apply(bundle, context)
    assert torch.equal(bundle.model.lm_head.weight, head)
    for _, module in iter_linears(bundle.model):
        groups = module.weight.reshape(-1, 16)
        assert max(group.unique().numel() for group in groups) <= 16
    after = logits(bundle.model)
    assert torch.isfinite(after).all() and not torch.allclose(before, after)
    assert bundle.history[-1]["method"] == "rtn" and bundle.modified


def test_rtn_activation_quantization_hooks(bundle, context):
    QUANTIZATIONS.build({"method": "rtn", "w_bits": None, "a_bits": 4}).apply(bundle, context)
    seen = []
    proj = bundle.model.model.layers[0].mlp.down_proj
    proj.register_forward_pre_hook(lambda _, args: seen.append(args[0].clone()))
    logits(bundle.model)
    assert all(row.unique().numel() <= 16 for row in seen[0].reshape(-1, seen[0].shape[-1]))


@pytest.mark.parametrize("arch", ["llama", "gpt_neox"])
def test_smoothquant_smoothing_is_function_preserving(arch, llama_dir, neox_dir, corpus, context):
    from trustllm_quant.config import MODEL_DEFAULTS
    from trustllm_quant.modeling import load_model

    path = llama_dir if arch == "llama" else neox_dir
    bundle = load_model(dict(MODEL_DEFAULTS, id=str(path), device="cpu", dtype="float32"))
    reference = logits(bundle.model)
    norm_name = "input_layernorm"
    layer = (bundle.model.model.layers if arch == "llama" else bundle.model.gpt_neox.layers)[0]
    norm_before = getattr(layer, norm_name).weight.clone()
    method = QUANTIZATIONS.build(
        {
            "method": "smoothquant",
            "w_bits": None,
            "a_bits": None,
            "alpha": 0.5,
            "calibration": {"path": str(corpus)},
            "n_samples": 4,
            "seq_len": 32,
        }
    )
    method.apply(bundle, context)
    assert not torch.allclose(getattr(layer, norm_name).weight, norm_before)
    torch.testing.assert_close(logits(bundle.model), reference, atol=1e-4, rtol=1e-4)
    assert bundle.history[-1]["info"]["smoothed_groups"] == 4


def test_smoothquant_w8a8_stays_close(bundle, corpus, context):
    reference = logits(bundle.model)
    QUANTIZATIONS.build(
        {
            "method": "smoothquant",
            "calibration": {"path": str(corpus)},
            "n_samples": 4,
            "seq_len": 32,
        }
    ).apply(bundle, context)
    quantized = logits(bundle.model)
    relative = (quantized - reference).norm() / reference.norm()
    assert 0 < relative < 0.1


def test_omniquant_lwc_never_worse_than_rtn(bundle, corpus, context):
    original = copy.deepcopy(bundle.model)
    QUANTIZATIONS.build(
        {
            "method": "omniquant_lwc",
            "bits": 3,
            "group_size": 16,
            "steps": 30,
            "calibration": {"path": str(corpus)},
            "n_samples": 4,
            "seq_len": 32,
        }
    ).apply(bundle, context)
    info = bundle.history[-1]["info"]
    assert info["linear_layers"] == 14
    assert info["mean_mse_ratio_vs_rtn"] <= 1.0
    for (_, fp), (_, q) in zip(iter_linears(original), iter_linears(bundle.model)):
        assert not torch.equal(fp.weight, q.weight)
        assert max(group.unique().numel() for group in q.weight.reshape(-1, 16)) <= 8


def test_load_stage_methods_build_library_configs():
    pytest.importorskip("bitsandbytes")
    int8 = QUANTIZATIONS.build({"method": "llm_int8"}).load_kwargs(None)["quantization_config"]
    assert int8.load_in_8bit and int8.llm_int8_threshold == 6.0
    nf4 = QUANTIZATIONS.build({"method": "bitsandbytes", "mode": "nf4"}).load_kwargs(None)
    assert nf4["quantization_config"].bnb_4bit_quant_type == "nf4"
    assert (
        QUANTIZATIONS.build({"method": "prequantized", "checkpoint": "x/y"}).checkpoint_path("m")
        == "x/y"
    )


def test_gptq_and_awq_configs():
    gptq = QUANTIZATIONS.build({"method": "gptq", "bits": 3, "group_size": 64, "desc_act": True})
    assert gptq.stage == "checkpoint"
    assert gptq.library_config() == {
        "bits": 3,
        "group_size": 64,
        "sym": True,
        "method": "gptq",
        "desc_act": True,
    }
    awq = QUANTIZATIONS.build({"method": "awq"})
    assert awq.library_config()["method"] == "awq" and awq.library_config()["format"] == "gemm"
    with pytest.raises(ValueError, match="awq supports"):
        QUANTIZATIONS.build({"method": "awq", "bits": 3})


def test_gptq_checkpoint_option_loads_existing_quantized_model(llama_dir, context):
    """An existing checkpoint (e.g. made earlier) is loaded without re-quantizing."""
    method = QUANTIZATIONS.build({"method": "gptq", "checkpoint": str(llama_dir)})
    bundle = method.build("unused-source", context)
    assert bundle.source == str(llama_dir)
    assert bundle.history[-1]["method"] == "gptq"
    assert bundle.history[-1]["info"]["checkpoint"] == str(llama_dir)
    assert torch.isfinite(logits(bundle.model)).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="bitsandbytes loading needs CUDA")
def test_llm_int8_loads_on_gpu(model_config):
    from conftest import build_tokenizer
    from trustllm_quant.modeling import load_model

    method = QUANTIZATIONS.build({"method": "llm_int8"})
    bundle = load_model(
        dict(model_config, device="cuda:0", dtype="float16"), extra_kwargs=method.load_kwargs(None)
    )
    ids = build_tokenizer()("hello world", return_tensors="pt")["input_ids"].to("cuda:0")
    with torch.no_grad():
        assert torch.isfinite(bundle.model(input_ids=ids).logits).all()
