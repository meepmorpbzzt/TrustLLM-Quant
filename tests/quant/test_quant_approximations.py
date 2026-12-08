import numpy as np
import pytest
import torch
from conftest import logits
from trustllm_quant.approximations import PolynomialActivation, fit_chebyshev
from trustllm_quant.architectures import (
    ARCHITECTURES,
    ArchitectureSpec,
    get_architecture,
    register_architecture,
    select_layers,
)
from trustllm_quant.quantization.primitives import iter_linears
from trustllm_quant.registry import APPROXIMATIONS


def test_chebyshev_fit_accuracy_improves_with_degree():
    silu = torch.nn.SiLU()
    errors = [fit_chebyshev(silu, degree, -6, 6)[1]["max_abs_error"] for degree in (2, 4, 8, 16)]
    assert errors == sorted(errors, reverse=True)
    assert errors[-1] < 1e-3


def test_polynomial_module_matches_numpy_and_monomial_form():
    coefficients, report = fit_chebyshev(torch.nn.GELU(), 6, -4, 4)
    module = PolynomialActivation(coefficients, -4, 4, outside="poly")
    x = torch.linspace(-4, 4, 101)
    expected = np.polynomial.chebyshev.chebval(x.numpy() / 4, coefficients)
    np.testing.assert_allclose(module(x).numpy(), expected, atol=1e-5)
    monomial = np.polynomial.polynomial.polyval(x.numpy(), report["monomial_coefficients"])
    np.testing.assert_allclose(monomial, expected, atol=1e-4)


def test_outside_range_modes():
    silu = torch.nn.SiLU()
    coefficients, _ = fit_chebyshev(silu, 4, -2, 2)
    x = torch.tensor([-10.0, 0.5, 10.0])
    clamp = PolynomialActivation(coefficients, -2, 2, "clamp")(x)
    edge = PolynomialActivation(coefficients, -2, 2, "poly")(torch.tensor([-2.0, 0.5, 2.0]))
    torch.testing.assert_close(clamp, edge)
    exact = PolynomialActivation(coefficients, -2, 2, "exact", original=silu)(x)
    torch.testing.assert_close(exact[[0, 2]], silu(x)[[0, 2]])
    assert PolynomialActivation(coefficients, -2, 2, "poly")(x)[2] != exact[2]


def test_poly_activation_replaces_selected_layers(bundle, context):
    reference = logits(bundle.model)
    method = APPROXIMATIONS.build(
        {"method": "poly_activation", "degree": 12, "range": [-6, 6], "layers": [-1]}
    )
    method.apply(bundle, context)
    layers = bundle.model.model.layers
    assert not isinstance(layers[0].mlp.act_fn, PolynomialActivation)
    assert isinstance(layers[1].mlp.act_fn, PolynomialActivation)
    info = bundle.history[-1]["info"]
    assert info["layers"] == [1]
    (fit,) = info["fits"].values()
    assert fit["max_abs_error"] < 1e-2
    torch.testing.assert_close(logits(bundle.model), reference, atol=1e-2, rtol=1e-2)


def test_low_degree_polynomial_changes_outputs(bundle, context):
    reference = logits(bundle.model)
    APPROXIMATIONS.build({"method": "poly_activation", "degree": 2}).apply(bundle, context)
    assert all(
        isinstance(layer.mlp.act_fn, PolynomialActivation) for layer in bundle.model.model.layers
    )
    assert not torch.allclose(logits(bundle.model), reference, atol=1e-3)


def test_unstructured_weight_sparsity(bundle, context):
    APPROXIMATIONS.build({"method": "weight_sparsity", "sparsity": 0.5}).apply(bundle, context)
    assert abs(bundle.history[-1]["info"]["achieved_sparsity"] - 0.5) < 0.01
    assert (bundle.model.lm_head.weight == 0).float().mean() < 0.01


def test_n_m_weight_sparsity(bundle, context):
    APPROXIMATIONS.build({"method": "weight_sparsity", "pattern": "2:4"}).apply(bundle, context)
    for _, module in iter_linears(bundle.model):
        zeros = (module.weight.reshape(-1, 4) == 0).sum(dim=1)
        assert (zeros >= 2).all()


def test_activation_sparsity_zeroes_inputs(bundle, context):
    APPROXIMATIONS.build({"method": "activation_sparsity", "sparsity": 0.75}).apply(bundle, context)
    seen = []
    # Registered after the sparsity hook, so it sees the sparsified input.
    bundle.model.model.layers[0].mlp.down_proj.register_forward_pre_hook(
        lambda _, args: seen.append(args[0].clone())
    )
    logits(bundle.model)
    zero_fraction = (seen[0] == 0).float().mean().item()
    assert 0.74 <= zero_fraction <= 0.8
    # Attention projections are not matched by the default include pattern.
    assert not hasattr(bundle.model.model.layers[0].self_attn.q_proj, "_trustllm_act_sparsity")


def test_unknown_architecture_message_and_registration(bundle, context):
    bundle.model.config.model_type = "brand_new_arch"
    try:
        with pytest.raises(NotImplementedError, match="register_architecture"):
            get_architecture(bundle.model)
        register_architecture(
            "brand_new_arch", ArchitectureSpec(layers="model.layers", mlp_activation="mlp.act_fn")
        )
        APPROXIMATIONS.build({"method": "poly_activation"}).apply(bundle, context)
        assert isinstance(bundle.model.model.layers[0].mlp.act_fn, PolynomialActivation)
    finally:
        ARCHITECTURES.pop("brand_new_arch", None)


def test_select_layers():
    assert select_layers(4, "all") == [0, 1, 2, 3]
    assert select_layers(4, [0, -1, 0]) == [0, 3]
    assert select_layers(6, {"start": 1, "step": 2}) == [1, 3, 5]
    with pytest.raises(ValueError, match="out of range"):
        select_layers(4, [4])
