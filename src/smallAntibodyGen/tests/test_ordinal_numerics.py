"""Independent cumulative-probability oracles for ordinal tails and gradients."""
from decimal import Decimal, localcontext
import os

import pytest
import torch

from smallAntibodyGen.models.her2_routes_heads import ObservationHeads


def _decimal_nll(latent, base, deltas, label):
    # Deliberately use the defining CDF differences, not the implementation's
    # log factorisation. 180 digits resolve even the -100 tail with a -200 gap.
    with localcontext() as context:
        context.prec = 180
        latent, base = Decimal(str(latent)), Decimal(str(base))
        thresholds = [base]
        for delta in deltas:
            thresholds.append(thresholds[-1] + (1 + Decimal(str(delta)).exp()).ln())
        cumulative = [Decimal(0)] + [
            1 / (1 + (latent - threshold).exp()) for threshold in thresholds
        ] + [Decimal(1)]
        return -(cumulative[label + 1] - cumulative[label]).ln()


def _reference_gradient(latent, base, deltas, label, parameter):
    with localcontext() as context:
        context.prec = 180
        values = [Decimal(str(latent)), Decimal(str(base)), *map(lambda d: Decimal(str(d)), deltas)]
        step = Decimal("1e-18")
        left, right = values.copy(), values.copy()
        left[parameter] -= step
        right[parameter] += step
        return float((_decimal_nll(right[0], right[1], right[2:], label)
                      - _decimal_nll(left[0], left[1], left[2:], label)) / (2 * step))


@pytest.mark.parametrize("classes", [2, 3, 5])
@pytest.mark.parametrize("latent", [-100.0, -20.0, 0.4, 20.0, 100.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_all_bins_match_high_precision_cdf_and_gradients(classes, latent, dtype):
    head = ObservationHeads(4, assays=("test",), ordinal_classes=classes, width=4).to(dtype)
    base = 0.3
    deltas = [-0.8 + index * 0.4 for index in range(classes - 2)]
    with torch.no_grad():
        head.threshold_base.fill_(base)
        head.threshold_deltas.copy_(torch.tensor(deltas, dtype=dtype))
    # Reference the actually represented parameter values, not decimal inputs
    # which float32 necessarily rounded on assignment.
    base = head.threshold_base.item()
    deltas = head.threshold_deltas.tolist()
    tolerance = 3e-6 if dtype == torch.float32 else 2e-11
    for label in range(classes):
        x = torch.tensor([latent], dtype=dtype, requires_grad=True)
        log_probabilities = head.ordinal_log_probabilities(x)
        loss = -log_probabilities[0, label]
        gradients = torch.autograd.grad(loss, (x, head.threshold_base, head.threshold_deltas))
        assert loss.item() == pytest.approx(float(_decimal_nll(latent, base, deltas, label)),
                                          rel=tolerance, abs=tolerance)
        observed = [gradients[0].item(), gradients[1].item(), *gradients[2].tolist()]
        expected = [_reference_gradient(latent, base, deltas, label, index)
                    for index in range(len(observed))]
        assert observed == pytest.approx(expected, rel=tolerance, abs=tolerance)
        assert log_probabilities.exp().sum().item() == pytest.approx(1.0, abs=tolerance)
        # The wrong extreme bin/interior must retain a corrective gradient.
        if latent <= -20 and label > 0:
            assert gradients[0].item() < -0.99
        if latent >= 20 and label < classes - 1:
            assert gradients[0].item() > 0.99


@pytest.mark.parametrize("delta", [-20.0, -80.0, -200.0])
def test_collapsed_representable_thresholds_keep_small_gap_likelihood(delta):
    head = ObservationHeads(4, assays=("test",), width=4)
    with torch.no_grad():
        head.threshold_base.fill_(8)
        head.threshold_deltas.fill_(delta)
    assert head.thresholds()[0] == head.thresholds()[1]
    latent = torch.tensor([8.0], requires_grad=True)
    loss = -head.ordinal_log_probabilities(latent)[0, 1]
    derivative, = torch.autograd.grad(loss, head.threshold_deltas)
    assert loss.item() == pytest.approx(float(_decimal_nll(8, 8, [delta], 1)), rel=2e-7)
    assert derivative.item() == pytest.approx(_reference_gradient(8, 8, [delta], 1, 2), abs=1e-6)
    assert derivative.item() < -0.99


def test_common_offset_does_not_erase_an_ordinary_gap_or_invent_probability_mass():
    head = ObservationHeads(4, assays=("test",), width=4)
    reference = head.ordinal_log_probabilities(torch.tensor([0.0]))
    with torch.no_grad():
        head.threshold_base.fill_(2 ** 24)
    shifted = head.ordinal_log_probabilities(torch.tensor([float(2 ** 24)]))
    torch.testing.assert_close(shifted, reference, rtol=0, atol=0)
    assert shifted.exp().sum().item() == pytest.approx(1.0, abs=1e-7)
    for label in range(3):
        expected = float(_decimal_nll(2 ** 24, 2 ** 24, [0], label))
        assert -shifted[0, label].item() == pytest.approx(expected, rel=2e-7)


def test_state_dict_keys_and_strict_load_compatibility():
    head = ObservationHeads(4, assays=("test",), width=4)
    expected_keys = {"threshold_base", "threshold_deltas", "log_scale",
                     "trunk.0.weight", "trunk.0.bias", "trunk.2.weight", "trunk.2.bias",
                     "score.weight", "score.bias"}
    state = head.state_dict()
    assert set(state) == expected_keys
    restored = ObservationHeads(4, assays=("test",), width=4)
    restored.load_state_dict(state, strict=True)


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16, torch.float32, torch.float64])
def test_compute_dtype_loss_and_gradient_for_each_input_dtype(dtype):
    head = ObservationHeads(4, assays=("test",), width=4).to(dtype)
    x = torch.tensor([-20.0], dtype=dtype, requires_grad=True)
    logp = head.ordinal_log_probabilities(x)
    assert logp.dtype == (torch.float64 if dtype == torch.float64 else torch.float32)
    loss = -logp[0, 1]
    loss.backward()
    assert loss.item() == pytest.approx(float(_decimal_nll(-20, 0, [0], 1)), abs=2e-6)
    assert x.grad.item() == pytest.approx(-1.0, abs=2e-6)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_autocast_loss_and_gradient_match_full_precision(device):
    if device == "cuda" and (os.environ.get("SAG_RUN_CUDA_TESTS") != "1"
                              or not torch.cuda.is_available()):
        pytest.skip("explicit SAG_RUN_CUDA_TESTS=1 and CUDA required")
    head = ObservationHeads(4, assays=("test",), width=4).to(device)
    with torch.no_grad():
        head.score.weight.zero_()
        head.score.bias.fill_(-20)
    with torch.autocast(device, dtype=torch.bfloat16 if device == "cpu" else torch.float16):
        loss, rows = head.ordinal_loss(torch.zeros(1, 4, device=device),
                                      torch.tensor([2], device=device), torch.ones(1, device=device))
    loss.backward()
    assert rows == 1 and loss.dtype == torch.float32
    assert loss.item() == pytest.approx(float(_decimal_nll(-20, 0, [0], 2)), abs=2e-6)
    assert head.score.bias.grad.item() == pytest.approx(-1.0, abs=2e-6)


def test_masked_empty_ordinal_head_retains_a_zero_gradient_path():
    head = ObservationHeads(4, assays=("test",), width=4)
    representation = torch.ones(3, 4, requires_grad=True)
    loss, rows = head.ordinal_loss(representation, torch.zeros(3, dtype=torch.long), torch.zeros(3))
    assert loss.item() == 0 and rows == 0
    loss.backward()
    # A bare torch.zeros would detach the loss and the head would silently stop
    # training: every gradient must exist, and be exactly zero.
    for gradient in (representation.grad, head.score.weight.grad, head.score.bias.grad):
        assert gradient is not None and not gradient.any()
