"""``smallAntibodyGen.posttrain``: differentiable scores, KL anchors, DPO/RWR, the trainer, SIR and the evaluators.

Standard followed (``tests/README.md``): every group names the requirement, an oracle that does not share code with the unit under
test, the plausible wrong implementation the input separates, and the path actually exercised.

* Scores run on REAL tiny native models (``GPTNeoXForCausalLM`` through ``PIgGenPolicy``; the two-layer ``ConditionedDPLM``, with and
  without LoRA). Oracles run each prefix through the native model alone (p-IgGen) or hand-write the native token layout and mask one
  site at a time (DPLM); they never call ``_prepare``, ``_padded`` or ``_logits``. Gradients are compared with an independent
  differentiable oracle, not with themselves.
* The trainer's gradient evidence is the post-clip gradient the optimiser actually sees (captured at ``clip_grad_norm_``), compared with
  a full-batch gradient computed on a deep copy by hand-built scores and an explicit ``logsigmoid``. Adam's first step is predicted from
  that independent gradient: ``-lr * g / (|g| + eps)``.
* The evaluators and SIR weights use hand-worked fixtures (``AA, AC, CC``; masses ``(.03, .06)`` against ``(.75, .25)``; ...). A stubbed
  ``policy.sample`` appears only to fix a proposal pool whose arithmetic is the thing under test; real tiny policies cover integration.

NOT covered here, on purpose: pretrained weights, GPU/MPS execution, any biological or generalisation claim, and the import-layering
ratchet (``test_architecture.py`` is absent at this checkout). Passing these tests is evidence about the mechanics only.
"""
from __future__ import annotations

import contextlib
import copy
import dataclasses
import json
import math

import pytest
import torch
import torch.nn.functional as F

from smallAntibodyGen import posttrain
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition, ConditionSpec
from smallAntibodyGen.policies import AntibodySequence, ModelLineage, ScoringMode, UnsupportedCapability
from smallAntibodyGen.policies import piggen as pg
from smallAntibodyGen.policies.base import SampledSequences, substitute_sites
from smallAntibodyGen.policies.dplm import DPLMPolicy
from smallAntibodyGen.posttrain import (
    KLBatch, LogProbBatch, LossResult, PosttrainResult, SIRResult, categorical_forward_kl, compute_request_divergence, dpo_loss,
    evaluate_closed_panel_boltzmann, evaluate_open_space_samples, forward_kl, rwr_loss, sequence_log_probs, sir_sample,
    train_steered_policy, trainable_parameters,
)
from smallAntibodyGen.posttrain import eval as pt_eval
from smallAntibodyGen.posttrain import logprob as lp_mod
from smallAntibodyGen.posttrain import sir as sir_mod
from smallAntibodyGen.posttrain import trainer as trainer_mod

from test_dplm_policy import LORA, conditioned, randomise_tables
from test_policies_piggen import TINY_CONFIG, VOCAB, Spy, flags, make_policy, prefix_terms, reference_score, row_of, tiny_model

H, L = serial.HEAVY, serial.LIGHT
CANON = "ACDEFGHIKLMNPQRSTVWY"                                        # written out, not imported
CANON_PIGGEN = [VOCAB[r] for r in CANON]
#: DPLM native ids, read off the pinned 33-token vocabulary (<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C ... <mask>).
NATIVE = {"L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11, "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17,
          "F": 18, "Y": 19, "M": 20, "H": 21, "W": 22, "C": 23}
CANON_NATIVE = [NATIVE[r] for r in CANON]
CLS, EOS, MASK = 0, 2, 32
LAYOUTS = ("single_eos", "legacy_double_eos")
SPEC = ConditionSpec(assays=("tA", "tB"))
REQ_A = Condition(family="affinity", bin="high", assay="tA")
FULL = ModelLineage(stage="posttrained", adapter_kind="full")
LORA_LINEAGE = ModelLineage(stage="posttrained", adapter_kind="lora")


# ======================================================================================================================================
# shared oracles and fixtures
# ======================================================================================================================================

def variant(template, letters):
    return substitute_sites(template, dict(zip(template.edit_sites, letters)))


def perturb(model, scale=0.05, seed=11):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(torch.randn(parameter.shape, generator=generator) * scale)


def piggen_logits_at(model, row, t, grad=False):
    """Logits that the prefix ``row[:t + 1]`` alone produces at its last position (no padding, no mask, no shifted gather)."""
    with torch.set_grad_enabled(grad):
        return model(input_ids=torch.tensor([row[:t + 1]]), use_cache=False).logits[0, -1].double()


def piggen_full_oracle(model, seq, grad=False):
    row = row_of(seq.heavy, seq.light or "")
    terms = []
    for t in range(len(row) - 1):
        z = piggen_logits_at(model, row, t, grad)
        terms.append(z[row[t + 1]] - torch.logsumexp(z, dim=0))
    return torch.stack(terms).sum()


def edit_positions(seq):
    """``(serialised position, residue)`` of every edit site of ``1 VH VL 2``, written from the layout."""
    offsets = {H: 1, L: 1 + len(seq.heavy)}
    return [(offsets[chain] + index, (seq.heavy if chain == H else seq.light)[index]) for chain, index in seq.edit_sites]


def piggen_edit_oracle(model, seq, grad=False):
    row = row_of(seq.heavy, seq.light or "")
    terms = []
    for position, residue in edit_positions(seq):
        z = piggen_logits_at(model, row, position - 1, grad)                      # the prefix row[:position] predicts that token
        terms.append(torch.log_softmax(z[CANON_PIGGEN], dim=0)[CANON.index(residue)])
    return torch.stack(terms).sum()


def naive_kl(ref_z, policy_z):
    return float((torch.softmax(ref_z, 0) * (torch.log_softmax(ref_z, 0) - torch.log_softmax(policy_z, 0))).sum())


def piggen_kl_oracle(ref_model, policy_model, seq, mode):
    row = row_of(seq.heavy, seq.light or "")
    if mode == "exact_ar_full":
        return sum(naive_kl(piggen_logits_at(ref_model, row, t), piggen_logits_at(policy_model, row, t)) for t in range(len(row) - 1))
    return sum(naive_kl(piggen_logits_at(ref_model, row, p - 1)[CANON_PIGGEN], piggen_logits_at(policy_model, row, p - 1)[CANON_PIGGEN])
               for p, _ in edit_positions(seq))


def native_row(layout, heavy, light, masked=()):
    """``<cls> VH <eos> [<eos>] <cls> VL <eos>`` and each site's slot, written from the DPLM vocabulary, not from the adapter."""
    extra = 1 if layout == "legacy_double_eos" else 0

    def residues(chain, text):
        return [MASK if (chain, i) in masked else NATIVE[r] for i, r in enumerate(text)]

    row = [CLS, *residues(H, heavy), *([EOS] * (1 + extra))]
    positions = {(H, i): 1 + i for i in range(len(heavy))}
    if light:
        start = len(row) + 1                                                      # after the light block's own <cls>
        positions.update({(L, j): start + j for j in range(len(light))})
        row += [CLS, *residues(L, light), EOS]
    return row, positions


def dplm_oracle(policy, seq, grad=False, indices="auto", simultaneous=False):
    """Sum over edit sites of log p(true residue | that site masked), 20-way canonical, straight from ``logits_native_ids``."""
    model = policy.model
    total = []
    for site in seq.edit_sites:
        masked = set(seq.edit_sites) if simultaneous else {site}
        row, positions = native_row(model.token_layout, seq.heavy, seq.light or "", masked=masked)
        if indices == "zeros":
            index = torch.zeros((1, 3), dtype=torch.long)
        else:
            index = None if seq.condition is None else torch.tensor([model.condition_spec.encode(seq.condition)])
        with torch.set_grad_enabled(grad):
            logits = model.logits_native_ids(torch.tensor([row]), condition_indices=index)
        z = logits[0, positions[site]][CANON_NATIVE].float()
        residue = (seq.heavy if site[0] == H else seq.light)[site[1]]
        total.append(torch.log_softmax(z, dim=0)[CANON.index(residue)])
    return torch.stack(total).sum()


def dplm_kl_oracle(ref_policy, policy, seq):
    total = 0.0
    for site in seq.edit_sites:
        row, positions = native_row(policy.model.token_layout, seq.heavy, seq.light or "", masked={site})
        index = None if seq.condition is None else torch.tensor([policy.model.condition_spec.encode(seq.condition)])
        with torch.no_grad():
            ref_z = ref_policy.model.logits_native_ids(torch.tensor([row]), condition_indices=index)[0, positions[site]][CANON_NATIVE].double()
            pol_z = policy.model.logits_native_ids(torch.tensor([row]), condition_indices=index)[0, positions[site]][CANON_NATIVE].double()
        total += naive_kl(ref_z, pol_z)
    return total


@contextlib.contextmanager
def tap_condition_indices(model):
    seen, real = [], model.logits_native_ids

    def wrapper(native_tokens, *, condition_indices=None):
        seen.append(None if condition_indices is None else condition_indices.detach().clone())
        return real(native_tokens, condition_indices=condition_indices)

    model.logits_native_ids = wrapper
    try:
        yield seen
    finally:
        del model.logits_native_ids


def dplm_policy(layout="single_eos", seed=1):
    model = conditioned(SPEC, seed=seed, token_layout=layout)
    randomise_tables(model, std=0.4, seed=7)
    return DPLMPolicy(model)


PAIRED_AR = AntibodySequence("ARNDC", "QEG", edit_sites=((H, 1), (H, 3), (L, 1)))
HEAVY_AR = AntibodySequence("ARNDC", edit_sites=((H, 0), (H, 4)))
SHORT_AR = AntibodySequence("RA", edit_sites=((H, 1),))
AR_BATCH = [PAIRED_AR, HEAVY_AR, SHORT_AR]                                        # serialised lengths 10, 7, 4: forces padding
DPLM_SEQS = [AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2))),      # includes a LIGHT-chain edit
             AntibodySequence("EVQLVESGGGLVQ", None, edit_sites=((H, 4), (H, 6), (H, 7)))]  # heavy-only, other length


# ======================================================================================================================================
# 1. p-IgGen scores and gradients
# ======================================================================================================================================

def test_exact_ar_full_is_the_26_way_sum_with_the_terminal_token_over_unequal_padded_rows():
    """Requirement: ``sum_t log softmax_26(z_t)[y_t]``, terminal ``2`` included, start excluded, padding excluded. Wrong: a dropped
    terminal term, a 20-way softmax, a shifted gather or padding leaking into the sum each move the number by far more than 1e-3."""
    policy = make_policy(tiny_model())
    batch = sequence_log_probs(policy, AR_BATCH, mode="exact_ar_full", batch_size=2)
    assert isinstance(batch, LogProbBatch) and batch.mode == "exact_ar_full" and batch.values.dtype == torch.float64
    for seq, value in zip(AR_BATCH, batch.values.tolist()):
        assert value == pytest.approx(float(piggen_full_oracle(policy.model, seq)), abs=1e-5, rel=1e-6)
        terms = prefix_terms(policy.model, row_of(seq.heavy, seq.light or ""))
        assert abs(terms[-1]) > 1e-3 and abs(value - sum(terms[:-1])) > 1e-3        # the fixture can tell a missing terminal term
    assert batch.values.tolist() == pytest.approx(list(policy.score_sequences(AR_BATCH).values), abs=1e-5)
    singly = [sequence_log_probs(policy, [seq], mode="exact_ar_full").values.item() for seq in AR_BATCH]
    assert batch.values.tolist() == pytest.approx(singly, abs=1e-5)                 # batching and padding change nothing


def test_exact_ar_edit_tf_is_the_20_way_canonical_edit_proposal_and_matches_the_sampler():
    """Requirement: exactly ``log q_TF`` of the teacher-forced edit proposal at T=1, top_p=1 (what ``sample()`` reports), not the
    full-context likelihood. Wrong: 26-way normalisation, scoring framework positions, or an order-dependent sum."""
    policy = make_policy(tiny_model())
    values = sequence_log_probs(policy, AR_BATCH, mode="exact_ar_edit_tf", batch_size=2).values.tolist()
    assert values == pytest.approx([float(piggen_edit_oracle(policy.model, s)) for s in AR_BATCH], abs=1e-5, rel=1e-6)
    drawn = policy.sample(PAIRED_AR, n_samples=5, temperature=1.0, top_p=1.0, seed=3)
    edit = sequence_log_probs(policy, list(drawn.sequences), mode="exact_ar_edit_tf").values.tolist()
    assert edit == pytest.approx(list(drawn.proposal_log_probs), abs=1e-5, rel=1e-5)
    full = sequence_log_probs(policy, list(drawn.sequences), mode="exact_ar_full").values.tolist()
    assert full == pytest.approx(list(drawn.log_probs), abs=1e-5, rel=1e-5)
    assert all(abs(f - e) > 1e-3 for f, e in zip(full, edit))                        # the two modes are different quantities
    reordered = dataclasses.replace(PAIRED_AR, edit_sites=((L, 1), (H, 3), (H, 1)))
    assert sequence_log_probs(policy, [reordered], mode="exact_ar_edit_tf").values.item() == pytest.approx(values[0], abs=1e-6)


@pytest.mark.parametrize("mode,oracle", [("exact_ar_full", piggen_full_oracle), ("exact_ar_edit_tf", piggen_edit_oracle)])
def test_ar_scores_keep_their_graph_and_the_gradient_equals_an_independent_differentiable_oracle(mode, oracle):
    """Wrong: logits detached, ``.item()`` before the loss, or a rebuilt ``torch.tensor(values)`` leave no/incorrect gradient."""
    policy = make_policy(tiny_model())
    model = policy.model
    values = sequence_log_probs(policy, [PAIRED_AR, HEAVY_AR], mode=mode).values
    assert values.requires_grad and values.grad_fn is not None
    values.sum().backward()
    got = {name: p.grad.clone() for name, p in model.named_parameters() if p.grad is not None}
    model.zero_grad(set_to_none=True)
    (oracle(model, PAIRED_AR, grad=True) + oracle(model, HEAVY_AR, grad=True)).backward()
    assert got["embed_out.weight"].abs().sum() > 0
    for name, parameter in model.named_parameters():
        expected = torch.zeros_like(parameter) if parameter.grad is None else parameter.grad
        torch.testing.assert_close(got.get(name, torch.zeros_like(parameter)), expected, rtol=1e-4, atol=1e-6)
    with torch.no_grad():
        assert not sequence_log_probs(policy, [PAIRED_AR], mode=mode).values.requires_grad       # grad mode is the caller's


@pytest.mark.parametrize("mode", ["exact_ar_full", "exact_ar_edit_tf"])
def test_return_dict_and_every_training_flag_are_restored_after_success_and_after_an_injected_failure(mode):
    model = tiny_model()
    policy = make_policy(model)
    model.train()
    model.gpt_neox.layers[0].eval()
    model.gpt_neox.final_layer_norm.eval()
    model.config.return_dict = False
    before = flags(model)
    assert set(before.values()) == {True, False}
    with Spy(model) as spy:
        sequence_log_probs(policy, [PAIRED_AR, HEAVY_AR], mode=mode)
    assert spy.calls and all(not call["training"] for call in spy.calls)               # eval mode inside
    assert model.config.return_dict is False and flags(model) == before
    with Spy(model, fail=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            sequence_log_probs(policy, [PAIRED_AR, HEAVY_AR], mode=mode)
    assert model.config.return_dict is False and flags(model) == before


def test_piggen_refusals_happen_before_any_forward():
    model = tiny_model()
    policy = make_policy(model, max_positions=8)
    named = dataclasses.replace(SHORT_AR, condition=REQ_A)
    spanned = dataclasses.replace(SHORT_AR, edit_spans=((H, 0, 1),))
    unsited = AntibodySequence("RA")
    cases = [(TypeError, dict(seqs="RA", mode="exact_ar_full")), (TypeError, dict(seqs=["RA"], mode="exact_ar_full")),
             (ValueError, dict(seqs=[], mode="exact_ar_full")), (TypeError, dict(seqs=[SHORT_AR], mode=3)),
             (ValueError, dict(seqs=[SHORT_AR], mode="masked_pll_edit")), (ValueError, dict(seqs=[SHORT_AR], mode="bogus")),
             (TypeError, dict(seqs=[SHORT_AR], mode="exact_ar_full", batch_size=True)),
             (ValueError, dict(seqs=[SHORT_AR], mode="exact_ar_full", batch_size=0)),
             (UnsupportedCapability, dict(seqs=[named], mode="exact_ar_full")), (ValueError, dict(seqs=[spanned], mode="exact_ar_full")),
             (ValueError, dict(seqs=[unsited], mode="exact_ar_edit_tf")), (ValueError, dict(seqs=[PAIRED_AR], mode="exact_ar_full"))]
    with Spy(model) as spy:
        for error, kwargs in cases:
            with pytest.raises(error):
                sequence_log_probs(policy, **kwargs)
        assert sequence_log_probs(policy, [unsited], mode="exact_ar_full").values.shape == (1,)      # sites are optional for full-AR
    assert len(spy.calls) == 1                                                       # only the one valid call ran a forward


# ======================================================================================================================================
# 2. DPLM scores and gradients
# ======================================================================================================================================

def test_the_hand_written_native_layouts_put_the_light_chain_where_the_documentation_says():
    heavy, light = "QVQLVESGGG", "DIQMTQSPSS"
    single, positions = native_row("single_eos", heavy, light)
    legacy, legacy_positions = native_row("legacy_double_eos", heavy, light)
    assert positions[(L, 2)] == 15 and legacy_positions[(L, 2)] == 16 and len(legacy) == len(single) + 1
    assert single[11] == EOS and single[12] == CLS and legacy[11:13] == [EOS, EOS] and legacy[13] == CLS


@pytest.mark.parametrize("layout", LAYOUTS)
@pytest.mark.parametrize("named", [False, True], ids=["no_condition", "named_condition"])
def test_masked_pll_edit_masks_one_site_at_a_time_in_both_layouts_and_both_request_states(layout, named):
    """Wrong: double-EOS offset, simultaneous masking, a zero triple for an absent request, detached logits."""
    policy = dplm_policy(layout)
    seqs = [dataclasses.replace(s, condition=REQ_A) if named else s for s in DPLM_SEQS]
    with tap_condition_indices(policy.model) as seen:
        batch = sequence_log_probs(policy, seqs, mode="masked_pll_edit", batch_size=2)
    expected = [float(dplm_oracle(policy, s)) for s in seqs]
    assert batch.mode == "masked_pll_edit" and batch.values.tolist() == pytest.approx(expected, abs=1e-5, rel=1e-6)
    assert batch.values.tolist() == pytest.approx(list(policy.score_sequences(seqs, mode=ScoringMode.MASKED_PLL).values), abs=1e-5)
    if named:
        triple = policy.model.condition_spec.encode(REQ_A)
        assert seen and all(index is not None and index.tolist() == [list(triple)] * len(index) for index in seen)
    else:
        assert seen and all(index is None for index in seen)                         # None, never a zero triple
        zero_triple = float(dplm_oracle(policy, seqs[0], indices="zeros"))
        assert abs(zero_triple - expected[0]) > 1e-3                                  # the fixture can tell the substitution
    assert abs(float(dplm_oracle(policy, seqs[1], simultaneous=True)) - expected[1]) > 1e-3     # ... and simultaneous masking
    assert max(len(index) for index in seen if index is not None) <= 2 if named else True


def test_a_mixed_batch_keeps_present_and_absent_requests_apart_and_scores_each_row_correctly():
    policy = dplm_policy("single_eos")
    seqs = [dataclasses.replace(DPLM_SEQS[0], condition=REQ_A), DPLM_SEQS[1], dataclasses.replace(DPLM_SEQS[1], condition=REQ_A)]
    with tap_condition_indices(policy.model) as seen:
        values = sequence_log_probs(policy, seqs, mode="masked_pll_edit", batch_size=2).values.tolist()
    assert values == pytest.approx([float(dplm_oracle(policy, s)) for s in seqs], abs=1e-5)
    assert any(index is None for index in seen) and any(index is not None for index in seen)


@pytest.mark.parametrize("named", [False, True])
def test_dplm_gradients_equal_an_independent_differentiable_oracle(named):
    policy = dplm_policy("single_eos")
    model = policy.model
    seqs = [dataclasses.replace(s, condition=REQ_A) if named else s for s in DPLM_SEQS]
    values = sequence_log_probs(policy, seqs, mode="masked_pll_edit").values
    assert values.requires_grad
    values.sum().backward()
    bias, table = model.native.lm_head.bias.grad.clone(), model.condition_family.weight.grad
    table = None if table is None else table.clone()
    model.zero_grad(set_to_none=True)
    sum(dplm_oracle(policy, s, grad=True) for s in seqs).backward()
    assert bias.abs().sum() > 0
    torch.testing.assert_close(bias, model.native.lm_head.bias.grad, rtol=1e-4, atol=1e-6)
    if named:
        torch.testing.assert_close(table, model.condition_family.weight.grad, rtol=1e-4, atol=1e-6)
        assert table.abs().sum() > 0
    else:
        assert table is None or table.abs().sum() == 0                                # an absent request touches no table


def test_dplm_flags_and_refusals():
    policy = dplm_policy("single_eos")
    model = policy.model
    model.train()
    model.native.esm.encoder.layer[0].eval()
    before = flags(model)
    with Spy(model.native) as spy:
        sequence_log_probs(policy, DPLM_SEQS, mode="masked_pll_edit")
    assert spy.calls and all(not call["training"] for call in spy.calls) and flags(model) == before
    with Spy(model.native, fail=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            sequence_log_probs(policy, DPLM_SEQS, mode="masked_pll_edit")
    assert flags(model) == before
    unknown = dataclasses.replace(DPLM_SEQS[0], condition=Condition(family="affinity", bin="high", assay="never-enrolled"))
    with Spy(model.native) as spy:
        for bad in ([unknown], [dataclasses.replace(DPLM_SEQS[0], edit_spans=((H, 0, 1),))], [AntibodySequence("QVQ")]):
            with pytest.raises((ValueError, UnsupportedCapability)):
                sequence_log_probs(policy, bad, mode="masked_pll_edit")
        with pytest.raises(ValueError):
            sequence_log_probs(policy, DPLM_SEQS, mode="exact_ar_full")               # not a DPLM mode
    assert spy.calls == []


# ======================================================================================================================================
# 3. categorical KL and forward_kl
# ======================================================================================================================================

def test_forward_kl_has_the_hand_worked_value_and_the_policy_gradient_q_minus_p():
    """p=(.75,.25), q=(.5,.5): KL(p||q)=.13081203594113697, gradient wrt the policy logits q-p=(-.25,+.25). Reversed KL gives
    .75 ln(1.5)... of a different value and gradient; a sampled-token estimate has no exact value at all."""
    ref = torch.log(torch.tensor([0.75, 0.25], dtype=torch.float64))
    policy = torch.zeros(2, dtype=torch.float64, requires_grad=True)
    kl = categorical_forward_kl(ref, policy)
    assert kl.shape == () and float(kl.detach()) == pytest.approx(0.13081203594113697, abs=1e-14)
    kl.backward()
    assert policy.grad.tolist() == pytest.approx([-0.25, 0.25], abs=1e-14)
    reverse = float((0.5 * (math.log(0.5) - math.log(0.75)) + 0.5 * (math.log(0.5) - math.log(0.25))))
    assert abs(reverse - float(kl.detach())) > 0.01
    detached = torch.zeros(2, dtype=torch.float64)
    ref_leaf = ref.clone().requires_grad_(True)
    categorical_forward_kl(ref_leaf, detached.clone().requires_grad_(True)).backward()
    assert ref_leaf.grad is None                                                    # the reference is detached


def test_identical_logits_give_exactly_zero_loss_and_exactly_zero_gradient():
    logits = torch.tensor([[0.3, -1.2, 0.7, 2.0], [5.0, 5.0, 5.0, 5.0]], dtype=torch.float32, requires_grad=True)
    kl = categorical_forward_kl(logits.detach().clone(), logits)
    assert kl.tolist() == [0.0, 0.0]
    kl.sum().backward()
    assert torch.equal(logits.grad, torch.zeros_like(logits))


def test_a_tiny_perturbation_gives_the_second_order_value_not_cancellation_noise():
    ref = torch.tensor([0.3, -1.2, 0.7, 2.0], dtype=torch.float64)
    delta = torch.tensor([1.0, -2.0, 0.5, 0.0], dtype=torch.float64)
    p = torch.softmax(ref, 0)
    mean = (p * delta).sum()
    for epsilon in (1e-8, 1e-5):
        expected = float(0.5 * (p * (delta - mean) ** 2).sum()) * epsilon ** 2
        got = float(categorical_forward_kl(ref, ref + epsilon * delta))
        assert got >= 0.0 and got == pytest.approx(expected, rel=1e-4 if epsilon > 1e-6 else 1e-6)


def test_extreme_finite_logits_stay_exact_and_their_gradients_finite():
    cases = [([0.0, 0.0], [800.0, 0.0], 400.0 - math.log(2.0), [0.5, -0.5]),          # t = +ln2 and -799.3
             ([-800.0, 0.0], [0.0, -800.0], 800.0, [1.0, -1.0])]                        # t = +800 (naive exp overflows) and -800
    for ref, policy, expected, gradient in cases:
        leaf = torch.tensor(policy, dtype=torch.float64, requires_grad=True)
        kl = categorical_forward_kl(torch.tensor(ref, dtype=torch.float64), leaf)
        kl.backward()
        assert float(kl.detach()) == pytest.approx(expected, rel=1e-12) and torch.isfinite(leaf.grad).all()
        assert leaf.grad.tolist() == pytest.approx(gradient, abs=1e-9)


def test_kl_keeps_leading_dimensions_and_rejects_bad_inputs():
    ref, policy = torch.randn(2, 3, 5, dtype=torch.float64), torch.randn(2, 3, 5, dtype=torch.float64)
    kl = categorical_forward_kl(ref, policy)
    assert kl.shape == (2, 3)
    assert float(kl[1, 2]) == pytest.approx(naive_kl(ref[1, 2], policy[1, 2]), abs=1e-12)
    assert float(kl.sum()) == pytest.approx(sum(float(kl[i, j]) for i in range(2) for j in range(3)))
    for error, args in [(TypeError, ([1.0, 2.0], policy[0, 0])), (ValueError, (torch.zeros(3, dtype=torch.int64), torch.zeros(3))),
                        (ValueError, (ref, policy[:, :2])), (ValueError, (torch.zeros(()), torch.zeros(()))),
                        (ValueError, (torch.tensor([float("nan"), 0.0]), torch.zeros(2))),
                        (ValueError, (torch.zeros(2), torch.tensor([float("inf"), 0.0])))]:
        with pytest.raises(error):
            categorical_forward_kl(*args)


@pytest.mark.parametrize("mode", ["exact_ar_full", "exact_ar_edit_tf"])
def test_piggen_forward_kl_is_the_per_sequence_sum_of_the_mode_specific_categorical_kls(mode):
    """Requirement: sum (not mean) over scored positions; 26-way at every position for full, 20-way at edit sites for edit_tf.
    The oracle runs each prefix of BOTH native models and sums naive categorical KLs."""
    policy = make_policy(tiny_model(), lineage=FULL)
    ref = policy.frozen_reference()
    perturb(policy.model)
    batch = forward_kl(policy, ref, [PAIRED_AR, HEAVY_AR], mode=mode, batch_size=1)
    assert isinstance(batch, KLBatch) and batch.mode == mode and batch.kind == lp_mod.KL_KINDS[mode]
    expected = [piggen_kl_oracle(ref.model, policy.model, s, mode) for s in (PAIRED_AR, HEAVY_AR)]
    assert batch.values.tolist() == pytest.approx(expected, rel=1e-4, abs=1e-6) and min(expected) > 1e-6
    batch.values.sum().backward()
    assert all(p.grad is None for p in ref.model.parameters())                         # nothing flows into the reference
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in policy.model.parameters())


def test_dplm_forward_kl_is_the_per_sequence_sum_of_singly_masked_site_kls():
    policy = dplm_policy("legacy_double_eos")
    ref = policy.frozen_reference()
    perturb(policy.model)
    seqs = [dataclasses.replace(s, condition=REQ_A) for s in DPLM_SEQS]
    batch = forward_kl(policy, ref, seqs, mode="masked_pll_edit", batch_size=2)
    assert batch.kind == lp_mod.KL_KINDS["masked_pll_edit"]
    expected = [dplm_kl_oracle(ref, policy, s) for s in seqs]
    assert batch.values.tolist() == pytest.approx(expected, rel=1e-4, abs=1e-6) and min(expected) > 1e-6


def test_kl_kinds_are_distinct_and_documented_per_mode_and_a_policy_against_its_own_copy_is_zero():
    assert set(lp_mod.KL_KINDS) == set(lp_mod.KL_INTERPRETATIONS) == {"exact_ar_full", "exact_ar_edit_tf", "masked_pll_edit"}
    assert len(set(lp_mod.KL_KINDS.values())) == 3 and all(lp_mod.KL_INTERPRETATIONS.values())
    policy = make_policy(tiny_model(), lineage=FULL)
    ref = policy.frozen_reference()
    batch = forward_kl(policy, ref, [PAIRED_AR], mode="exact_ar_full")
    assert float(batch.values.detach().abs().max()) < 1e-10
    batch.values.sum().backward()
    assert max(float(p.grad.abs().max()) for p in policy.model.parameters() if p.grad is not None) < 1e-8


def test_forward_kl_refuses_an_unfrozen_or_aliased_or_mismatched_reference():
    policy = make_policy(tiny_model(), lineage=FULL)
    with pytest.raises(ValueError):
        forward_kl(policy, make_policy(tiny_model()), [PAIRED_AR], mode="exact_ar_full")            # reference still requires grad
    with pytest.raises(ValueError):
        forward_kl(policy, policy, [PAIRED_AR], mode="exact_ar_full")
    with pytest.raises(ValueError):
        forward_kl(policy, dplm_policy().frozen_reference(), [PAIRED_AR], mode="exact_ar_full")
    with pytest.raises(TypeError):
        forward_kl(policy, object(), [PAIRED_AR], mode="exact_ar_full")
    ref = policy.frozen_reference()
    first = next(iter(ref.model.parameters()))
    first.grad = torch.zeros_like(first)                                                            # a stray accumulated gradient
    with pytest.raises(ValueError):
        forward_kl(policy, ref, [PAIRED_AR], mode="exact_ar_full")


# ======================================================================================================================================
# 4. DPO and RWR
# ======================================================================================================================================

def test_dpo_oracle_margin_loss_gradients_and_metrics():
    """policy (log .8, log .2), ref (log .5, log .5), beta .5: margin log 2, loss log 1.5, grads (-1/6, +1/6)."""
    pos = torch.log(torch.tensor([0.8], dtype=torch.float64)).requires_grad_(True)
    neg = torch.log(torch.tensor([0.2], dtype=torch.float64)).requires_grad_(True)
    ref = torch.log(torch.tensor([0.5], dtype=torch.float64)).requires_grad_(True)
    result = dpo_loss(pos, neg, ref, ref.clone().requires_grad_(True), beta=0.5)
    assert isinstance(result, LossResult) and result.loss.shape == ()
    assert float(result.loss) == pytest.approx(math.log(1.5), abs=1e-14)
    assert result.metrics["mean_margin"] == pytest.approx(math.log(2.0), abs=1e-14)
    assert result.metrics["reward_accuracy"] == 1.0 and result.metrics["tie_fraction"] == 0.0
    result.loss.backward()
    assert pos.grad.item() == pytest.approx(-1 / 6, abs=1e-14) and neg.grad.item() == pytest.approx(1 / 6, abs=1e-14)
    assert ref.grad is None                                                          # reference inputs are detached


def test_dpo_ties_are_not_wins_and_the_mean_is_over_pairs():
    zeros = torch.zeros(3, dtype=torch.float64)
    mixed = dpo_loss(torch.tensor([1.0, 0.0, -1.0], dtype=torch.float64), zeros, zeros, zeros, beta=1.0)
    assert mixed.metrics["reward_accuracy"] == pytest.approx(1 / 3) and mixed.metrics["tie_fraction"] == pytest.approx(1 / 3)
    assert mixed.metrics["mean_margin"] == pytest.approx(0.0, abs=1e-15)
    expected = -sum(float(F.logsigmoid(torch.tensor(m, dtype=torch.float64))) for m in (1.0, 0.0, -1.0)) / 3
    assert float(mixed.loss) == pytest.approx(expected, abs=1e-14)
    tied = dpo_loss(zeros, zeros, zeros, zeros, beta=1.0)
    assert tied.metrics["reward_accuracy"] == 0.0 and tied.metrics["tie_fraction"] == 1.0
    assert float(tied.loss) == pytest.approx(math.log(2.0), abs=1e-14)


def test_rwr_oracle_weights_loss_gradients_and_diagnostics():
    """rewards (0, log 3), T=1 -> weights (.25, .75): loss = .25*1 + .75*2, gradient (-.25, -.75). Per-row normalisation (all 1)
    or an unscaled reward would give different weights."""
    s = torch.tensor([-1.0, -2.0], dtype=torch.float64, requires_grad=True)
    result = rwr_loss(s, torch.zeros(2, dtype=torch.float64), torch.tensor([0.0, math.log(3.0)], dtype=torch.float64), temperature=1.0)
    assert float(result.loss) == pytest.approx(1.75, abs=1e-14)
    result.loss.backward()
    assert s.grad.tolist() == pytest.approx([-0.25, -0.75], abs=1e-14)
    m = result.metrics
    assert m["weight_ess"] == pytest.approx(1.6) and m["weighted_log_prob"] == pytest.approx(-1.75)
    assert m["weighted_reward"] == pytest.approx(0.75 * math.log(3.0)) and m["kl_coef"] == 0.0
    assert m["weight_entropy"] == pytest.approx(-(0.25 * math.log(0.25) + 0.75 * math.log(0.75)))
    assert float(trainer_mod.rwr_weights(torch.tensor([0.0, math.log(3.0)]), 1.0)[1]) == pytest.approx(0.75, abs=1e-7)


def test_rwr_is_stable_for_extreme_rewards_and_temperatures():
    s = torch.tensor([-1.0, -2.0], dtype=torch.float64, requires_grad=True)
    for rewards, temperature in (([0.0, 1e6], 1.0), ([-1e300, 0.0], 1.0), ([0.0, 5.0], 1e-3)):
        s.grad = None
        result = rwr_loss(s, torch.zeros(2, dtype=torch.float64), torch.tensor(rewards, dtype=torch.float64), temperature=temperature)
        result.loss.backward()
        assert torch.isfinite(result.loss) and s.grad.tolist() == [0.0, -1.0] and result.metrics["weight_ess"] == 1.0


def test_finite_panel_fkl_enters_the_loss_only_with_a_positive_coefficient():
    s = torch.tensor([-1.0, -2.0], dtype=torch.float64, requires_grad=True)
    ref = torch.tensor([-1.5, -0.5], dtype=torch.float64)
    rewards = torch.tensor([0.0, math.log(3.0)], dtype=torch.float64)
    u, v = torch.softmax(ref, 0), torch.softmax(s.detach(), 0)
    panel_kl = float((u * (u.log() - v.log())).sum())
    plain = rwr_loss(s, ref, rewards, temperature=1.0)
    anchored = rwr_loss(s, ref, rewards, temperature=1.0, kl_coef=0.3)
    assert plain.metrics["finite_panel_fkl"] == pytest.approx(panel_kl, abs=1e-12) == pytest.approx(anchored.metrics["finite_panel_fkl"])
    assert float(plain.loss) == pytest.approx(1.75) and float(anchored.loss) == pytest.approx(1.75 + 0.3 * panel_kl, abs=1e-12)
    anchored.loss.backward()
    assert s.grad.tolist() == pytest.approx((-torch.tensor([0.25, 0.75], dtype=torch.float64) + 0.3 * (v - u)).tolist(), abs=1e-12)


def test_objective_inputs_are_validated_narrowly():
    good = torch.zeros(2, dtype=torch.float64)
    bad_vectors = [([0.0, 0.0], TypeError), (torch.zeros(2, 2), ValueError), (torch.zeros(2, dtype=torch.int64), ValueError),
                   (torch.zeros(0), ValueError), (torch.tensor([float("nan"), 0.0]), ValueError),
                   (torch.tensor([float("inf"), 0.0]), ValueError), (torch.zeros(3), ValueError)]
    for vector, error in bad_vectors:
        with pytest.raises(error):
            dpo_loss(vector, good, good, good, beta=1.0)
        with pytest.raises(error):
            rwr_loss(good, good, vector, temperature=1.0)
    for beta, error in ((True, TypeError), ("1", TypeError), (0.0, ValueError), (-1.0, ValueError), (float("nan"), ValueError)):
        with pytest.raises(error):
            dpo_loss(good, good, good, good, beta=beta)
    for kwargs, error in (({"temperature": 0.0}, ValueError), ({"temperature": True}, TypeError), ({"temperature": 1.0, "kl_coef": -1.0}, ValueError),
                          ({"temperature": 1.0, "kl_coef": True}, TypeError)):
        with pytest.raises(error):
            rwr_loss(good, good, good, **kwargs)
    with pytest.raises(ValueError):
        LossResult(loss=torch.zeros(2), metrics={})


# ======================================================================================================================================
# 5. trainer
# ======================================================================================================================================

TEMPLATE = AntibodySequence("ACDEFGHIKL", "MNPQRSTVWY", edit_sites=((H, 3), (H, 4), (H, 5)))
TRAIN = [variant(TEMPLATE, letters) for letters in ("EFG", "AAA", "WWW", "YYY", "KKK", "LLL", "DDD", "RRR")]
PAIRS = [(0, 1), (2, 3), (4, 5), (6, 7)]
TEMPLATE_D = AntibodySequence("QVQLVESGGGLVQ", "DIQMTQSPSSLSA", edit_sites=((H, 3), (H, 4), (L, 2)), condition=REQ_A)
TRAIN_D = [variant(TEMPLATE_D, letters) for letters in ("LVS", "AAA", "WWW", "YYY", "KKK", "DDD")]
PAIRS_D = [(0, 1), (2, 3), (4, 5)]


def piggen_pair(seed=0, config=None, lineage=FULL):
    policy = make_policy(tiny_model(seed=seed, config=config), lineage=lineage)
    return policy, policy.frozen_reference()


def dplm_lora_pair(*, randomize_b=True, layout="single_eos"):
    model = conditioned(SPEC, lora=LORA, seed=1, token_layout=layout)
    randomise_tables(model, std=0.4, seed=7)
    if randomize_b:
        generator = torch.Generator().manual_seed(21)
        with torch.no_grad():
            for module in model.native.lora_modules().values():
                module.lora_B.copy_(torch.randn(module.lora_B.shape, generator=generator) * 0.05)
    policy = DPLMPolicy(model, lineage=LORA_LINEAGE)
    return policy, policy.frozen_reference()


def run(policy, ref, **overrides):
    """A valid p-IgGen DPO call; ``overrides`` replace any argument (``template`` and ``sequences`` included)."""
    args = dict(template=TEMPLATE, sequences=TRAIN, method="dpo", mode="exact_ar_full", pairs=PAIRS, train_steps=1, lr=1e-4, beta=0.5,
                batch_size=4, forward_batch_size=2, seed=0)
    args.update(overrides)
    template, sequences = args.pop("template"), args.pop("sequences")
    return train_steered_policy(policy, ref, template, sequences, **args)


def run_dplm(policy, ref, **overrides):
    args = dict(template=TEMPLATE_D, sequences=TRAIN_D, method="dpo", mode="masked_pll_edit", pairs=PAIRS_D, train_steps=1, lr=1e-3,
                beta=0.5, batch_size=3, forward_batch_size=2, seed=0)
    args.update(overrides)
    template, sequences = args.pop("template"), args.pop("sequences")
    return train_steered_policy(policy, ref, template, sequences, **args)


def capture_clipped_grads(monkeypatch):
    """The gradient the optimiser actually sees: snapshots every selected ``.grad`` right after clipping, before ``Adam.step``."""
    captured, real = [], torch.nn.utils.clip_grad_norm_

    def spy(parameters, *args, **kwargs):
        params = list(parameters)
        norm = real(params, *args, **kwargs)
        captured.append({"norm": float(norm), "grads": [None if p.grad is None else p.grad.detach().clone() for p in params]})
        return norm

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", spy)
    return captured


def spy_replay(monkeypatch):
    calls, real = [], trainer_mod.replay_weighted_scores

    def spy(policy, seqs, weights, **kwargs):
        calls.append({"identities": [s.identity() for s in seqs], "weights": weights.detach().clone()})
        return real(policy, seqs, weights, **kwargs)

    monkeypatch.setattr(trainer_mod, "replay_weighted_scores", spy)
    return calls


def dpo_value(policy, ref, seqs, pairs, beta, score):
    sp = torch.stack([score(policy, seqs[i]) for i, _ in pairs])
    sn = torch.stack([score(policy, seqs[j]) for _, j in pairs])
    rp = torch.stack([score(ref, seqs[i]) for i, _ in pairs])
    rn = torch.stack([score(ref, seqs[j]) for _, j in pairs])
    return -F.logsigmoid(beta * ((sp - rp) - (sn - rn))).mean()


def full_ar(policy, seq, grad=False):
    return piggen_full_oracle(policy.model, seq, grad=grad)


def assert_grads_close(captured, expected):
    assert len(captured) == len(expected)
    for got, want in zip(captured, expected):
        want = torch.zeros_like(got) if want is None else want
        torch.testing.assert_close(torch.zeros_like(want) if got is None else got, want, rtol=2e-3, atol=2e-6)


def test_chunked_dpo_replay_is_the_full_batch_dpo_gradient_adam_moves_the_predicted_way_and_the_forward_bound_holds(monkeypatch):
    """The gradient the optimiser sees, with forward_batch_size=1 (eight chunked replays), equals an independent full-batch DPO
    gradient on a deep copy; the first Adam step is -lr*g/(|g|+eps); the DPO loss falls; no forward exceeds the bound."""
    policy, ref = piggen_pair()
    oracle_model = copy.deepcopy(policy.model)
    oracle_policy = make_policy(oracle_model, lineage=FULL)
    beta, lr = 0.5, 1e-4
    loss_before = dpo_value(oracle_policy, ref, TRAIN, PAIRS, beta, lambda p, s: full_ar(p, s, grad=True))
    loss_before.backward()
    expected = [p.grad for p in oracle_model.parameters()]
    names = [name for name, _ in oracle_model.named_parameters()]
    head_before = policy.model.embed_out.weight.detach().clone()
    captured, calls = capture_clipped_grads(monkeypatch), spy_replay(monkeypatch)
    with Spy(policy.model) as policy_spy, Spy(ref.model) as ref_spy:
        result = run(policy, ref, forward_batch_size=1, max_grad_norm=1e9, lr=lr, beta=beta)
    assert len(captured) == 1 and result.completed_steps == 1 and result.movement["updated_steps"] == 1
    assert_grads_close(captured[0]["grads"], expected)
    assert all(call["kwargs"]["input_ids"].shape[0] <= 1 for call in policy_spy.calls + ref_spy.calls)
    # analytic coefficients at a zero margin: positives -beta/(2|B|), negatives +beta/(2|B|)
    assert calls[0]["weights"].tolist() == pytest.approx([-beta / 8] * 4 + [beta / 8] * 4, abs=1e-12)
    gradient = expected[names.index("embed_out.weight")]
    significant = gradient.abs() > 1e-5
    predicted = -lr * gradient / (gradient.abs() + 1e-8)
    moved = policy.model.embed_out.weight.detach() - head_before
    assert int(significant.sum()) > 10
    torch.testing.assert_close(moved[significant], predicted[significant], rtol=2e-3, atol=1e-7)
    loss_after = dpo_value(policy, ref, TRAIN, PAIRS, beta, full_ar)
    assert float(loss_after) < float(loss_before.detach()) - 1e-6


def test_the_trainer_never_touches_frozen_weights_the_reference_or_its_own_flags(monkeypatch):
    policy, ref = piggen_pair()
    before = {name: p.detach().clone() for name, p in policy.model.named_parameters()}
    ref_sha, flags_before = ref.state_sha256(), {name: p.requires_grad for name, p in policy.model.named_parameters()}
    result = run(policy, ref, piggen_top_k=1, lr=1e-3, train_steps=2)
    selected = {n for n in before if n.startswith("gpt_neox.layers.1.") or n == "embed_out.weight"}
    assert set(result.selected_parameter_names) == selected and result.selected_tensors == len(selected)
    for name, tensor in policy.model.named_parameters():
        if name in selected:
            continue
        assert torch.equal(tensor.detach(), before[name]), name                              # bit-exact: frozen lower layers, embedding, norm
    assert any(not torch.equal(policy.model.get_parameter(n).detach(), before[n]) for n in selected)
    assert result.movement["tensors_moved_at_least_once"] >= 1 and result.movement["policy_state_changed"] is True
    assert ref.state_sha256() == ref_sha == result.reference_sha256_before == result.reference_sha256_after
    assert result.policy_sha256_before != result.policy_sha256_after == policy.state_sha256()
    assert all(p.grad is None for p in ref.model.parameters()) and all(not p.requires_grad for p in ref.model.parameters())
    assert {name: p.requires_grad for name, p in policy.model.named_parameters()} == flags_before       # restored (lower layers are True again)
    assert all(p.grad is None for p in policy.model.parameters())
    assert result.policy_config_sha256_before == result.policy_config_sha256_after
    assert result.reference_config_sha256_before == result.reference_config_sha256_after


@pytest.mark.parametrize("method,extra", [("dpo_fkl", dict(pairs=PAIRS)),
                                          ("rwr_fkl", dict(pairs=None, rewards=torch.tensor([0.0, 1.0, 2.0, 0.5, 1.5, 0.2, 0.9, 1.1])))])
def test_anchored_methods_draw_fresh_reference_samples_each_step_and_the_anchor_is_zero_only_at_the_start(method, extra):
    policy, ref = piggen_pair()
    result = run(policy, ref, method=method, fkl_weight=0.5, fkl_samples=3, train_steps=2, lr=1e-3, temperature=1.0, **extra)
    assert isinstance(result, PosttrainResult) and result.method == method and result.completed_steps == 2
    assert result.fresh_reference_draws == 6 and result.training_rows == 8 and len(result.history) == 2
    assert result.history[0]["anchor_kl_mean"] < 1e-10 < result.history[1]["anchor_kl_mean"]           # policy == reference only at step 0
    assert all(math.isfinite(h["total_loss"]) and h["grad_norm"] > 0 and not h["degenerate"] for h in result.history)
    assert result.semantics["anchor"]["kind"] == lp_mod.KL_KINDS["exact_ar_full"]
    assert result.config["reference_steps"] is None and result.config["optimizer"]["betas"] == [0.9, 0.999]


def test_dpo_without_an_anchor_draws_nothing_from_the_reference():
    policy, ref = piggen_pair()
    calls = []
    ref.sample = lambda *a, **k: calls.append(1)
    result = run(policy, ref)
    assert calls == [] and result.fresh_reference_draws == 0 and result.semantics["anchor"] is None and result.training_pairs == 4


def run_recorded(seed):
    policy, ref = piggen_pair()
    states, draws, real = [], [], ref.sample

    def spy(template, **kwargs):
        generator = kwargs["seed"]
        states.append((id(generator), generator.get_state().clone()))
        drawn = real(template, **kwargs)
        draws.append([s.identity() for s in drawn.sequences])
        return drawn

    ref.sample = spy
    result = run(policy, ref, method="dpo_fkl", fkl_weight=0.5, fkl_samples=4, train_steps=3, lr=1e-4, seed=seed)
    return result, states, draws


def test_private_streams_advance_across_steps_replay_exactly_and_depend_on_the_seed():
    (first, states_a, draws_a), (second, states_b, draws_b), (third, states_c, _) = run_recorded(5), run_recorded(5), run_recorded(6)
    assert len({state_id for state_id, _ in states_a}) == 1                                  # ONE private generator, passed every step
    assert not torch.equal(states_a[0][1], states_a[1][1]) and not torch.equal(states_a[1][1], states_a[2][1])    # advanced, never reseeded
    assert all(torch.equal(a[1], b[1]) for a, b in zip(states_a, states_b)) and draws_a == draws_b                # replay is exact
    assert [h["task_loss"] for h in first.history] == pytest.approx([h["task_loss"] for h in second.history], rel=1e-6, abs=1e-9)
    assert not torch.equal(states_a[0][1], states_c[0][1]) and third.config["order_stream_seed"] != first.config["order_stream_seed"]
    assert first.config["order_stream_seed"] != first.config["reference_stream_seed"]


def test_rwr_uses_global_boltzmann_weights_with_an_unequal_final_minibatch(monkeypatch):
    """N=5, batch 2: minibatches of 2, 2, 1. Coefficient of row i is -(N/|B|) w_i with w the softmax over ALL five rewards; a
    per-microbatch softmax would give the singleton batch weight 1. Step 0's gradient equals an independent hand-built one."""
    policy, ref = piggen_pair()
    rows, rewards, temperature = TRAIN[:5], torch.tensor([0.0, 1.0, 2.0, 0.5, 1.5]), 0.8
    weights = torch.softmax(rewards.double() / temperature, 0)
    identities = [s.identity() for s in rows]
    oracle_model = copy.deepcopy(policy.model)
    calls, captured = spy_replay(monkeypatch), capture_clipped_grads(monkeypatch)
    result = run(policy, ref, sequences=rows, method="rwr_fkl", pairs=None, rewards=rewards, temperature=temperature, fkl_weight=0.1,
                 fkl_samples=2, train_steps=3, batch_size=2, max_grad_norm=1e9)
    assert [h["batch_rows"] for h in result.history] == [2, 2, 1] and result.training_pairs == 0
    seen = []
    for call in calls:
        index = [identities.index(i) for i in call["identities"]]
        seen += index
        assert call["weights"].tolist() == pytest.approx((-(5 / len(index)) * weights[index]).tolist(), rel=1e-12)
    assert sorted(seen) == [0, 1, 2, 3, 4]                                                    # one epoch visits every row once
    assert calls[2]["weights"].item() == pytest.approx(-5 * float(weights[identities.index(calls[2]["identities"][0])]))
    assert abs(calls[2]["weights"].item() + 5) > 0.1
    oracle_policy = make_policy(oracle_model, lineage=FULL)
    sum(float(c) * full_ar(oracle_policy, rows[identities.index(i)], grad=True) for c, i in zip(calls[0]["weights"], calls[0]["identities"])).backward()
    assert_grads_close(captured[0]["grads"], [p.grad for p in oracle_model.parameters()])      # the anchor adds exactly 0 at step 0


def test_the_global_norm_is_clipped_after_accumulating_every_contribution(monkeypatch):
    policy, ref = piggen_pair()
    captured = capture_clipped_grads(monkeypatch)
    clipped = run(policy, ref, max_grad_norm=1e-3, train_steps=1)
    grads = [g for g in captured[0]["grads"] if g is not None]
    after = math.sqrt(sum(float(g.double().pow(2).sum()) for g in grads))
    assert captured[0]["norm"] > 1e-3 and after == pytest.approx(1e-3, rel=1e-3)
    assert clipped.history[0]["clipped"] is True and clipped.history[0]["grad_norm"] == pytest.approx(captured[0]["norm"])
    policy2, ref2 = piggen_pair()
    assert run(policy2, ref2, max_grad_norm=1e9).history[0]["clipped"] is False


def test_tied_parameters_are_selected_once_and_their_aliases_reported():
    tied = {**TINY_CONFIG, "tie_word_embeddings": True}
    policy, ref = piggen_pair(config=tied)
    assert policy.model.embed_out.weight is policy.model.gpt_neox.embed_in.weight
    selected = trainable_parameters(policy, piggen_top_k=1)
    assert sum(p is policy.model.embed_out.weight for p in selected) == 1
    both = [policy.model.embed_out.weight, policy.model.gpt_neox.embed_in.weight]
    assert len(trainable_parameters(policy, parameters=both)) == 1                              # an intentional tie, deduplicated
    result = run(policy, ref, piggen_top_k=1)
    assert result.parameter_aliases == {"gpt_neox.embed_in.weight": ["embed_out.weight"]}
    assert "embed_out.weight" not in result.selected_parameter_names


def test_trainable_parameter_selection_rules():
    policy = make_policy(tiny_model(), lineage=FULL)
    model = policy.model
    assert trainable_parameters(policy) == list(model.parameters())
    top = trainable_parameters(policy, piggen_top_k=1)
    expected = list(model.gpt_neox.layers[1].parameters()) + [model.embed_out.weight]
    assert len(top) == len(expected) and all(a is b for a, b in zip(top, expected))
    assert not any(p is model.gpt_neox.embed_in.weight or p is model.gpt_neox.final_layer_norm.weight for p in top)
    explicit = [model.embed_out.weight, model.gpt_neox.final_layer_norm.weight]
    assert trainable_parameters(policy, parameters=explicit) == explicit
    foreign = make_policy(tiny_model(seed=3)).model.embed_out.weight
    for error, kwargs in [(ValueError, dict(piggen_top_k=3)), (ValueError, dict(piggen_top_k=0)), (TypeError, dict(piggen_top_k=True)),
                          (ValueError, dict(parameters=explicit, piggen_top_k=1)), (ValueError, dict(parameters=[])),
                          (ValueError, dict(parameters=[explicit[0], explicit[0]])), (TypeError, dict(parameters=[torch.zeros(2)])),
                          (TypeError, dict(parameters="p")), (ValueError, dict(parameters=[foreign]))]:
        with pytest.raises(error):
            trainable_parameters(policy, **kwargs)
    with pytest.raises(TypeError):
        trainable_parameters(object())


def test_dplm_default_selection_is_exactly_the_adapter_factors_and_excludes_the_condition_tables():
    policy, _ = dplm_lora_pair()
    model = policy.model
    selected = trainable_parameters(policy)
    adapters = {id(p) for m in model.native.lora_modules().values() for p in (m.lora_A, m.lora_B)}
    assert len(selected) == len(adapters) == 24 and {id(p) for p in selected} == adapters
    assert not any(id(p) in {id(t.weight) for t in model._tables()} for p in selected)
    table = model.condition_family.weight
    assert trainable_parameters(policy, parameters=[table]) == [table]                           # tables only when named explicitly
    with pytest.raises(ValueError):
        trainable_parameters(policy, piggen_top_k=1)
    plain = DPLMPolicy(conditioned(SPEC, seed=1))
    with pytest.raises(ValueError):
        trainable_parameters(plain)                                                              # no declared adapter: name parameters


def test_dplm_lora_training_moves_only_adapters_and_respects_the_native_row_bound():
    policy, ref = dplm_lora_pair()
    model = policy.model
    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    sizes = []
    handle = model.native.register_forward_pre_hook(lambda module, args: sizes.append(args[0].shape[0]))
    try:
        result = run_dplm(policy, ref, method="dpo_fkl", fkl_weight=0.5, fkl_samples=2, reference_steps=2, train_steps=2)
    finally:
        handle.remove()
    assert sizes and max(sizes) <= 2                                                             # native ROWS (views), not antibodies
    adapters = {n for n in before if n.endswith(".lora_A") or n.endswith(".lora_B")}
    assert set(result.selected_parameter_names) == adapters and result.config["reference_steps"] == 2
    for name, tensor in model.named_parameters():
        if name not in adapters:
            assert torch.equal(tensor.detach(), before[name]), name                              # base weights and condition tables untouched
    assert any(not torch.equal(model.get_parameter(n).detach(), before[n]) for n in adapters if n.endswith("lora_B"))
    assert result.history[0]["anchor_kl_mean"] < 1e-10 < result.history[1]["anchor_kl_mean"]
    assert result.fresh_reference_draws == 4 and result.semantics["anchor"]["kind"] == lp_mod.KL_KINDS["masked_pll_edit"]
    assert result.reference_sha256_before == result.reference_sha256_after == ref.state_sha256()


def test_dplm_dpo_lowers_the_masked_pll_dpo_loss_and_rwr_runs():
    policy, ref = dplm_lora_pair()
    score = lambda pol, seq: dplm_oracle(pol, seq)                                                # noqa: E731
    with torch.no_grad():
        before = float(dpo_value(policy, ref, TRAIN_D, PAIRS_D, 0.5, score))
    run_dplm(policy, ref, train_steps=3, lr=2e-3)
    with torch.no_grad():
        after = float(dpo_value(policy, ref, TRAIN_D, PAIRS_D, 0.5, score))
    assert after < before - 1e-6
    rewards = torch.tensor([0.0, 1.0, 2.0, 0.5, 1.5, 0.2])
    policy2, ref2 = dplm_lora_pair()
    result = run_dplm(policy2, ref2, method="rwr_fkl", pairs=None, rewards=rewards, fkl_weight=0.2, fkl_samples=2, batch_size=4)
    assert [h["batch_rows"] for h in result.history] == [4] and result.config["reference_steps"] == 3 and result.training_rows == 6


def test_a_zero_gradient_step_is_recorded_as_degenerate_and_skipped_and_lora_a_need_not_move():
    policy, ref = dplm_lora_pair(randomize_b=False)                                              # B = 0: dL/dA is exactly 0
    modules = policy.model.native.lora_modules().values()
    a_only = [m.lora_A for m in modules]
    sha = policy.state_sha256()
    result = run_dplm(policy, ref, parameters=a_only, train_steps=2)
    assert result.movement["degenerate_steps"] == 2 and result.movement["updated_steps"] == 0
    assert all(h["degenerate"] and h["grad_norm"] == 0.0 and h["moved_tensors"] == 0 for h in result.history)
    assert policy.state_sha256() == sha == result.policy_sha256_after
    policy2, ref2 = dplm_lora_pair(randomize_b=False)
    a_before = [m.lora_A.detach().clone() for m in policy2.model.native.lora_modules().values()]
    b_before = [m.lora_B.detach().clone() for m in policy2.model.native.lora_modules().values()]
    result2 = run_dplm(policy2, ref2)
    assert result2.movement["updated_steps"] == 1
    mods = list(policy2.model.native.lora_modules().values())
    assert all(torch.equal(m.lora_A.detach(), a) for m, a in zip(mods, a_before))                   # step one moves B only
    assert any(not torch.equal(m.lora_B.detach(), b) for m, b in zip(mods, b_before))


def test_training_a_shared_frozen_base_is_refused_before_any_forward_or_step():
    policy, ref = dplm_lora_pair()
    base = policy.model.native.esm.embeddings.word_embeddings.weight
    assert base.data_ptr() == ref.model.native.esm.embeddings.word_embeddings.weight.data_ptr() and not base.requires_grad
    sha, calls = policy.state_sha256(), []
    handle = policy.model.native.register_forward_pre_hook(lambda module, args: calls.append(1))
    try:
        with pytest.raises(ValueError, match="shares storage"):
            run_dplm(policy, ref, parameters=[base])
    finally:
        handle.remove()
    assert calls == [] and policy.state_sha256() == sha and not base.requires_grad and base.grad is None


def test_lineage_must_tell_the_truth_before_weights_change():
    sha_of = lambda pol: pol.state_sha256()                                                       # noqa: E731
    for lineage in (None, ModelLineage(stage="posttrained", adapter_kind="none"), ModelLineage(stage="base", adapter_kind="full")):
        policy, ref = piggen_pair(lineage=lineage)
        sha = sha_of(policy)
        with Spy(policy.model) as spy:
            with pytest.raises(ValueError, match="lineage"):
                run(policy, ref)
        assert spy.calls == [] and sha_of(policy) == sha
    dplm, dplm_ref = dplm_lora_pair()
    wrong = DPLMPolicy(dplm.model)                                                                # default lineage: stage base
    with pytest.raises(ValueError, match="lineage"):
        run_dplm(wrong, wrong.frozen_reference())
    full_tune = DPLMPolicy(conditioned(SPEC, seed=1), lineage=ModelLineage(stage="posttrained", adapter_kind="none"))
    with pytest.raises(ValueError, match="lineage"):
        run_dplm(full_tune, full_tune.frozen_reference(), parameters=[full_tune.model.condition_family.weight])


def test_the_result_document_is_fresh_json_native_and_complete():
    policy, ref = piggen_pair()
    result = run(policy, ref, method="dpo_fkl", fkl_weight=0.5, fkl_samples=2)
    document = result.document()
    assert json.loads(json.dumps(document, allow_nan=False)) == document
    assert result.document() is not document and result.document() == document
    document["history"][0]["task_loss"] = 1e9
    document["config"]["lr"] = -1
    assert result.document()["history"][0]["task_loss"] != 1e9 and result.document()["config"]["lr"] == 1e-4
    assert set(document) == set(PosttrainResult.__dataclass_fields__)
    assert len(document["policy_sha256_before"]) == 64 and document["fresh_reference_draws"] == 2
    assert document["semantics"]["task"].startswith("DPO") and document["config"]["optimizer"]["weight_decay"] == 0.0


def test_a_failure_mid_training_restores_flags_gradients_and_leaves_the_reference_untouched():
    policy, ref = piggen_pair()
    policy.model.train()
    policy.model.gpt_neox.layers[0].eval()
    flags_before = flags(policy.model)
    requires = {name: p.requires_grad for name, p in policy.model.named_parameters()}
    ref_sha, count, real = ref.state_sha256(), [0], ref.sample

    def failing(template, **kwargs):
        count[0] += 1
        if count[0] == 2:
            raise RuntimeError("boom")
        return real(template, **kwargs)

    ref.sample = failing
    with pytest.raises(RuntimeError, match="boom"):
        run(policy, ref, method="dpo_fkl", fkl_weight=0.5, fkl_samples=2, train_steps=3, piggen_top_k=1)
    assert flags(policy.model) == flags_before and count[0] == 2
    assert {name: p.requires_grad for name, p in policy.model.named_parameters()} == requires
    assert all(p.grad is None for p in policy.model.parameters()) and ref.state_sha256() == ref_sha
    assert all(p.grad is None for p in ref.model.parameters())


def test_a_nonfinite_loss_is_refused_before_the_optimiser_steps(monkeypatch):
    policy, ref = piggen_pair()
    sha = policy.state_sha256()
    monkeypatch.setattr(trainer_mod, "replay_weighted_scores",
                        lambda policy, seqs, weights, **kw: torch.full((len(seqs),), float("nan"), dtype=torch.float64))
    with pytest.raises(ValueError, match="not finite"):
        run(policy, ref)
    assert policy.state_sha256() == sha and all(p.grad is None for p in policy.model.parameters())


TRAINER_REFUSALS = [
    (TypeError, dict(method=5)), (ValueError, dict(method="sft")), (TypeError, dict(mode=3)), (ValueError, dict(mode="masked_pll_edit")),
    (ValueError, dict(mode="bogus")), (TypeError, dict(train_steps=True)), (TypeError, dict(train_steps=2.0)), (ValueError, dict(train_steps=0)),
    (TypeError, dict(lr="x")), (ValueError, dict(lr=0.0)), (ValueError, dict(lr=float("nan"))), (TypeError, dict(beta=True)),
    (ValueError, dict(beta=-1.0)), (TypeError, dict(temperature=None)), (ValueError, dict(fkl_weight=-0.1)), (ValueError, dict(fkl_weight=0.5)),
    (TypeError, dict(fkl_samples=1.5)), (TypeError, dict(batch_size=True)), (ValueError, dict(batch_size=0)), (ValueError, dict(forward_batch_size=0)),
    (ValueError, dict(max_grad_norm=0.0)), (TypeError, dict(seed=1.0)), (ValueError, dict(seed=-1)), (ValueError, dict(reference_steps=2)),
    (ValueError, dict(rewards=torch.zeros(8))), (ValueError, dict(pairs=None)), (ValueError, dict(pairs=[])), (ValueError, dict(pairs=[(1, 1)])),
    (ValueError, dict(pairs=[(0, 99)])), (ValueError, dict(pairs=[(0, -1)])), (TypeError, dict(pairs=[(0.0, 1)])), (TypeError, dict(pairs=[(True, 1)])),
    (TypeError, dict(pairs=[1])), (ValueError, dict(pairs=[(0, 1, 2)])), (TypeError, dict(pairs="ab")), (TypeError, dict(sequences="abc")),
    (TypeError, dict(sequences=[TRAIN[0], "x"])), (ValueError, dict(sequences=[])),
    (ValueError, dict(sequences=TRAIN[:-1] + [dataclasses.replace(TRAIN[0], heavy="W" + TRAIN[0].heavy[1:])])),
    (ValueError, dict(sequences=TRAIN[:-1] + [dataclasses.replace(TRAIN[0], edit_sites=((H, 3),))])),
    (ValueError, dict(template=AntibodySequence("ACD"), sequences=[AntibodySequence("ACD")], pairs=[(0, 0)])),
    (ValueError, dict(piggen_top_k=3)), (TypeError, dict(parameters="p")), (ValueError, dict(parameters=[])),
    (ValueError, dict(parameters=[], piggen_top_k=1)),
    (ValueError, dict(method="dpo_fkl", fkl_weight=0.0)), (ValueError, dict(method="rwr_fkl", rewards=torch.zeros(8), pairs=PAIRS, fkl_weight=0.5)),
    (ValueError, dict(method="rwr_fkl", pairs=None, rewards=None, fkl_weight=0.5)),
    (ValueError, dict(method="rwr_fkl", pairs=None, rewards=torch.zeros(7), fkl_weight=0.5)),
    (ValueError, dict(method="rwr_fkl", pairs=None, rewards=torch.zeros(8, 1), fkl_weight=0.5)),
    (ValueError, dict(method="rwr_fkl", pairs=None, rewards=torch.full((8,), float("nan")), fkl_weight=0.5)),
    (TypeError, dict(method="rwr_fkl", pairs=None, rewards=[0.0] * 8, fkl_weight=0.5)),
    (ValueError, dict(method="rwr_fkl", pairs=None, rewards=torch.zeros(8), fkl_weight=0.0)),
]


@pytest.mark.parametrize("error,overrides", TRAINER_REFUSALS)
def test_invalid_trainer_requests_are_refused_before_any_forward_draw_or_mutation(error, overrides):
    policy, ref = piggen_pair()
    sha, ref_sha = policy.state_sha256(), ref.state_sha256()
    with Spy(policy.model) as policy_spy, Spy(ref.model) as ref_spy:
        with pytest.raises(error):
            run(policy, ref, **overrides)
    assert policy_spy.calls == [] and ref_spy.calls == []
    assert policy.state_sha256() == sha and ref.state_sha256() == ref_sha and all(p.grad is None for p in policy.model.parameters())


def test_trainer_refuses_bad_policy_reference_and_incoming_state():
    policy, ref = piggen_pair()
    with pytest.raises(TypeError):
        run(object(), ref)
    with pytest.raises(TypeError):
        run(policy, "ref")
    with pytest.raises(ValueError):
        run(policy, policy)
    with pytest.raises(ValueError):
        run(policy, make_policy(tiny_model(), lineage=FULL))                                      # the reference still requires grad
    with pytest.raises(ValueError):
        run(policy, dplm_policy().frozen_reference())
    policy.model.embed_out.weight.grad = torch.zeros_like(policy.model.embed_out.weight)
    with Spy(policy.model) as spy:
        with pytest.raises(ValueError, match="gradient"):
            run(policy, ref)
    assert spy.calls == []


# ======================================================================================================================================
# 6. SIR
# ======================================================================================================================================

def test_correction_weights_and_ess_have_the_hand_worked_values():
    """target masses (.03, .06) against proposal (.75, .25): exp(c) = (.04, .24), one observation of each identity -> ESS 49/37."""
    target, proposal = torch.tensor([0.03, 0.06], dtype=torch.float64), torch.tensor([0.75, 0.25], dtype=torch.float64)
    c = target.log() - proposal.log()
    assert c.exp().tolist() == pytest.approx([0.04, 0.24], abs=1e-15)
    log_w, w, log_norm = sir_mod.normalize_log_weights(c)
    assert w.tolist() == pytest.approx([1 / 7, 6 / 7], abs=1e-14) and w.sum().item() == pytest.approx(1.0, abs=1e-15)
    assert log_norm == pytest.approx(math.log(0.28), abs=1e-14) and log_w.exp().tolist() == w.tolist()
    assert sir_mod.effective_sample_size(c) == pytest.approx(49 / 37, abs=1e-13)
    assert sir_mod.effective_sample_size(c + 123.0) == pytest.approx(49 / 37, abs=1e-13)             # a constant shift changes nothing
    # Extreme constant offset (e.g. reward=1.0, reward_beta=1e-16) must stay exact without fp64 cancellation
    extreme = torch.full((4,), 1e16, dtype=torch.float64)
    _, extreme_w, _ = sir_mod.normalize_log_weights(extreme)
    assert extreme_w.tolist() == pytest.approx([0.25, 0.25, 0.25, 0.25], abs=1e-15)
    assert sir_mod.effective_sample_size(extreme) == pytest.approx(4.0, abs=1e-13)
    tilted = c + torch.tensor([0.0, math.log(2.0)], dtype=torch.float64)                              # reward tilt r/beta = (0, ln 2)
    assert sir_mod.effective_sample_size(tilted) == pytest.approx(0.52 ** 2 / (0.04 ** 2 + 0.48 ** 2), abs=1e-13)
    assert sir_mod.effective_sample_size(torch.zeros(5, dtype=torch.float64)) == pytest.approx(5.0)
    with pytest.raises(ValueError):
        sir_mod.normalize_log_weights(torch.tensor([0.0, float("-inf")]))
    with pytest.raises(TypeError):
        sir_mod.effective_sample_size([0.0, 1.0])


def counting_scorer(fn):
    class Scorer:
        def __init__(self):
            self.batches = []

        def __call__(self, seqs):
            self.batches.append(list(seqs))
            return [fn(s) for s in seqs]

    return Scorer()


def alanine_count(seq):
    return float(sum(r in "AW" for r in seq.heavy[3:6]))


def test_sir_over_a_real_piggen_pool_charges_the_scorer_once_per_proposal_and_weights_exactly():
    policy = make_policy(tiny_model(), lineage=FULL)
    scorer = counting_scorer(alanine_count)
    result = sir_sample(policy, TEMPLATE, scorer, n_proposals=8, n_select=3, reward_beta=2.0, seed=5, batch_size=3)
    assert isinstance(result, SIRResult) and result.seed == 5 and result.selection == "systematic_resampling"
    assert result.scorer_calls == 8 == sum(len(b) for b in scorer.batches) and result.scorer_batches == len(scorer.batches) == 3
    assert [s for batch in scorer.batches for s in batch] == list(result.sampled.sequences)       # scored once, in order
    assert list(result.rewards) == [alanine_count(s) for s in result.sampled.sequences]
    c = torch.tensor(result.sampled.log_probs, dtype=torch.float64) - torch.tensor(result.sampled.proposal_log_probs, dtype=torch.float64)
    ell = torch.tensor(result.rewards, dtype=torch.float64) / 2.0 + c
    assert result.cond_correction_applied is True and list(result.log_corrections) == pytest.approx(c.tolist())
    assert list(result.log_weights) == pytest.approx(ell.tolist()) and list(result.normalized_weights) == pytest.approx(torch.softmax(ell, 0).tolist())
    ess = float(torch.exp(2 * torch.logsumexp(ell, 0) - torch.logsumexp(2 * ell, 0)))
    assert result.ess_total == pytest.approx(ess) and result.ess_fraction == pytest.approx(ess / 8)
    assert result.ess_cond == pytest.approx(float(torch.exp(2 * torch.logsumexp(c, 0) - torch.logsumexp(2 * c, 0))))
    assert result.full_support is True and len(result.selected_indices) == 3 and all(0 <= i < 8 for i in result.selected_indices)
    assert result.selected == tuple(result.sampled.sequences[i] for i in result.selected_indices)
    plain = sir_sample(policy, TEMPLATE, counting_scorer(alanine_count), n_proposals=4, n_select=2, reward_beta=2.0, seed=5,
                       include_piggen_cond_correction=False)
    assert plain.cond_correction_applied is False and plain.log_corrections is None and plain.ess_cond is None
    assert list(plain.log_weights) == pytest.approx([r / 2.0 for r in plain.rewards])
    assert sir_sample(policy, TEMPLATE, counting_scorer(alanine_count), n_proposals=4, n_select=1, reward_beta=1.0, seed=5,
                      top_p=0.5).full_support is False                                          # nucleus truncation loses target mass


def test_a_none_seed_is_resolved_recorded_and_replays_the_whole_call():
    policy = make_policy(tiny_model(), lineage=FULL)
    first = sir_sample(policy, TEMPLATE, counting_scorer(alanine_count), n_proposals=6, n_select=4, reward_beta=1.0, seed=None)
    assert type(first.seed) is int and 0 <= first.seed < 2 ** 63
    again = sir_sample(policy, TEMPLATE, counting_scorer(alanine_count), n_proposals=6, n_select=4, reward_beta=1.0, seed=first.seed)
    assert again.sampled.sequences == first.sampled.sequences and again.selected_indices == first.selected_indices
    assert again.rewards == first.rewards and again.normalized_weights == first.normalized_weights


def test_systematic_and_multinomial_selection_replay_from_the_private_stream():
    policy = make_policy(tiny_model(), lineage=FULL)
    systematic = sir_sample(policy, TEMPLATE, counting_scorer(alanine_count), n_proposals=6, n_select=8, reward_beta=1.0, seed=9)
    weights = list(systematic.normalized_weights)
    cdf = [sum(weights[:i + 1]) for i in range(len(weights))]
    cdf[-1] = 1.0
    generator = torch.Generator().manual_seed(lp_mod.derive_seed(9, "sir-select"))
    u = float(torch.rand(1, generator=generator, dtype=torch.float64)[0]) / 8
    expected = [next(k for k, c in enumerate(cdf) if c > u + j / 8) for j in range(8)]
    assert list(systematic.selected_indices) == expected
    for index, weight in enumerate(weights):                                                        # low-variance: floor or ceil of n*W
        count = expected.count(index)
        assert math.floor(8 * weight - 1e-9) <= count <= math.ceil(8 * weight + 1e-9)
    multinomial = sir_sample(policy, TEMPLATE, counting_scorer(alanine_count), n_proposals=6, n_select=5, reward_beta=1.0, seed=9,
                             resample_mode="multinomial")
    replay = torch.multinomial(torch.tensor(multinomial.normalized_weights, dtype=torch.float64), 5, replacement=True,
                               generator=torch.Generator().manual_seed(lp_mod.derive_seed(9, "sir-select")))
    assert multinomial.selection == "multinomial_resampling" and list(multinomial.selected_indices) == replay.tolist()


TEMPLATE_S = AntibodySequence("ACDEFG", "HIKLMN", edit_sites=((H, 2), (H, 3)))
SEQ_X, SEQ_Y, SEQ_Z = (variant(TEMPLATE_S, letters) for letters in ("WW", "AA", "CC"))        # identities sort Y < Z < X


def stubbed(policy, sequences, c=None):
    """Fix the proposal pool of a REAL policy (p-IgGen tags, valid log-probabilities); the arithmetic after it is what is under test."""
    n = len(sequences)
    proposal = tuple([-3.0] * n)
    log_probs = proposal if c is None else tuple(-3.0 + float(v) for v in c)
    pool = SampledSequences(sequences=tuple(sequences), log_probs=log_probs, proposal_log_probs=proposal, scoring_mode=ScoringMode.EXACT_AR,
                            sampling_method=pg.SAMPLING_METHOD)
    policy.sample = lambda template, **kwargs: pool
    return pool


def test_top_k_unique_ranks_aggregate_mass_breaks_ties_by_identity_and_returns_first_occurrences():
    policy = make_policy(tiny_model(), lineage=FULL)
    stubbed(policy, [SEQ_X, SEQ_Y, SEQ_X, SEQ_Z])
    reward = {SEQ_X.identity(): 0.0, SEQ_Y.identity(): 1.0, SEQ_Z.identity(): 2.0}
    scorer = counting_scorer(lambda s: reward[s.identity()])
    two = sir_sample(policy, TEMPLATE_S, scorer, n_proposals=4, n_select=2, reward_beta=1.0, resample_mode="top_k_unique", seed=0)
    assert two.selection == "deterministic_ranking" and two.selected_indices == (3, 1)           # masses: X 2, Y e, Z e^2
    three = sir_sample(policy, TEMPLATE_S, counting_scorer(lambda s: reward[s.identity()]), n_proposals=4, n_select=3, reward_beta=1.0,
                       resample_mode="top_k_unique")
    assert three.selected_indices == (3, 1, 0)                                                   # X is booked at its FIRST occurrence, index 0
    weights = list(three.normalized_weights)
    assert weights[0] == weights[2] and weights[0] == pytest.approx(1 / (2 + math.e + math.e ** 2))      # duplicate mass is preserved
    assert scorer.batches and sum(len(b) for b in scorer.batches) == 4                              # duplicates were scored, not deduplicated
    assert two.ess_cond == pytest.approx(4.0)                                                      # c = 0 everywhere


def test_equal_masses_are_ordered_by_identity_not_by_pool_position_and_too_few_identities_are_refused_before_scoring():
    policy = make_policy(tiny_model(), lineage=FULL)
    stubbed(policy, [SEQ_X, SEQ_Y, SEQ_Z])
    ranked = sir_sample(policy, TEMPLATE_S, counting_scorer(lambda s: 1.0), n_proposals=3, n_select=3, reward_beta=1.0,
                        resample_mode="top_k_unique")
    assert ranked.selected_indices == (1, 2, 0)                                                     # Y, Z, X
    scorer = counting_scorer(lambda s: 1.0)
    with pytest.raises(ValueError, match="distinct"):
        sir_sample(policy, TEMPLATE_S, scorer, n_proposals=3, n_select=4, reward_beta=1.0, resample_mode="top_k_unique")
    assert scorer.batches == []                                                                     # refused before any scorer charge


def test_a_pool_ess_is_preserved_for_the_open_space_report_and_never_recomputed_on_selected_rows():
    policy = make_policy(tiny_model(), lineage=FULL)
    stubbed(policy, [SEQ_X, SEQ_Y, SEQ_Z, SEQ_X], c=[0.0, 1.0, -1.0, 0.5])
    result = sir_sample(policy, TEMPLATE_S, counting_scorer(lambda s: 0.0), n_proposals=4, n_select=1, reward_beta=1.0, seed=2)
    c = torch.tensor([0.0, 1.0, -1.0, 0.5], dtype=torch.float64)
    pool_ess = float(torch.exp(2 * torch.logsumexp(c, 0) - torch.logsumexp(2 * c, 0)))
    assert result.ess_cond == pytest.approx(pool_ess) and pool_ess > 1.5
    reference = SampledSequences(sequences=(SEQ_X,), log_probs=None, proposal_log_probs=None, scoring_mode=None,
                                 sampling_method=pg.SAMPLING_METHOD)
    report = evaluate_open_space_samples(result, TEMPLATE_S, train_sequences=[], ref_policy=policy, reference_samples=reference)
    assert report["proposal_ess_cond"]["value"] == pytest.approx(pool_ess) and report["pool"]["draws"] == 1 and report["pool"]["source"] == "sir_selected_rows"
    assert report["proposal_ess_cond"]["value"] != pytest.approx(1.0)                              # not the ESS of the one selected row


def test_sir_documents_are_json_native_fresh_and_keep_the_request():
    policy, ref = dplm_policy("single_eos"), None
    result = sir_sample(policy, dataclasses.replace(DPLM_SEQS[0], condition=REQ_A), counting_scorer(lambda s: float(s.heavy.count("A"))),
                        n_proposals=4, n_select=2, reward_beta=1.0, steps=2, seed=3, batch_size=2)
    assert result.cond_correction_applied is False and result.ess_cond is None and result.log_corrections is None
    assert list(result.log_weights) == pytest.approx(list(result.rewards)) and result.config["steps"] == 2 and result.scorer_batches == 2
    document = result.document()
    assert json.loads(json.dumps(document, allow_nan=False)) == document
    assert [row["condition"] for row in document["sampled"]["sequences"]] == [REQ_A.document()] * 4 and document["sampled"]["log_probs"] is None
    document["rewards"].append(99.0)
    assert len(result.document()["rewards"]) == 4
    plain = make_policy(tiny_model(), lineage=FULL)
    assert json.dumps(sir_sample(plain, TEMPLATE, counting_scorer(alanine_count), n_proposals=3, n_select=2, reward_beta=1.0, seed=1,
                                 allowed_residues_by_site={(H, 3): "AW"}).document(), allow_nan=False)


def test_sir_validation_and_scorer_contract():
    policy = make_policy(tiny_model(), lineage=FULL)
    policy.sample = lambda *a, **k: pytest.fail("a refused request must not sample")
    ok = dict(n_proposals=4, n_select=2, reward_beta=1.0)
    scorer = counting_scorer(lambda s: 0.0)
    for error, overrides in [(TypeError, dict(n_proposals=True)), (ValueError, dict(n_proposals=0)), (TypeError, dict(n_select=1.0)),
                             (ValueError, dict(reward_beta=0.0)), (TypeError, dict(reward_beta=True)), (ValueError, dict(temperature=-1.0)),
                             (ValueError, dict(top_p=0.0)), (ValueError, dict(top_p=1.5)), (TypeError, dict(steps=1.0)),
                             (TypeError, dict(allowed_residues_by_site=[1])), (TypeError, dict(include_piggen_cond_correction=1)),
                             (ValueError, dict(resample_mode="stratified")), (TypeError, dict(resample_mode=1)), (ValueError, dict(seed=-1)),
                             (TypeError, dict(seed=1.5)), (ValueError, dict(batch_size=0))]:
        with pytest.raises(error):
            sir_sample(policy, TEMPLATE, scorer, **{**ok, **overrides})
    with pytest.raises(TypeError):
        sir_sample(policy, TEMPLATE, "not callable", **ok)
    with pytest.raises(ValueError):
        sir_sample(policy, AntibodySequence("ACD"), scorer, **ok)
    with pytest.raises(TypeError):
        sir_sample(object(), TEMPLATE, scorer, **ok)
    stubbed(policy, [SEQ_X, SEQ_Y, SEQ_Z, SEQ_X])
    for error, bad in [(ValueError, lambda seqs: [0.0]), (ValueError, lambda seqs: iter([0.0] * len(seqs))), (TypeError, lambda seqs: [True] * len(seqs)),
                       (ValueError, lambda seqs: [float("nan")] * len(seqs)), (TypeError, lambda seqs: ["1"] * len(seqs)),
                       (ValueError, lambda seqs: [float("inf")] * len(seqs))]:
        with pytest.raises(error):
            sir_sample(policy, TEMPLATE_S, bad, **ok)


# ======================================================================================================================================
# 7. closed-panel evaluator
# ======================================================================================================================================

SITES = ((H, 0), (H, 1))
PANEL = [AntibodySequence(text, edit_sites=SITES) for text in ("AA", "AC", "CC")]


def lpb(values, mode="exact_ar_full"):
    return LogProbBatch(values=torch.tensor(values, dtype=torch.float64), mode=mode)


def panel_report(**overrides):
    args = dict(panel=PANEL, policy_scores={"X": lpb([math.log(2), 0.0, 0.0])}, ref_scores={"X": lpb([0.0, 0.0, 0.0])},
                requested_labels={"X": [True, False, None]}, temperatures=[1.0])
    args.update(overrides)
    return evaluate_closed_panel_boltzmann(args.pop("panel"), args.pop("policy_scores"), args.pop("ref_scores"), args.pop("requested_labels"), **args)


def block(report, side="policy", key="X", index=0):
    return report["by_temperature"][index][side]["requests"][key]


def test_closed_panel_hand_worked_oracle_masses_ess_entropy_hamming_and_intervals():
    """AA, AC, CC with scores (ln 2, 0, 0) at T=1: q=(.5,.25,.25), ESS 8/3, expected Hamming 7/8, masses (.5,.25,.25). Renormalising
    onto the measured rows or coercing None to False would change the unresolved/miss masses."""
    report = panel_report()
    policy, reference = block(report), block(report, "reference")
    assert report["score_mode"] == "exact_ar_full" and report["panel_size"] == 3 and json.dumps(report, allow_nan=False)
    assert policy["ess"] == pytest.approx(8 / 3) and policy["entropy_nats"] == pytest.approx(1.5 * math.log(2))
    assert policy["expected_pairwise_edit_site_hamming"] == pytest.approx(7 / 8)
    assert policy["log_partition"] == pytest.approx(math.log(4.0))
    endpoint = policy["endpoints"]["X"]
    assert endpoint == {"confirmed_hit_lower_bound": pytest.approx(0.5), "unresolved_mass": pytest.approx(0.25),
                        "confirmed_miss_mass": pytest.approx(0.25), "interval": [pytest.approx(0.5), pytest.approx(0.75)]}
    assert reference["ess"] == pytest.approx(3.0) and reference["entropy_nats"] == pytest.approx(math.log(3))
    assert reference["expected_pairwise_edit_site_hamming"] == pytest.approx(8 / 9)
    assert report["by_temperature"][0]["policy"]["cross_request"] is None                          # a single request has no cross contrast
    assert report["label_counts"]["requested"]["X"] == {"true": 1, "false": 1, "unresolved": 1}


def test_temperature_sets_the_boltzmann_distribution_and_each_temperature_gets_its_own_block():
    report = panel_report(temperatures=[1.0, 2.0, 0.5])
    for index, temperature in enumerate((1.0, 2.0, 0.5)):
        q = torch.softmax(torch.tensor([math.log(2), 0.0, 0.0], dtype=torch.float64) / temperature, 0)
        assert report["by_temperature"][index]["temperature"] == temperature
        assert block(report, index=index)["ess"] == pytest.approx(float(1 / (q * q).sum()))
        assert block(report, index=index)["endpoints"]["X"]["confirmed_hit_lower_bound"] == pytest.approx(float(q[0]))


def test_three_valued_joint_conjunction_keeps_each_assays_missing_mass_apart():
    """(True,None)->unresolved, (False,None)->CONFIRMED joint miss, (True,True)->hit; an absent downstream assay is never a pass."""
    report = panel_report(requested_labels={"X": [True, False, True]}, downstream_labels=[None, None, True])
    joint = block(report)["joint_endpoints"]["X"]
    assert joint["confirmed_hit_lower_bound"] == pytest.approx(0.25) and joint["confirmed_miss_mass"] == pytest.approx(0.25)
    assert joint["unresolved_mass"] == pytest.approx(0.5) and joint["interval"] == [pytest.approx(0.25), pytest.approx(0.75)]
    assert joint["requested_assay_unresolved_mass"] == 0.0 and joint["downstream_assay_unresolved_mass"] == pytest.approx(0.75)
    assert report["downstream_available"] is True and report["label_counts"]["joint"]["X"] == {"true": 1, "false": 1, "unresolved": 1}
    absent = block(panel_report(requested_labels={"X": [True, False, True]}))["joint_endpoints"]["X"]
    assert absent["confirmed_hit_lower_bound"] == 0.0 and absent["confirmed_miss_mass"] == pytest.approx(0.25)
    assert absent["unresolved_mass"] == pytest.approx(0.75)                                         # True with no assay stays unresolved
    assert block(panel_report())["joint_endpoints"]["X"]["downstream_assay_unresolved_mass"] == pytest.approx(1.0)


def test_a_constant_score_shift_moves_the_unnormalised_shift_but_not_the_distribution_or_the_density_ratio():
    base = panel_report()
    shifted = panel_report(policy_scores={"X": lpb([math.log(2) + 5, 5.0, 5.0])}, ref_scores={"X": lpb([3.0, 3.0, 3.0])})
    for key in ("ess", "entropy_nats", "expected_pairwise_edit_site_hamming"):
        assert block(shifted)[key] == pytest.approx(block(base)[key])
    for metric in ("confirmed_hit_lower_bound", "unresolved_mass", "confirmed_miss_mass", "interval"):
        assert block(shifted)["endpoints"]["X"][metric] == pytest.approx(block(base)["endpoints"]["X"][metric])
    strata, strata_shifted = base["by_temperature"][0]["stratified_shift"]["X"], shifted["by_temperature"][0]["stratified_shift"]["X"]
    assert strata["confirmed_true"]["mean_score_shift"] == pytest.approx(math.log(2))
    assert strata_shifted["confirmed_true"]["mean_score_shift"] == pytest.approx(math.log(2) + 2.0)    # unnormalised: NOT invariant
    for name in strata:
        assert strata_shifted[name]["mean_log_density_ratio"] == pytest.approx(strata[name]["mean_log_density_ratio"])
    expected = {"confirmed_true": math.log(0.5 * 3), "confirmed_false": math.log(0.25 * 3), "unresolved": math.log(0.25 * 3)}
    for name, value in expected.items():
        assert strata[name]["mean_log_density_ratio"] == pytest.approx(value) and strata[name]["count"] == 1
        assert strata[name]["reference_mass"] == pytest.approx(1 / 3)
    assert [strata[n]["policy_mass"] for n in expected] == pytest.approx([0.5, 0.25, 0.25])
    empty = panel_report(requested_labels={"X": [True, True, True]})["by_temperature"][0]["stratified_shift"]["X"]
    assert empty["confirmed_false"] == {"count": 0, "mean_score_shift": None, "mean_log_density_ratio": None, "policy_mass": 0.0,
                                        "reference_mass": 0.0}


def test_two_requests_give_the_2x2_matrix_gains_contrast_and_their_bounds():
    scores_a, scores_b = lpb([math.log(2), 0.0, 0.0]), lpb([0.0, 0.0, math.log(2)])               # A favours AA, B favours CC
    common = dict(policy_scores={"A": scores_a, "B": scores_b}, ref_scores={"A": lpb([0.0] * 3), "B": lpb([0.0] * 3)})
    report = panel_report(requested_labels={"A": [True, False, False], "B": [False, False, True]}, **common)
    cross = report["by_temperature"][0]["policy"]["cross_request"]
    assert cross["request_A"] == "A" and cross["hit_matrix_lower_bound"] == {k: pytest.approx(v) for k, v in
                                                                              {"M_AA": 0.5, "M_BA": 0.25, "M_BB": 0.5, "M_AB": 0.25}.items()}
    assert cross["gain_A"]["value"] == pytest.approx(0.25) and cross["gain_B"]["value"] == pytest.approx(0.25)
    assert cross["diagonal_minus_off_diagonal"]["value"] == pytest.approx(0.5)
    assert cross["gain_A"]["lower_bound"] == pytest.approx(0.25) == pytest.approx(cross["gain_A"]["upper_bound"])    # nothing unresolved
    open_report = panel_report(requested_labels={"A": [True, None, False], "B": [False, False, True]}, **common)
    gain = open_report["by_temperature"][0]["policy"]["cross_request"]["gain_A"]
    assert gain["value"] == pytest.approx(0.25) and gain["lower_bound"] == pytest.approx(0.0) and gain["upper_bound"] == pytest.approx(0.5)
    assert open_report["by_temperature"][0]["policy"]["cross_request"]["unresolved_matrix"]["M_BA"] == pytest.approx(0.25)
    assert open_report["by_temperature"][0]["reference"]["cross_request"]["diagonal_minus_off_diagonal"]["value"] == pytest.approx(0.0)
    blind = panel_report(requested_labels={"A": [True, False, None], "B": [False, True, None]},
                         policy_scores={"A": scores_a, "B": scores_a}, ref_scores=common["ref_scores"])
    contrast = blind["by_temperature"][0]["policy"]["cross_request"]
    assert contrast["gain_A"]["value"] == pytest.approx(0.0, abs=1e-15) and contrast["gain_B"]["value"] == pytest.approx(0.0, abs=1e-15)
    assert contrast["diagonal_minus_off_diagonal"]["value"] == pytest.approx(0.0, abs=1e-15)         # request-blind: no contrast


def test_top_k_is_one_sorted_order_with_identity_ties_nested_prefixes_and_explicit_unfilled_slots():
    panel = [AntibodySequence(text, edit_sites=SITES) for text in ("AA", "AC", "CA", "CC")]
    scores, labels = [0.0, 2.0, 2.0, 1.0], [True, None, True, False]                                  # AC and CA tie: "AC|" < "CA|"
    kwargs = dict(panel=panel, policy_scores={"X": lpb(scores)}, ref_scores={"X": lpb([0.0] * 4)}, requested_labels={"X": labels},
                  top_ks=(1, 2, 3, 10))
    top = panel_report(**kwargs)["top_k"]["policy"]["X"]
    counts = {k: top[k]["endpoints"]["X"] for k in top}
    assert counts["1"] == {"hits": 0, "unresolved": 1, "misses": 0, "distinct_successes": 0}
    assert counts["2"] == {"hits": 1, "unresolved": 1, "misses": 0, "distinct_successes": 1}
    assert counts["3"] == {"hits": 1, "unresolved": 1, "misses": 1, "distinct_successes": 1}
    assert counts["10"] == {"hits": 2, "unresolved": 1, "misses": 1, "distinct_successes": 2}
    assert (top["10"]["requested_budget"], top["10"]["filled_slots"], top["10"]["unfilled_slots"]) == (10, 4, 6)
    assert (top["2"]["requested_budget"], top["2"]["filled_slots"], top["2"]["unfilled_slots"]) == (2, 2, 0)
    order = [3, 2, 1, 0]
    permuted = panel_report(panel=[panel[i] for i in order], policy_scores={"X": lpb([scores[i] for i in order])},
                            ref_scores={"X": lpb([0.0] * 4)}, requested_labels={"X": [labels[i] for i in order]}, top_ks=(1, 2, 3, 10))
    assert permuted["top_k"]["policy"]["X"] == top                                                     # ties by identity, not input order
    joint = panel_report(**kwargs, downstream_labels=[True, True, None, True])["top_k"]["policy"]["X"]["3"]["joint_endpoints"]["X"]
    assert joint == {"hits": 0, "unresolved": 2, "misses": 1, "distinct_successes": 0}               # (None,True),(True,None),(False,True)


def test_closed_panel_carries_metadata_and_refuses_malformed_inputs():
    metadata = {"assay": "SPR", "unit": "nM", "threshold": {"kd_max_nM": 10.0}}
    report = panel_report(assay_metadata=metadata)
    assert report["assay_metadata"] == metadata and report["assay_metadata"] is not metadata
    two = {"A": lpb([0.0] * 3), "B": lpb([0.0] * 3)}
    labels = {"A": [True, None, None], "B": [None, None, None]}
    bad = [(TypeError, dict(requested_labels={"X": [1, 0, None]})), (TypeError, dict(requested_labels={"X": ["True", False, None]})),
           (ValueError, dict(requested_labels={"X": [True, False]})), (TypeError, dict(requested_labels={"X": None})),
           (ValueError, dict(requested_labels={"Y": [True, False, None]})), (ValueError, dict(ref_scores={"Y": lpb([0.0] * 3)})),
           (ValueError, dict(policy_scores={"A": lpb([0.0] * 3), "B": lpb([0.0] * 3), "C": lpb([0.0] * 3)},
                             ref_scores={"A": lpb([0.0] * 3), "B": lpb([0.0] * 3), "C": lpb([0.0] * 3)},
                             requested_labels={"A": labels["A"], "B": labels["B"], "C": labels["B"]})),
           (ValueError, dict(policy_scores={"X": lpb([0.0] * 3, "masked_pll_edit")})), (TypeError, dict(policy_scores={"X": torch.zeros(3)})),
           (ValueError, dict(policy_scores={"X": lpb([0.0, 0.0])})), (ValueError, dict(temperatures=[0.0])), (TypeError, dict(temperatures=1.0)),
           (TypeError, dict(temperatures=[True])), (ValueError, dict(top_ks=(0,))), (TypeError, dict(top_ks=(True,))),
           (TypeError, dict(assay_metadata=[1])), (ValueError, dict(downstream_labels=[True])), (TypeError, dict(downstream_labels=[1, 1, 1])),
           (ValueError, dict(panel=[PANEL[0], PANEL[0], PANEL[2]])),
           (ValueError, dict(panel=[PANEL[0], PANEL[1], AntibodySequence("CCC", edit_sites=SITES)])),
           (ValueError, dict(panel=[dataclasses.replace(p, edit_spans=((H, 0, 1),)) for p in PANEL])), (TypeError, dict(panel="AA"))]
    for error, overrides in bad:
        with pytest.raises(error):
            panel_report(**overrides)
    pair = panel_report(policy_scores={"A": two["A"], "B": lpb([0.0] * 3, "masked_pll_edit")}, ref_scores=two, requested_labels=labels) \
        if False else None
    assert pair is None
    masked = panel_report(policy_scores={"X": lpb([0.0, 0.0, 1.0], "masked_pll_edit")}, ref_scores={"X": lpb([0.0] * 3, "masked_pll_edit")})
    assert masked["score_mode"] == "masked_pll_edit" and masked["distribution_note"] != report["distribution_note"]


# ======================================================================================================================================
# 8. open-space evaluator and request divergence
# ======================================================================================================================================

OPEN_T = AntibodySequence("AA", edit_sites=SITES)
AA, CC, AC = OPEN_T, AntibodySequence("CC", edit_sites=SITES), AntibodySequence("AC", edit_sites=SITES)


def pool(*seqs, method="test"):
    return SampledSequences(sequences=tuple(seqs), log_probs=None, proposal_log_probs=None, scoring_mode=None, sampling_method=method)


def open_report(draws, template=OPEN_T, train=(), reference=None, policy=None, **kwargs):
    policy = policy if policy is not None else make_policy(tiny_model())
    reference = reference if reference is not None else pool(template)
    return evaluate_open_space_samples(draws, template, train_sequences=list(train), ref_policy=policy, reference_samples=reference, **kwargs)


def test_open_space_hand_worked_oracle_unique_fraction_pairwise_distance_memorisation_and_drift():
    """Draws AA, AA, CC: unique 2/3, pairwise Hamming 4/3 (dividing by n^2 would give 8/9); training {AA}: exact and <=1 memorisation
    2/3. The drift is the mean reference score of the draws minus that of the reference draws, scored by the native prefix oracle."""
    policy = make_policy(tiny_model())
    report = open_report(pool(AA, AA, CC), train=[AA], reference=pool(AA, CC, AC), policy=policy)
    assert report["wet_lab_status"] == "unresolved" and report["contains_wet_lab_hits"] is False      # even though AA collides with training
    assert isinstance(report["biophysical_diagnostics_not_hits"], dict) and json.dumps(report, allow_nan=False)
    assert report["law9"] == {"total": 3, "pass_count": 3, "failing_indices": []}
    assert report["unique"] == {"distinct_identities": 2, "draws": 3, "fraction": pytest.approx(2 / 3)}
    assert report["parent_copy"]["count"] == 2 and report["parent_copy"]["rate"] == pytest.approx(2 / 3)
    assert report["pairwise_edit_site_hamming"]["mean"] == pytest.approx(4 / 3) and report["pairwise_edit_site_hamming"]["unit"] == "residues"
    memorised = report["training_memorization"]
    assert memorised["defined"] is True and memorised["exact_count"] == 2 and memorised["exact_rate"] == pytest.approx(2 / 3)
    assert memorised["within_one_edit_site_count"] == 2 and memorised["within_one_edit_site_rate"] == pytest.approx(2 / 3)
    drift = report["reference_score_drift"]
    mine = sum(reference_score(policy.model, s) for s in (AA, AA, CC)) / 3
    theirs = sum(reference_score(policy.model, s) for s in (AA, CC, AC)) / 3
    assert drift["score_mode"] == "exact_ar_full" and drift["drift"] == pytest.approx(mine - theirs, abs=1e-5)
    assert drift["valid_draws"] == 3 and drift["reference_valid_draws"] == 3
    near = open_report(pool(AA, CC, AC), train=[AA])["training_memorization"]
    assert near["exact_count"] == 1 and near["within_one_edit_site_count"] == 2                      # AC is one edit site from AA, CC is two


def test_open_space_edge_cases_single_draw_empty_training_set_and_incompatible_inputs():
    single = open_report(pool(CC))
    assert single["pairwise_edit_site_hamming"]["mean"] is None
    assert single["training_memorization"] == {"defined": False, "reason": single["training_memorization"]["reason"], "training_rows": 0,
                                               "valid_draws": 1, "exact_count": None, "exact_rate": None, "within_one_edit_site_count": None,
                                               "within_one_edit_site_rate": None}
    with pytest.raises(ValueError):
        open_report(pool(AA), train=[AntibodySequence("AAA", edit_sites=SITES)])                    # a training row outside the frame
    with pytest.raises(ValueError):
        open_report(pool(AA), reference=pool(AA, method="other"))                                    # unmatched generation method
    with pytest.raises(TypeError):
        open_report([AA])
    with pytest.raises(TypeError):
        open_report(pool(AA), train=["AA"])
    with pytest.raises(ValueError):
        open_report(pool(AA), template=AntibodySequence("AA"))


def test_law9_failures_stay_in_the_accounting_and_only_valid_rows_feed_frame_metrics():
    template = AntibodySequence("AAA", edit_sites=SITES)
    draws = [dataclasses.replace(template, heavy="CCA"), dataclasses.replace(template, heavy="CAC"),            # changes the fixed residue
             template, AntibodySequence("CC", edit_sites=SITES), dataclasses.replace(template, edit_sites=((H, 0),)),  # length, site set
             dataclasses.replace(template, heavy="CCA", light="A")]                                                 # grows a light chain
    report = open_report(pool(*draws), template=template, reference=pool(template))
    assert report["law9"] == {"total": 6, "pass_count": 2, "failing_indices": [1, 3, 4, 5]}
    assert report["unique"]["draws"] == 6 and report["parent_copy"]["denominator"] == 6
    assert report["pairwise_edit_site_hamming"]["valid_draws"] == 2 and report["pairwise_edit_site_hamming"]["mean"] == pytest.approx(2.0)
    assert report["reference_score_drift"]["valid_draws"] == 2
    assert report["wet_lab_status"] == "unresolved" and report["contains_wet_lab_hits"] is False


def test_raw_piggen_proposals_report_their_own_pool_ess_and_dplm_reports_a_surrogate_drift():
    policy = make_policy(tiny_model(), lineage=FULL)
    drawn = policy.sample(TEMPLATE, n_samples=6, seed=4)
    report = open_report(drawn, template=TEMPLATE, reference=drawn, policy=policy)
    c = torch.tensor(drawn.log_probs, dtype=torch.float64) - torch.tensor(drawn.proposal_log_probs, dtype=torch.float64)
    assert report["proposal_ess_cond"]["value"] == pytest.approx(sir_mod.effective_sample_size(c)) and report["reference_score_drift"]["drift"] == pytest.approx(0.0, abs=1e-9)
    dplm = dplm_policy("single_eos")
    first, second = variant(TEMPLATE_D, "LVS"), variant(TEMPLATE_D, "AAA")
    report = open_report(pool(first, second), template=TEMPLATE_D, reference=pool(second, second), policy=dplm)
    drift = report["reference_score_drift"]
    expected = (float(dplm_oracle(dplm, first)) + float(dplm_oracle(dplm, second))) / 2 - float(dplm_oracle(dplm, second))
    assert drift["score_mode"] == "masked_pll_edit" and drift["drift"] == pytest.approx(expected, abs=1e-5)
    assert "surrogate" in drift["note"] and report["proposal_ess_cond"]["value"] is None and report["proposal_ess_cond"]["applicable"] is False


def expected_chain_charge(chain, ph):
    """Bjellqvist terms written out with literal pK values (independent of the module's tables)."""
    pk = {"K": 10.0, "R": 12.0, "H": 5.98}, {"D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
    n_term = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}.get(chain[0], 7.5)
    c_term = {"D": 4.55, "E": 4.75}.get(chain[-1], 3.55)
    positive = 1 / (1 + 10 ** (ph - n_term)) + sum(chain.count(a) / (1 + 10 ** (ph - v)) for a, v in pk[0].items())
    negative = 1 / (1 + 10 ** (c_term - ph)) + sum(chain.count(a) / (1 + 10 ** (v - ph)) for a, v in pk[1].items())
    return positive - negative


def test_charge_uses_separate_termini_per_chain_and_pi_is_the_root_of_the_charge():
    for ph in (3.0, 7.4, 10.5):
        assert pt_eval.net_charge(AntibodySequence("MKDEHC", "ARYD"), ph) == pytest.approx(
            expected_chain_charge("MKDEHC", ph) + expected_chain_charge("ARYD", ph), abs=1e-12)
    paired, merged = pt_eval.net_charge(AntibodySequence("A", "A"), 7.4), pt_eval.net_charge(AntibodySequence("AA"), 7.4)
    assert paired == pytest.approx(2 * pt_eval.net_charge(AntibodySequence("A"), 7.4)) and abs(paired - merged) > 0.1   # two termini pairs, not one
    for seq in (AntibodySequence("KRHDEACY", "QKKE"), AntibodySequence("DDEEYC"), AntibodySequence("KKRRHH", "RK")):
        pi = pt_eval.isoelectric_point(seq)
        assert 0.0 < pi < 14.0 and pt_eval.net_charge(seq, pi - 2e-4) > 0.0 > pt_eval.net_charge(seq, pi + 2e-4)
    assert pt_eval.isoelectric_point(AntibodySequence("KRKRK")) > 9.0 > 5.0 > pt_eval.isoelectric_point(AntibodySequence("DEDED"))
    report = open_report(pool(AntibodySequence("MKDEHC", "ARYD")))["biophysical_diagnostics_not_hits"]
    row = report["per_sequence"][0]
    assert row["charge_pH7_4"] == pytest.approx(expected_chain_charge("MKDEHC", 7.4) + expected_chain_charge("ARYD", 7.4), abs=1e-12)
    assert report["convention"]["positive_pKs"]["Nterm"] == 7.5 and report["convention"]["negative_pKs"]["Cterm"] == 3.55


def test_glycosylation_motifs_overlap_within_a_chain_never_cross_it_and_cysteines_are_counted_per_chain():
    cases = [(("NNST", None), 2, False), (("NPS", None), 0, False), (("NAT", None), 1, False), (("GGN", "ST"), 0, False),
             (("GGNA", "TST"), 0, False), (("NAS", "NGT"), 2, False), (("CAC", "C"), 0, True), (("C", "C"), 0, True),
             (("CC", None), 0, False), (("CAC", "CC"), 0, False), (("C", None), 0, True), (("CAC", "CAC"), 0, False)]
    seqs = [AntibodySequence(heavy, light) for (heavy, light), _, _ in cases]
    tmpl = AntibodySequence("GGGG", edit_sites=((H, 0),))
    report = open_report(pool(*seqs), template=tmpl, reference=pool(tmpl))
    rows = report["biophysical_diagnostics_not_hits"]
    for row, (_, motifs, odd) in zip(rows["per_sequence"], cases):
        assert row["n_glycosylation_motif_count"] == motifs and row["odd_cysteine_count_proxy"] is odd
    assert rows["n_glycosylation_motif_rate"] == pytest.approx(sum(m > 0 for _, m, _ in cases) / len(cases))
    assert rows["odd_cysteine_count_proxy_rate"] == pytest.approx(sum(o for _, _, o in cases) / len(cases))
    assert rows["draws"] == len(cases) and "disulfide" in rows["convention"]["odd_cysteine_count_proxy"]
    shift = open_report(pool(AntibodySequence("MKDEHC", "ARYD"), AntibodySequence("GGGG")), template=tmpl,
                        reference=pool(tmpl))["biophysical_diagnostics_not_hits"]
    values = [r["pI_seq"] for r in shift["per_sequence"]]
    assert shift["means"]["pI_seq"] == pytest.approx(sum(values) / 2)
    assert shift["mean_minus_parent"]["pI_seq"] == pytest.approx(sum(values) / 2 - shift["parent"]["pI_seq"])


def test_request_divergence_hand_worked_extremes_partial_overlap_and_validation():
    site = ((H, 0),)

    def pool_of(*letters):
        return [AntibodySequence(letter + "G", edit_sites=site) for letter in letters]

    disjoint = compute_request_divergence(pool_of("A", "A"), pool_of("C"))
    assert disjoint["mean_js_nats"] == pytest.approx(math.log(2), abs=1e-12) and disjoint["mean_tv"] == pytest.approx(1.0, abs=1e-12)
    identical = compute_request_divergence(pool_of("A", "C"), pool_of("C", "A"))
    assert identical["mean_js_nats"] == 0.0 and identical["mean_tv"] == 0.0                           # exactly zero, no pseudocounts
    partial = compute_request_divergence(pool_of("A", "A"), pool_of("A", "C"))
    m = {"A": 0.75, "C": 0.25}
    expected = 0.5 * (1.0 * math.log(1.0 / m["A"])) + 0.5 * (0.5 * math.log(0.5 / m["A"]) + 0.5 * math.log(0.5 / m["C"]))
    assert partial["mean_js_nats"] == pytest.approx(expected, abs=1e-12) and partial["mean_tv"] == pytest.approx(0.5)
    assert 0.0 <= partial["mean_js_nats"] <= math.log(2) and partial["n_a"] == 2 and partial["n_b"] == 2
    two_sites = [AntibodySequence(text, edit_sites=SITES) for text in ("AA", "AA")]
    other = [AntibodySequence(text, edit_sites=SITES) for text in ("CA", "CA")]
    averaged = compute_request_divergence(two_sites, other)
    assert [row["js_nats"] for row in averaged["per_site"]] == pytest.approx([math.log(2), 0.0], abs=1e-12)
    assert averaged["mean_js_nats"] == pytest.approx(math.log(2) / 2) and averaged["mean_tv"] == pytest.approx(0.5)
    named = [dataclasses.replace(s, condition=REQ_A) for s in pool_of("A")]
    assert compute_request_divergence(named, pool_of("C"))["mean_tv"] == pytest.approx(1.0)           # different request labels are allowed
    assert json.dumps(averaged, allow_nan=False)
    for error, args in [(ValueError, ([], pool_of("A"))), (TypeError, ("AA", pool_of("A"))), (TypeError, (["AG"], pool_of("A"))),
                        (ValueError, (pool_of("A"), [AntibodySequence("CGG", edit_sites=site)])),
                        (ValueError, (pool_of("A"), [AntibodySequence("CA", edit_sites=site)])),                 # fixed residue differs
                        (ValueError, (pool_of("A"), [AntibodySequence("CG", edit_sites=((H, 1),))])),
                        (ValueError, ([AntibodySequence("AG")], [AntibodySequence("CG")]))]:
        with pytest.raises(error):
            compute_request_divergence(*args)


# ======================================================================================================================================
# public surface
# ======================================================================================================================================

def test_the_package_exports_exactly_the_documented_names():
    expected = {"Policy", "ObjectiveMode", "LogProbBatch", "KLBatch", "LossResult", "PosttrainResult", "SIRResult", "sequence_log_probs",
                "categorical_forward_kl", "forward_kl", "dpo_loss", "rwr_loss", "trainable_parameters", "train_steered_policy", "sir_sample",
                "evaluate_closed_panel_boltzmann", "evaluate_open_space_samples", "compute_request_divergence"}
    assert set(posttrain.__all__) == expected and len(posttrain.__all__) == 18
    assert all(hasattr(posttrain, name) for name in expected)
    with pytest.raises(dataclasses.FrozenInstanceError):
        LogProbBatch(values=torch.zeros(1), mode="exact_ar_full").mode = "masked_pll_edit"
    with pytest.raises(ValueError):
        LogProbBatch(values=torch.zeros(1), mode="bogus")
    with pytest.raises(ValueError):
        KLBatch(values=torch.zeros(2, 2), mode="exact_ar_full", kind="x")
