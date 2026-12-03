"""CUT-09: ``DPLMPolicy`` scoring is validated before it runs, restores what it touched, places its tensors, and can chunk.

Each fault was reproduced on the pre-fix code first: ``max_positions=True`` / ``False`` / ``0`` / ``-1`` / ``1.5`` / ``"20"`` / ``65`` all
constructed a policy; scoring left every submodule in the root's mode; ``[valid, unenrolled]`` ran a forward on the first candidate before
refusing the second; an unconditioned policy raised a ``ValueError`` where the contract says ``UnsupportedCapability``.
"""
from __future__ import annotations

import dataclasses
import math

import numpy as np
import pytest
import torch

from smallAntibodyGen.eval_harness import EligibleFrame, AuditRequest, run_base_audit, verify_audit
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition, ConditionSpec
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import AntibodySequence, UnsupportedCapability
from smallAntibodyGen.policies import dplm as policy_module
from smallAntibodyGen.policies.dplm import DPLMPolicy

from test_dplm_policy import conditioned, randomise_tables
from test_policies_dplm import A, B, SEQUENCES, SPEC, policy, with_request

H, L = serial.HEAVY, serial.LIGHT
UNENROLLED = Condition(family="affinity", bin="high", assay="not-enrolled")


def counting(pol):
    """Count every forward the model is asked to run (the FIRST statement records it, before it can raise)."""
    calls = []
    real = pol.model.logits_native_ids

    def spy(tokens, **kwargs):
        calls.append(tuple(tokens.shape))
        return real(tokens, **kwargs)

    pol.model.logits_native_ids = spy
    return calls


# -- fault 1: max_positions ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, 65, 10 ** 6, "20", 20.0, None.__class__, [20], np.float64(20)],
                         ids=lambda value: repr(value)[:24])
def test_a_max_positions_that_is_not_a_positive_integer_within_the_encoder_is_refused(bad):
    model = policy().model                                                       # the encoder has 64 positions
    with pytest.raises(ValueError, match="max_positions"):
        DPLMPolicy(model, max_positions=bad)


def test_max_positions_may_only_tighten_the_encoders_budget_and_numpy_integers_are_integers():
    model = policy().model
    assert DPLMPolicy(model).max_positions == 64 == DPLMPolicy(model, max_positions=64).max_positions
    assert DPLMPolicy(model, max_positions=np.int64(20)).max_positions == 20 and isinstance(DPLMPolicy(model, max_positions=np.int64(20)).max_positions, int)
    assert DPLMPolicy(model, max_positions=1).max_positions == 1


# -- fault 2: scoring restores every module's own train/eval flag ---------------------------------------------------------------------------

def flags(model):
    return {name: module.training for name, module in model.named_modules()}


@pytest.mark.parametrize("root_trains", [True, False], ids=["train_root_eval_child", "eval_root_train_child"])
def test_scoring_restores_every_submodules_own_mode_not_the_roots(root_trains):
    pol = policy()
    model = pol.model
    model.train(root_trains)
    child = next(module for name, module in model.named_modules() if name.endswith("layer.0"))
    child.train(not root_trains)                                                  # a child that disagrees with its root
    before = flags(model)
    assert len(set(before.values())) == 2                                          # the fixture really is mixed
    pol.score_sequences([SEQUENCES[0], SEQUENCES[2]])
    assert flags(model) == before


def test_scoring_scores_in_eval_mode_and_restores_the_modes_even_when_it_fails_midway():
    pol = policy()
    pol.model.train()
    next(module for name, module in pol.model.named_modules() if name.endswith("layer.0")).eval()      # a MIXED fixture
    seen = []
    real = pol.model.logits_native_ids

    def spy(tokens, **kwargs):
        seen.append(pol.model.training)
        raise RuntimeError("the device fell over")

    pol.model.logits_native_ids = spy
    before = flags(pol.model)
    with pytest.raises(RuntimeError, match="fell over"):
        pol.score_sequences([SEQUENCES[0]])
    assert seen == [False] and flags(pol.model) == before                          # eval DURING the forward, restored AFTER the failure
    pol.model.logits_native_ids = real


# -- fault 3: every candidate is validated before any forward ---------------------------------------------------------------------------------

BAD_SECOND = {
    "unenrolled_condition": lambda: with_request(SEQUENCES[1], UNENROLLED),
    "over_the_position_budget": lambda: AntibodySequence("A" * 80, "C" * 10, edit_sites=((H, 3),)),
    "no_edit_site": lambda: AntibodySequence("QVQLVESGGG", "DIQMTQSPSS"),
    "edit_spans_unsupported": lambda: AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_spans=((H, 1, 3),), edit_sites=((H, 3),)),
}


@pytest.mark.parametrize("name", sorted(BAD_SECOND))
def test_a_batch_with_one_bad_candidate_is_refused_before_a_single_forward(name):
    pol = policy()
    calls = counting(pol)
    good, bad = with_request(SEQUENCES[0], A), BAD_SECOND[name]()                   # built OUTSIDE the raises block: a bad constructor must not pass for a bad score
    with pytest.raises((ValueError, UnsupportedCapability)):
        pol.score_sequences([good, bad])
    assert calls == []                                                             # the valid first candidate was NOT run
    assert pol.score_sequences([good]).calls == 1 and len(calls) == 1              # control: the valid candidate alone does run


def test_a_batch_that_asks_an_unconditioned_policy_for_a_request_is_refused_before_a_forward():
    pol = DPLMPolicy(conditioned(None, seed=1))
    calls = counting(pol)
    with pytest.raises(UnsupportedCapability, match="unconditioned"):
        pol.score_sequences([SEQUENCES[0], with_request(SEQUENCES[1], A)])
    assert calls == [] and pol.score_sequences([SEQUENCES[0]]).calls == 1


def test_the_unconditioned_refusal_is_the_contracts_unsupported_capability_and_still_a_not_implemented_error():
    pol = DPLMPolicy(conditioned(None, seed=1))
    with pytest.raises(UnsupportedCapability) as caught:
        pol.score_sequences([with_request(SEQUENCES[0], A)])
    assert isinstance(caught.value, NotImplementedError)


# -- fault 4: placement of the index tensors, and the canonical ids from the model's own buffer ------------------------------------------------

def test_the_gather_creates_every_index_tensor_on_the_logits_device_and_matches_the_plain_formula():
    """Spied on the ``meta`` device (it exists everywhere): a CPU ``arange`` / ``tensor`` against non-CPU logits is silently allowed by
    torch, which is exactly why it goes unnoticed (a hidden host-to-device copy) and why the placement has to be asserted."""
    created = []
    real_arange, real_as_tensor = torch.arange, torch.as_tensor

    def arange(*args, **kwargs):
        created.append(("arange", kwargs.get("device")))
        return real_arange(*args, **kwargs)

    def as_tensor(*args, **kwargs):
        created.append(("as_tensor", kwargs.get("device")))
        return real_as_tensor(*args, **kwargs)

    meta = torch.device("meta")
    logits, canonical = torch.zeros(3, 7, dplm.DPLM_VOCAB_SIZE, device=meta), torch.tensor(dplm.DPLM_CANONICAL_IDS, device=meta)
    monkey = pytest.MonkeyPatch()
    monkey.setattr(torch, "arange", arange)
    monkey.setattr(torch, "as_tensor", as_tensor)
    try:
        out = policy_module._site_log_probs(logits, [1, 4, 6], [0, 3, 19], canonical)
    finally:
        monkey.undo()
    assert out.device == meta and out.shape == (3,)
    assert created and all(device == meta for _, device in created), created


def test_the_gather_equals_the_plain_formula_on_real_logits():
    generator = torch.Generator().manual_seed(0)
    logits = torch.randn(4, 9, dplm.DPLM_VOCAB_SIZE, generator=generator)
    slots, targets = [1, 3, 5, 8], [0, 7, 19, 12]
    canonical = torch.tensor(dplm.DPLM_CANONICAL_IDS)
    want = [float(torch.log_softmax(logits[i, s][list(dplm.DPLM_CANONICAL_IDS)].float(), dim=-1)[t]) for i, (s, t) in enumerate(zip(slots, targets))]
    assert policy_module._site_log_probs(logits, slots, targets, canonical).tolist() == pytest.approx(want, abs=1e-6)


def test_the_policy_indexes_the_canonical_residues_through_the_models_own_device_buffer(monkeypatch):
    """The values are identical to a fresh CPU tensor, so only identity can tell: the buffer lives on the model's device and is
    built once, not rebuilt (and copied across) on every call."""
    pol, seen = policy(), []
    real = policy_module._site_log_probs
    monkeypatch.setattr(policy_module, "_site_log_probs", lambda logits, slots, targets, canonical: (seen.append(canonical), real(logits, slots, targets, canonical))[1])
    pol.score_sequences([with_request(SEQUENCES[0], A)])
    assert seen and all(canonical is pol.model._canonical_native for canonical in seen)


# -- chunking ---------------------------------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("bad", [True, 0, -1, 1.5, "2", np.float64(2)], ids=lambda value: repr(value))
def test_a_score_batch_size_that_is_not_a_positive_integer_is_refused(bad):
    with pytest.raises(ValueError, match="score_batch_size"):
        DPLMPolicy(policy().model, score_batch_size=bad)


@pytest.mark.parametrize("size,forwards", [(None, 1), (3, 1), (2, 2), (1, 3)])
def test_chunking_runs_ceil_k_over_size_forwards_per_candidate_and_changes_no_score(size, forwards):
    pol = policy()
    reference = pol.score_sequences([with_request(SEQUENCES[2], A)]).values[0]      # three edit sites
    chunked = DPLMPolicy(pol.model, score_batch_size=size)
    calls = counting(chunked)
    score = chunked.score_sequences([with_request(SEQUENCES[2], A)]).values[0]
    assert len(calls) == forwards and sum(shape[0] for shape in calls) == 3         # every site scored once, none twice
    assert score == pytest.approx(reference, abs=1e-5)


# -- the real policy, end to end, through the public base audit ----------------------------------------------------------------------------------

FRAME = {"a": AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2))),
         "b": AntibodySequence("QVQLQESGPGLVKPSE", "EIVLTQSPG", edit_sites=((H, 5),)),
         "c": AntibodySequence("EVQLVESGGGLVQ", None, edit_sites=((H, 4), (H, 6))),
         "d": AntibodySequence("QVQLVQSGAEVK", "DIQMTQSPSS", edit_sites=((H, 2), (L, 3)))}
DEVICES = ["cpu", pytest.param("mps", marks=pytest.mark.skipif(not torch.backends.mps.is_available(), reason="no MPS on this machine"))]


def first_two_by_score(scores, draws):
    ranked = sorted(scores, key=lambda identity: (-scores[identity], identity))
    return [ranked[i % len(ranked)] for i in range(len(draws))]


@pytest.mark.parametrize("device", DEVICES)
def test_the_real_unmodified_dplm_policy_runs_the_whole_base_audit(device, tmp_path):
    source = policy(seed=1)
    checkpoint = tmp_path / "dplm.pt"
    source.save_checkpoint(checkpoint)
    receiver = DPLMPolicy(conditioned(SPEC, seed=1))                                # fresh weights: the audit must load the checkpoint itself
    receiver.model.to(device)
    tables = {"kd_tA": {i: (True, True) for i in FRAME}, "kd_tB": {i: (i != "d", True) for i in FRAME}}     # the shared downstream endpoint agrees
    requests = [AuditRequest("A", A, "kd_tA"), AuditRequest("B", B, "kd_tB")]
    result = run_base_audit(
        receiver, EligibleFrame.lock(FRAME), requests, scorer_call_budget=len(FRAME), slot_budget=3, draws=(0.1, 0.5, 0.9),
        selector=first_two_by_score, selector_spec={"name": "ranked", "version": "1"}, assay_loader=lambda column: tables[column],
        directory=tmp_path / "audit", checkpoint=checkpoint)
    assert verify_audit(tmp_path / "audit")["ok"] is True
    assert result["frozen"].manifest["policy"]["token_layout"] == receiver.token_layout
    assert result["frozen"].manifest["scoring_mode"] == "masked_pll" and result["frozen"].manifest["benchmark_grade"] is True
    scores = {request.name: receiver.score_sequences([dataclasses.replace(seq, condition=request.condition) for seq in FRAME.values()]).values
              for request in requests}
    assert all(math.isfinite(value) for values in scores.values() for value in values)
    assert scores["A"] != scores["B"]                                               # the two requests really reach the model differently


# -- the vocabulary is frozen when the model is built, and a failing eval() restores the modes --------------------------------------

def test_a_condition_spec_owns_its_vocabulary_as_tuples_so_a_caller_cannot_enrol_an_assay_after_the_model_exists():
    """Reproduced: ``ConditionSpec(assays=list)`` kept the caller's list; appending to it made ``encode`` accept an index the embedding
    does not have, and the first candidate's forward ran before the second raised ``IndexError``."""
    assays = ["tA", "tB"]
    spec = ConditionSpec(assays=assays)
    pol = DPLMPolicy(conditioned(spec, seed=1))
    randomise_tables(pol.model, std=0.4, seed=7)
    assays.append("tC")                                                              # enrolled AFTER the model's tables were sized
    assert spec.assays == ("tA", "tB") and isinstance(spec.assays, tuple) and isinstance(spec.families, tuple)
    calls = counting(pol)
    late = with_request(SEQUENCES[1], Condition(family="affinity", bin="high", assay="tC"))
    with pytest.raises(ValueError, match="not enrolled"):
        pol.score_sequences([with_request(SEQUENCES[0], A), late])
    assert calls == []                                                               # refused BEFORE any forward


def test_a_condition_spec_given_lists_for_every_collection_owns_tuples_of_the_same_order():
    families = list(ConditionSpec(assays=("tA",)).families)
    spec = ConditionSpec(assays=["tB", "tA"], families=families)
    families.reverse()                                                              # the caller reorders its own list afterwards
    assert spec.assays == ("tB", "tA") and isinstance(spec.assays, tuple)
    assert spec.families == tuple(reversed(families)) and isinstance(spec.families, tuple)


def test_a_failing_eval_call_still_restores_every_modules_mode():
    pol = policy()
    pol.model.train()
    child = next(module for name, module in pol.model.named_modules() if name.endswith("layer.0"))
    child.eval()
    before = {name: module.training for name, module in pol.model.named_modules()}

    def half_done():
        for module in pol.model.modules():
            module.training = False                                                   # changes the flags, THEN fails
        raise RuntimeError("eval failed half way")

    pol.model.eval = half_done
    with pytest.raises(RuntimeError, match="half way"):
        pol.score_sequences([with_request(SEQUENCES[0], A)])
    assert {name: module.training for name, module in pol.model.named_modules()} == before
