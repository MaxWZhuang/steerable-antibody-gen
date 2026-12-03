"""The real DPLM adapter behind the policy boundary: contract, independent oracle, budgets, declared gaps.

A tiny randomly initialised DPLM with hand-randomised condition tables. Nothing here says anything
about a pretrained model; it checks that the adapter does what its docstring says, through an
independent route (the public AbLang-id path) that shares no serialisation code with it.
"""
from __future__ import annotations

import dataclasses

import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition, ConditionSpec
from smallAntibodyGen.policies import (
    AntibodyPolicy, AntibodySequence, ModelLineage, ScoreDirection, ScoredSequences, ScoringMode, UnsupportedCapability,
)
from smallAntibodyGen.policies.base import digest
from smallAntibodyGen.policies.dplm import DPLMPolicy

from test_dplm_policy import conditioned, randomise_tables

H, L = serial.HEAVY, serial.LIGHT
SPEC = ConditionSpec(assays=("tA", "tB"))
A = Condition(family="affinity", bin="high", assay="tA")
B = Condition(family="affinity", bin="high", assay="tB")
SEQUENCES = [
    AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2))),
    AntibodySequence("QVQLQESGPGLVKPSE", "EIVLTQSPG", edit_sites=((H, 5),)),
    AntibodySequence("EVQLVESGGGLVQ", "", edit_sites=((H, 4), (H, 6), (H, 7))),         # heavy-only, three sites
    AntibodySequence("QVQLVQSGAEVK", None, edit_sites=((H, 2),)),                          # light=None: also heavy-only
]


def policy(seed=1, *, spec=SPEC):
    model = conditioned(spec, seed=seed)
    randomise_tables(model, std=0.4, seed=7)
    return DPLMPolicy(model)


def with_request(seq, condition):
    return dataclasses.replace(seq, condition=condition)


def independent_pll(model, seq, condition):
    """The sum over edit sites of log p(residue | that site masked), through the PUBLIC AbLang-id route."""
    construct = serial.Construct(seq.heavy, seq.light or "", seq.edit_sites, source="oracle", record_id="x")
    total = 0.0
    for site in construct.sites:
        view = serial.ablang_serialization(construct, masked_sites=(site,), order=(site,))
        indices = None if condition is None else torch.tensor([model.condition_spec.encode(condition)])
        with torch.no_grad():
            log_probs = model.canonical_log_probs(torch.tensor([view.tokens]), torch.tensor([view.query_slots]),
                                                  condition_indices=indices)
        total += float(log_probs[0, 0, view.targets[0]])
    return total


@pytest.mark.parametrize("request_condition", [A, B, None])
def test_the_native_score_equals_the_independent_public_route_for_paired_and_heavy_only_variable_length(request_condition):
    pol = policy()
    scored = pol.score_sequences([with_request(s, request_condition) for s in SEQUENCES])
    assert isinstance(scored, ScoredSequences) and len(scored.values) == 4 and scored.calls == 4
    assert scored.mode is ScoringMode.MASKED_PLL and scored.direction is ScoreDirection.HIGHER_IS_BETTER
    assert "log p(candidate residue" in scored.detail
    for seq, value in zip(SEQUENCES, scored.values):
        assert isinstance(value, float) and value < 0.0
        assert value == pytest.approx(independent_pll(pol.model, seq, request_condition), abs=1e-5)
    assert len({round(v, 6) for v in scored.values}) == 4                          # four different sequences, four different scores


def test_the_request_changes_the_score_only_through_the_models_decoded_condition():
    pol = policy()
    under_a = pol.score_sequences([with_request(s, A) for s in SEQUENCES]).values
    under_b = pol.score_sequences([with_request(s, B) for s in SEQUENCES]).values
    assert all(a != b for a, b in zip(under_a, under_b))
    with torch.no_grad():                                                           # zero tables: every request decodes to nothing
        for table in pol.model._tables():
            table.weight.zero_()
    zero_a = pol.score_sequences([with_request(s, A) for s in SEQUENCES]).values
    zero_b = pol.score_sequences([with_request(s, B) for s in SEQUENCES]).values
    none = pol.score_sequences(SEQUENCES).values
    assert zero_a == zero_b == none


def test_scores_are_deterministic_and_survive_a_real_save_and_a_fresh_reload(tmp_path):
    source = policy()
    path = tmp_path / "policy.pt"
    source.save_checkpoint(path)
    receiver = DPLMPolicy(conditioned(ConditionSpec(assays=("tB", "tA")), seed=1))      # same mapping, other input order
    assert receiver.state_sha256() != source.state_sha256()                                 # the zero tables differ
    receiver.load_checkpoint(path)
    assert receiver.state_sha256() == source.state_sha256()
    batch = [with_request(s, c) for s in SEQUENCES for c in (A, B)]
    assert source.score_sequences(batch).values == source.score_sequences(batch).values
    assert receiver.score_sequences(batch).values == source.score_sequences(batch).values   # exactly, not approximately


def test_a_vocabulary_mismatch_is_refused_before_any_copy_and_the_score_is_unchanged(tmp_path):
    source = policy()
    path = tmp_path / "policy.pt"
    source.save_checkpoint(path)
    wrong = DPLMPolicy(conditioned(ConditionSpec(assays=("tA", "tC")), seed=1))
    before = wrong.state_sha256()
    with pytest.raises(ValueError, match="Condition vocabulary mismatch"):
        wrong.load_checkpoint(path)
    assert wrong.state_sha256() == before


def test_a_request_the_policy_has_no_row_for_is_refused_and_no_forward_runs():
    pol = policy()
    calls = []
    real = pol.model.logits_native_ids
    pol.model.logits_native_ids = lambda *a, **k: calls.append(1) or real(*a, **k)
    with pytest.raises(ValueError, match="not enrolled"):
        pol.score_sequences([with_request(SEQUENCES[0], Condition(family="affinity", bin="high", assay="tC"))])
    assert calls == []
    unconditioned = DPLMPolicy(conditioned(None, seed=1))
    assert unconditioned.score_sequences([SEQUENCES[0]]).calls == 1                         # no request: fine
    with pytest.raises(UnsupportedCapability, match="unconditioned"):                       # the contract's exception, not a bare ValueError
        unconditioned.score_sequences([with_request(SEQUENCES[0], A)])
    assert unconditioned.capabilities.supports_conditions is False


def test_the_position_budget_is_the_encoders_and_equality_succeeds():
    pol = policy()
    limit = pol.model.config.max_position_embeddings
    assert pol.max_positions == limit == 64
    # paired: len(H) + len(L) + 5 serialised positions
    fits = AntibodySequence("A" * (limit - 5 - 10), "C" * 10, edit_sites=((H, 3),))
    over = AntibodySequence("A" * (limit - 5 - 10 + 1), "C" * 10, edit_sites=((H, 3),))
    assert pol.score_sequences([fits]).calls == 1
    with pytest.raises(ValueError, match="needs 65 positions, budget 64"):
        pol.score_sequences([over])
    # heavy-only: len(H) + 3
    solo_fits = AntibodySequence("A" * (limit - 3), None, edit_sites=((H, 3),))
    assert pol.score_sequences([solo_fits]).calls == 1
    with pytest.raises(ValueError, match="needs 65 positions"):
        pol.score_sequences([AntibodySequence("A" * (limit - 2), None, edit_sites=((H, 3),))])
    smaller = DPLMPolicy(pol.model, max_positions=20)                                     # a caller may only tighten it
    with pytest.raises(ValueError, match="budget 20"):
        smaller.score_sequences([SEQUENCES[1]])


def test_bad_sequences_are_refused_with_a_reason():
    pol = policy()
    with pytest.raises(ValueError, match="at least one edit site"):
        pol.score_sequences([AntibodySequence("QVQLVESGGG", "DIQMTQSPSS")])
    with pytest.raises(UnsupportedCapability, match="edit_spans"):
        pol.score_sequences([AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_spans=((H, 1, 3),), edit_sites=((H, 3),))])
    with pytest.raises(ValueError, match="non-canonical"):
        pol.score_sequences([AntibodySequence("QVQLVXSGGG", "DIQMTQSPSS", edit_sites=((H, 3),))])
    with pytest.raises(ValueError, match="outside"):
        pol.score_sequences([AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 30),))])
    with pytest.raises(ValueError, match="nonempty heavy"):
        AntibodySequence("", "DIQMTQSPSS")
    with pytest.raises(ValueError, match="Condition"):
        AntibodySequence("QVQ", None, condition="high")


def test_scoring_leaves_the_training_flag_and_the_weights_alone():
    pol = policy()
    pol.model.train()
    before = pol.state_sha256()
    pol.score_sequences([with_request(SEQUENCES[0], A)])
    assert pol.model.training is True and pol.state_sha256() == before
    pol.model.eval()
    pol.score_sequences([with_request(SEQUENCES[0], A)])
    assert pol.model.training is False


def test_the_policy_declares_what_it_does_and_does_not_do_and_says_who_it_is():
    pol = policy()
    caps = pol.capabilities
    assert (caps.family, caps.default_scoring_mode, caps.supports_exact_logprob, caps.supports_bf16,
            caps.supports_conditions, caps.supports_sampling, caps.supports_representation) == (
        "masked_diffusion", ScoringMode.MASKED_PLL, False, False, True, False, False)
    with pytest.raises(UnsupportedCapability):
        pol.sample(["x"])
    with pytest.raises(UnsupportedCapability):
        pol.representation(["x"])
    assert isinstance(pol, AntibodyPolicy) and pol.lineage == ModelLineage(adapter_kind="none")
    identity = pol.identity()
    assert identity["policy"] == "dplm" and identity["state_sha256"] == pol.state_sha256()
    assert identity["condition_vocabulary_sha256"] == digest(pol.condition_vocabulary())
    with torch.no_grad():
        pol.model.condition_assay.weight[0, 0] += 1.0
    assert pol.identity()["state_sha256"] != identity["state_sha256"]                      # a changed table is a changed model
    assert ScoringMode.SYNTHETIC.is_benchmark is False and ScoringMode.MASKED_PLL.is_benchmark is True


def test_score_batches_are_validated_so_a_number_cannot_travel_untagged():
    with pytest.raises(ValueError, match="scoring calls"):
        ScoredSequences((1.0, 2.0), ScoringMode.MASKED_PLL, ScoreDirection.HIGHER_IS_BETTER, calls=3)
    with pytest.raises(ValueError, match="Python floats"):
        ScoredSequences((1, 2), ScoringMode.MASKED_PLL, ScoreDirection.HIGHER_IS_BETTER, calls=2)
    ok = ScoredSequences((1.0,), ScoringMode.MASKED_PLL, ScoreDirection.LOWER_IS_BETTER, calls=1)
    assert ok.document() == {"mode": "masked_pll", "direction": "lower_is_better", "detail": "", "calls": 1}
