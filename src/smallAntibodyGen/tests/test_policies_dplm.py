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
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, ScoreDirection, ScoredSequences, ScoringMode,
    UnsupportedCapability,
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
        "masked_diffusion", ScoringMode.MASKED_PLL, False, False, True, True, True)
    with pytest.raises(TypeError):                                                   # sampling is implemented: a list is no template
        pol.sample(["x"])
    readout = pol.representation([SEQUENCES[0]])                                     # a VALID AntibodySequence now has a readout
    assert tuple(readout.shape) == (1, pol.model.hidden_size) and bool(torch.isfinite(readout).all())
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


# -- CUT-10b: the scoring mode, the weight fingerprint, the frozen reference ------------------------------------------------------------------------

def count_forwards(pol):
    """Batch sizes of every native forward from now on. A refusal that happens BEFORE the first forward leaves ``[]``."""
    sizes = []
    pol.model.native.register_forward_pre_hook(lambda _module, args: sizes.append(int(args[0].shape[0])))
    return sizes


def test_the_scoring_mode_is_resolved_and_validated_before_the_batch_is_read():
    """Contract: ``mode=None`` is the default, a ``ScoringMode`` the adapter implements is accepted, any OTHER member is
    ``UnsupportedCapability`` and anything that is not a member is ``ValueError``. ``ScoringMode`` is a ``str`` enum, so the raw wire
    string ``"masked_pll"`` COMPARES equal to the member: an implementation that compares values first would accept it."""
    pol = policy()
    sizes = count_forwards(pol)
    batch = SEQUENCES[:2]
    omitted = pol.score_sequences(batch)
    assert pol.score_sequences(batch, mode=None).values == omitted.values == pol.score_sequences(batch, mode=ScoringMode.MASKED_PLL).values
    assert ScoringMode.MASKED_PLL == "masked_pll"                                    # the trap this test exists to spring
    sizes.clear()
    for member in (ScoringMode.SYNTHETIC, ScoringMode.EXACT_AR, ScoringMode.DIFFUSION_ELBO):
        with pytest.raises(UnsupportedCapability, match="masked_pll"):
            pol.score_sequences(batch, mode=member)
    for raw in ("masked_pll", "MASKED_PLL", 1, True, b"masked_pll"):
        with pytest.raises(ValueError, match="ScoringMode"):
            pol.score_sequences(batch, mode=raw)
    assert sizes == []                                                               # every refusal preceded the first forward
    # Validated even when there is nothing to score; and the mode is judged BEFORE a bad candidate.
    empty = pol.score_sequences([])
    assert empty.values == () and empty.calls == 0 and empty.mode is ScoringMode.MASKED_PLL
    assert pol.score_sequences([], mode=ScoringMode.MASKED_PLL).values == ()
    with pytest.raises(ValueError, match="ScoringMode"):
        pol.score_sequences([], mode="masked_pll")
    with pytest.raises(UnsupportedCapability):
        pol.score_sequences([], mode=ScoringMode.DIFFUSION_ELBO)
    bad_candidate = AntibodySequence("QVQLVESGGG", "DIQMTQSPSS")                      # no edit site: a ValueError of its own
    with pytest.raises(UnsupportedCapability):
        pol.score_sequences([bad_candidate], mode=ScoringMode.SYNTHETIC)
    assert sizes == []


class _Stub(AntibodyPolicy):
    """The smallest legal policy: a ONE-argument ``score_sequences`` override (the signature every pre-CUT-10b subclass has) and no
    ``super().__init__()``. It must still instantiate, and it inherits the declared-not-implemented defaults."""

    name = "stub"
    capabilities = property(lambda self: PolicyCapabilities(family="masked_lm", default_scoring_mode=ScoringMode.MASKED_PLL,
                                                            supports_exact_logprob=False, supports_bf16=False, supports_conditions=False))
    lineage = property(lambda self: ModelLineage())

    def condition_vocabulary(self):
        return {}

    def score_sequences(self, seqs):
        return ScoredSequences((1.0,) * len(list(seqs)), ScoringMode.MASKED_PLL, ScoreDirection.HIGHER_IS_BETTER, calls=len(list(seqs)))

    def checkpoint_state(self):
        return {}, {}

    def load_checkpoint_state(self, state, meta):
        return {}

    def state_sha256(self):
        return "e" * 64


def test_the_base_class_stays_a_plain_abc_and_declares_the_new_capabilities_unsupported_by_default():
    import abc
    import torch.nn
    assert not issubclass(AntibodyPolicy, torch.nn.Module) and type(AntibodyPolicy) is abc.ABCMeta
    stub = _Stub()                                                                   # a legacy one-argument override still instantiates
    assert stub.score_sequences([SEQUENCES[0]]).values == (1.0,)
    with pytest.raises(UnsupportedCapability, match="frozen_reference"):
        stub.frozen_reference()
    with pytest.raises(UnsupportedCapability, match="representation"):
        stub.representation([SEQUENCES[0]])
    with pytest.raises(UnsupportedCapability, match="sample"):
        stub.sample([SEQUENCES[0]])
    assert stub.capabilities.supports_representation is False


def test_weight_fingerprint_dispatches_dynamically_to_whatever_state_sha256_a_subclass_defines():
    """A class-body alias (``weight_fingerprint = state_sha256``) would bind the ABSTRACT base method and bypass every override."""
    assert _Stub().weight_fingerprint() == "e" * 64

    class Renamed(DPLMPolicy):
        def state_sha256(self):
            return "f" * 64

    renamed = Renamed(conditioned(SPEC, seed=1))
    assert renamed.weight_fingerprint() == "f" * 64 and renamed.identity()["state_sha256"] == "f" * 64
    pol = policy()
    assert pol.weight_fingerprint() == pol.state_sha256() == DPLMPolicy(pol.model).weight_fingerprint()
    with torch.no_grad():
        pol.model.condition_assay.weight[0, 0] += 1.0
    assert pol.weight_fingerprint() == pol.state_sha256() != DPLMPolicy(conditioned(SPEC, seed=1)).weight_fingerprint()


def test_a_frozen_reference_is_an_independent_policy_with_equal_identity_equal_scores_and_the_same_settings():
    lineage = ModelLineage(stage="midtrained", midtraining_spec_sha256="a" * 64)
    source = DPLMPolicy(policy().model, name="dplm-mid", lineage=lineage, max_positions=40, score_batch_size=1)
    reference = source.frozen_reference()
    assert isinstance(reference, DPLMPolicy) and reference is not source and reference.model is not source.model
    assert (reference.name, reference.lineage, reference.max_positions, reference.score_batch_size) == ("dplm-mid", lineage, 40, 1)
    assert reference.model.training is False and not any(p.requires_grad for p in reference.model.parameters())
    assert reference.identity() == source.identity() and reference.weight_fingerprint() == source.weight_fingerprint()
    batch = [with_request(s, c) for s in SEQUENCES[:2] for c in (A, B, None)]
    assert reference.score_sequences(batch).values == source.score_sequences(batch).values
    with torch.no_grad():                                                            # the source moves; the reference must not
        for table in source.model._tables():
            table.weight.add_(0.5)
    assert reference.weight_fingerprint() != source.weight_fingerprint()
    assert reference.score_sequences(batch).values != source.score_sequences(batch).values
    untouched = DPLMPolicy(policy().model, score_batch_size=1)                       # the original weights, the same chunking
    assert reference.score_sequences(batch).values == untouched.score_sequences(batch).values


def test_a_lora_frozen_reference_shares_the_frozen_base_storage_through_its_own_parameters_and_clones_the_adapters():
    from test_dplm_policy import LORA
    source = DPLMPolicy(conditioned(SPEC, lora=LORA, seed=1))
    with torch.no_grad():
        for layer in source.model.native.lora_modules().values():
            layer.lora_B.fill_(0.02)
    reference = source.frozen_reference()
    assert reference.lineage.adapter_kind == "lora" and reference.identity() == source.identity()
    base = "esm.embeddings.word_embeddings.weight"
    src, ref = dict(source.model.native.named_parameters()), dict(reference.model.native.named_parameters())
    assert ref[base] is not src[base] and ref[base].data_ptr() == src[base].data_ptr()       # distinct Parameter, shared frozen storage
    adapter = next(name for name in src if "lora_A" in name)
    assert ref[adapter].data_ptr() != src[adapter].data_ptr()                                # an adapter is cloned, never shared
    batch = [with_request(s, A) for s in SEQUENCES[:2]]
    assert reference.score_sequences(batch).values == source.score_sequences(batch).values


# -- CUT-10b: representation, over both native layouts ------------------------------------------------------------------------------------------------

LAYOUTS = ("single_eos", "legacy_double_eos")
#: The light chain of a paired row starts after the heavy block's <eos> (twice under the legacy layout) and a <cls>: for the five-residue
#: heavy "QVQLV" it is slot 8 (single) or 9 (legacy), authored by hand from ``<cls> VH <eos> [<eos>] <cls> VL <eos>``.
PAIRED_LIGHT_SLOTS = {"single_eos": [8, 9, 10], "legacy_double_eos": [9, 10, 11]}
#: The same for the ten-residue heavy "QVQLVESGGG" and ten-residue light "DIQMTQSPSS": heavy at 1..10, <eos> at 11 (and 12 when legacy),
#: <cls>, then the light chain at 13..22 (single) or 14..23 (legacy).
LONG_LIGHT_SLOTS = {"single_eos": list(range(13, 23)), "legacy_double_eos": list(range(14, 24))}


def native_row(layout, heavy, light):
    """``<cls> VH <eos> [<eos>] <cls> VL <eos>`` (heavy-only: no light block), written from the DPLM vocabulary, not from the adapter."""
    from smallAntibodyGen.models import dplm_policy as dplm
    ids = lambda text: [dplm.DPLM_RESIDUE_IDS[r] for r in text]                       # noqa: E731
    row = [dplm.DPLM_CLS_ID, *ids(heavy), dplm.DPLM_EOS_ID, *([dplm.DPLM_EOS_ID] if layout == "legacy_double_eos" else [])]
    return row + ([dplm.DPLM_CLS_ID, *ids(light), dplm.DPLM_EOS_ID] if light else [])


def final_states(model, row, triple):
    """The model's own final hidden states for ONE row, run alone (no padding, no batch neighbour), in eval mode."""
    with torch.no_grad():
        model.eval()
        indices = None if triple is None else torch.tensor([triple])
        return model.forward_native_ids(torch.tensor([row]), condition_indices=indices)["last_hidden_state"][0]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_representation_reads_the_complete_unmasked_row_in_the_models_own_layout(layout):
    """Oracle: each row is written out by hand and run ALONE through the model's own native forward; the pooled readout is the mean over
    all of its tokens (delimiters included) and the per-residue readout the hand-picked amino-acid slots. The policy batches the rows
    TOGETHER, padded beside a longer one, with a named and an absent request mixed in one input batch.

    Discriminating: (a) the absent row 3 has the SAME text as the named row 0, so applying the all-zero triple for 'no request' (or
    ignoring the named one) changes a result; (b) row 0 supplies an edit site that must NOT mask anything; (c) the pad row of the short
    sequences would change a mean taken over the padded width; (d) the light slots differ between the layouts by exactly one."""
    pol = DPLMPolicy(conditioned(SPEC, seed=1, token_layout=layout))
    randomise_tables(pol.model, std=0.4, seed=7)
    triple_a = (1, 2, 0)                                       # affinity (families[1]), high (bins[2]), tA (assays sorted: tA, tB, null)
    assert pol.model.condition_spec.encode(A) == triple_a
    seqs = [AntibodySequence("QVQLV", "DIQ", edit_sites=((H, 1),), condition=A),
            AntibodySequence("EVQ", None),
            AntibodySequence("QVQLVESGGG", "DIQMTQSPSS"),
            AntibodySequence("QVQLV", "DIQ")]
    rows = [native_row(layout, s.heavy, s.light) for s in seqs]
    assert rows[0] == rows[3] and len(rows[2]) == (25 if layout == "legacy_double_eos" else 24) and len(rows[1]) == (6 if layout == "legacy_double_eos" else 5)
    triples = [triple_a, None, None, None]
    states = [final_states(pol.model, row, triple) for row, triple in zip(rows, triples)]
    slots = [[1, 2, 3, 4, 5, *PAIRED_LIGHT_SLOTS[layout]], [1, 2, 3], [*range(1, 11), *LONG_LIGHT_SLOTS[layout]],
             [1, 2, 3, 4, 5, *PAIRED_LIGHT_SLOTS[layout]]]
    sizes = count_forwards(pol)

    pooled = pol.representation(seqs)
    assert pooled.shape == (4, pol.model.hidden_size) and pooled.device == pol.model._device()
    for i in range(4):
        torch.testing.assert_close(pooled[i], states[i].mean(dim=0), atol=1e-5, rtol=1e-4)
    assert sizes == [3, 1]                                       # the three absent requests in one forward, the named one in another
    assert not torch.allclose(pooled[0], pooled[3], atol=1e-4)  # same text, different request: the named row really was conditioned

    sizes.clear()
    per_residue = pol.representation(seqs, per_residue=True)
    assert isinstance(per_residue, list) and [tuple(t.shape) for t in per_residue] == [(8, 32), (3, 32), (20, 32), (8, 32)]
    for i in range(4):
        torch.testing.assert_close(per_residue[i], states[i][slots[i]], atol=1e-5, rtol=1e-4)
    assert pol.model.training is False and sizes == [3, 1]


@pytest.mark.parametrize("layout", LAYOUTS)
def test_representation_refusals_precede_the_first_forward_and_the_empty_batch_runs_none(layout):
    pol = DPLMPolicy(conditioned(SPEC, seed=1, token_layout=layout))
    randomise_tables(pol.model, std=0.4, seed=7)
    sizes = count_forwards(pol)
    valid = AntibodySequence("QVQLV", "DIQ")
    unknown = Condition(family="affinity", bin="high", assay="tC")
    for bad, error in ((AntibodySequence("QVQLV", "DIQ", edit_spans=((H, 1, 3),)), UnsupportedCapability),
                       (with_request(valid, unknown), ValueError)):
        with pytest.raises(error):
            pol.representation([valid, bad])                                          # the bad one is LAST
        with pytest.raises(error):
            pol.representation([valid, bad], per_residue=True)
    with pytest.raises(ValueError, match="per_residue"):
        pol.representation([valid], per_residue="yes")
    with pytest.raises(UnsupportedCapability, match="unconditioned"):
        DPLMPolicy(conditioned(None, seed=1, token_layout=layout)).representation([with_request(valid, A)])
    empty_pooled, empty_residues = pol.representation([]), pol.representation([], per_residue=True)
    assert tuple(empty_pooled.shape) == (0, pol.model.hidden_size) and empty_pooled.device == pol.model._device() and empty_residues == []
    assert sizes == []
    # The position budget: the full row must fit; equality succeeds and one over raises (the row length is layout-dependent).
    width = len(native_row(layout, "QVQLV", "DIQ"))
    assert DPLMPolicy(pol.model, max_positions=width).representation([valid]).shape == (1, 32)
    with pytest.raises(ValueError, match=f"needs {width} positions, budget {width - 1}"):
        DPLMPolicy(pol.model, max_positions=width - 1).representation([valid])
    assert sizes == [1]


def test_representation_restores_every_modules_own_training_flag_even_when_the_forward_fails():
    pol = policy()
    pol.model.train()
    first_layer = pol.model.native.esm.encoder.layer[0]
    first_layer.eval()                                                                # a frozen child inside a training root
    flags = [(module, module.training) for module in pol.model.modules()]
    assert any(flag for _, flag in flags) and any(not flag for _, flag in flags)

    def explode(*_args, **_kwargs):
        raise RuntimeError("forced forward failure")

    pol.model.native.esm.encoder.layer[1].forward = explode
    with pytest.raises(RuntimeError, match="forced forward failure"):
        pol.representation([SEQUENCES[0]])
    assert [(module, module.training) for module in pol.model.modules()] == flags
