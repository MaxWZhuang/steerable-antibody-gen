"""CUT-10 (validation half): the policy boundary records refuse what they cannot mean, and a checkpoint load is all-or-nothing.

What is deliberately NOT here (deferred): ``AntibodyPolicy(nn.Module)``, ``frozen_reference()``, ``mode=`` and the
``antibody-policy/2`` envelope. ``edit_spans`` is validated STRUCTURALLY only: no adapter supports spans, every adapter
refuses a nonempty one, and the endpoint semantics belong to the coordinate contract that does not exist yet.
"""
from __future__ import annotations

import dataclasses
import hashlib

import numpy as np
import pytest
import torch

from smallAntibodyGen.eval_harness.base_audit import EligibleFrame
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.policies.base import (
    AntibodyPolicy, AntibodySequence, ModelLineage, PolicyCapabilities, ScoreDirection, ScoredSequences, ScoringMode,
)
from smallAntibodyGen.policies.dplm import DPLMPolicy
from test_dplm_policy import conditioned, legacy_of
from test_policies_dplm import policy

H, L = serial.HEAVY, serial.LIGHT
HEAVY, LIGHT = "QVQLVESGGG", "DIQMTQSPSS"                                     # lengths 10 and 10


# -- AntibodySequence ----------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("field", ["heavy", "light"])
@pytest.mark.parametrize("bad", ["QVQ|VESGGG", "QVQ|", "|"], ids=["inside", "trailing", "alone"])
def test_a_chain_boundary_character_inside_a_chain_is_refused(field, bad):
    """``identity()`` is ``VH|VL``; a ``|`` inside a chain would move the boundary and spoof another record's identity."""
    kwargs = {"heavy": HEAVY, "light": LIGHT, field: bad}
    with pytest.raises(ValueError, match="boundary"):
        AntibodySequence(**kwargs)


@pytest.mark.parametrize("field", ["heavy", "light"])
@pytest.mark.parametrize("bad", ["QVQLVXSGGG", "qvqlvesggg", "QVQ LVESG", "QVQ1VESGGG", "QVQ*VESGGG", "QVQBVESGGG"],
                         ids=["X", "lowercase", "space", "digit", "star", "B"])
def test_a_residue_outside_the_twenty_canonical_letters_is_refused(field, bad):
    with pytest.raises(ValueError, match="non-canonical"):
        AntibodySequence(**{"heavy": HEAVY, "light": LIGHT, field: bad})


def test_an_empty_light_chain_is_a_heavy_only_record_and_digests_identically_to_none():
    empty, absent = AntibodySequence(HEAVY, ""), AntibodySequence(HEAVY, None)
    assert empty.light is None and empty == absent and empty.document() == absent.document()
    assert not empty.paired and empty.identity() == absent.identity() == f"{HEAVY}|"
    assert EligibleFrame.lock({"a": empty}).digest() == EligibleFrame.lock({"a": absent}).digest()


@pytest.mark.parametrize("sites", [((H, 10),), ((H, -1),), ((H, True),), ((H, 1.0),), ((H, "3"),), ((L, 10),), (("X", 1),),
                                   ((H, 3), (H, 3)), ((H,),), ((H, 1, 2),), (5,), ("H3",),
                                   ((H, np.timedelta64(1, "ns")),), ((H, np.timedelta64(1, "D")),), (([], 0),), ((None, 0),)],
                         ids=["past_end", "negative", "bool", "float", "str_index", "light_past_end", "bad_chain",
                              "duplicate", "short_row", "long_row", "not_a_row", "string_row", "timedelta_ns",
                              "timedelta_day", "list_chain", "none_chain"])
def test_an_edit_site_must_be_a_unique_chain_and_an_in_range_integer_index(sites):
    with pytest.raises(ValueError, match="edit site|outside|duplicate"):
        AntibodySequence(HEAVY, LIGHT, edit_sites=sites)


def test_a_heavy_only_record_has_no_light_chain_sites():
    with pytest.raises(ValueError, match="outside"):
        AntibodySequence(HEAVY, None, edit_sites=((L, 0),))


def test_valid_edit_sites_keep_their_declared_order_and_empty_is_allowed():
    declared = ((L, 2), (H, 9), (H, 0))                                           # NOT sorted: order is the caller's, and Construct keeps it
    seq = AntibodySequence(HEAVY, LIGHT, edit_sites=[[L, 2], [H, 9], (H, np.int64(0))])
    assert seq.edit_sites == declared and all(type(i) is int for _, i in seq.edit_sites)
    assert AntibodySequence(HEAVY, LIGHT).edit_sites == ()                        # a record without sites is valid; scoring refuses it


def test_edit_spans_are_stored_immutably_and_a_locked_frame_cannot_change_under_its_digest():
    inner = [H, 1, 3]
    seq = AntibodySequence(HEAVY, LIGHT, edit_spans=[inner], edit_sites=[[H, 3]])
    frame = EligibleFrame.lock({"a": seq})
    before = frame.digest()
    inner[1] = 99                                                                 # the caller keeps mutating its own list ...
    assert seq.edit_spans == ((H, 1, 3),) and frame.digest() == before             # ... and the locked record does not move
    assert isinstance(seq.edit_spans, tuple) and all(isinstance(span, tuple) for span in seq.edit_spans)
    same = AntibodySequence(HEAVY, LIGHT, edit_spans=(("H", 1, 3),), edit_sites=((H, 3),))
    assert same.document() == seq.document()
    assert AntibodySequence(HEAVY, LIGHT, edit_spans=(("L", np.int64(0), np.int64(2)),)).edit_spans == ((L, 0, 2),)


_CYCLE = []
_CYCLE.append(_CYCLE)


@pytest.mark.parametrize("spans", ["H13", (("H", 1, 3), "x"), (("H", 1),), (("H", 1, 3, 4),), (("X", 1, 3),), ((None, 1, 3),),
                                   (([], 1, 3),), (("H", True, 3),), (("H", 1, 2.5),), (("H", "1", 3),),
                                   (("H", np.timedelta64(1, "ns"), 3),), (_CYCLE,), (set(),), 5],
                         ids=["string", "string_row", "short", "long", "bad_chain", "none_chain", "list_chain", "bool_endpoint",
                              "float_endpoint", "str_endpoint", "timedelta_endpoint", "cyclic", "set", "not_a_sequence"])
def test_an_edit_span_is_a_chain_and_two_integer_endpoints_and_nothing_deeper_is_accepted(spans):
    """The documented shape is ``tuple[tuple[Literal["H","L"], int, int], ...]`` (the policy-interface design).
    Endpoint semantics (inclusive or not, coordinate system) stay deferred; the STRUCTURE is not, and a cyclic list must not recurse."""
    with pytest.raises(ValueError, match="edit_spans"):
        AntibodySequence(HEAVY, LIGHT, edit_spans=spans)


# -- ScoredSequences -----------------------------------------------------------------------------------------------------

MODE, DIRECTION = ScoringMode.MASKED_PLL, ScoreDirection.HIGHER_IS_BETTER


def scored(values, **kwargs):
    kwargs.setdefault("calls", len(values))
    return ScoredSequences(values, MODE, DIRECTION, **kwargs)


@pytest.mark.parametrize("values", [(float("nan"),), (float("inf"),), (-float("inf"), 1.0), (True,), (1,), (np.int64(1),),
                                    ("1.0",), (None,)],
                         ids=["nan", "inf", "neg_inf", "bool", "int", "numpy_int", "str", "none"])
def test_a_score_must_be_a_finite_python_float(values):
    with pytest.raises(ValueError, match="Python floats|finite"):
        scored(values)


def test_a_float_subclass_whose_conversion_is_not_finite_is_refused_after_conversion():
    class Liar(float):
        def __float__(self):
            return float("nan")
    with pytest.raises(ValueError, match="finite"):
        scored([Liar(1.0)])


@pytest.mark.parametrize("values", ["ab", b"", b"\x00", {1.0: 1}, {1.0, 2.0}, {}, 5], ids=["str", "empty_bytes", "bytes", "dict", "set", "empty_dict", "int"])
def test_a_batch_of_scores_is_an_ordered_sequence_not_a_string_a_mapping_or_a_set(values):
    with pytest.raises(ValueError, match="sequence"):
        ScoredSequences(values, MODE, DIRECTION, calls=0)


def test_scores_are_stored_as_an_immutable_tuple_of_builtin_floats_and_an_empty_batch_is_valid():
    mutable = [1.5, np.float64(2.5)]
    batch = scored(mutable)
    mutable[0] = 99.0
    assert batch.values == (1.5, 2.5) and isinstance(batch.values, tuple) and all(type(v) is float for v in batch.values)
    empty = scored([])
    assert empty.values == () and empty.calls == 0 and empty.document()["calls"] == 0


@pytest.mark.parametrize("calls", [True, 1.0, np.int64(1), "1", None, 2, 0], ids=["bool", "float", "numpy", "str", "none", "more", "fewer"])
def test_the_call_count_is_an_exact_integer_equal_to_the_number_of_scores(calls):
    """``True == 1``, so one value with ``calls=True`` passed the old equality check."""
    with pytest.raises(ValueError, match="calls"):
        ScoredSequences((1.0,), MODE, DIRECTION, calls=calls)
    assert ScoredSequences((1.0,), MODE, DIRECTION, calls=1).calls == 1


@pytest.mark.parametrize("kwargs", [{"mode": "masked_pll"}, {"direction": "higher_is_better"}, {"detail": 5}, {"detail": None}],
                         ids=["mode_str", "direction_str", "detail_int", "detail_none"])
def test_mode_and_direction_are_enum_members_and_detail_is_text(kwargs):
    arguments = {"values": (1.0,), "mode": MODE, "direction": DIRECTION, "calls": 1, **kwargs}
    with pytest.raises(ValueError, match="mode|direction|detail"):
        ScoredSequences(**arguments)
    assert ScoredSequences(values=(1.0,), mode=ScoringMode.SYNTHETIC, direction=ScoreDirection.LOWER_IS_BETTER, calls=1).detail == ""


# -- PolicyCapabilities / ModelLineage -----------------------------------------------------------------------------------

CAPS = dict(family="masked_diffusion", default_scoring_mode=ScoringMode.MASKED_PLL, supports_exact_logprob=False,
            supports_bf16=False, supports_conditions=True)


@pytest.mark.parametrize("change", [{"family": "cnn"}, {"family": None}, {"family": np.array(["masked_lm"])},
                                    {"default_scoring_mode": "masked_pll"},
                                    {"supports_bf16": 1}, {"supports_conditions": "yes"}, {"supports_paired": None},
                                    {"supports_sampling": 0}],
                         ids=["family", "family_none", "family_array", "mode_str", "bf16_int", "conditions_str", "paired_none",
                              "sampling_zero"])
def test_a_capability_record_needs_a_known_family_a_real_scoring_mode_and_real_booleans(change):
    with pytest.raises(ValueError):
        PolicyCapabilities(**{**CAPS, **change})


def test_every_known_family_and_every_scoring_mode_is_a_valid_capability():
    for family in ("ar_causal", "masked_lm", "masked_diffusion"):
        PolicyCapabilities(**{**CAPS, "family": family})
    for mode in ScoringMode:                                                       # SYNTHETIC is a legitimate capability: a fixture declares it
        assert PolicyCapabilities(**{**CAPS, "default_scoring_mode": mode}).document()["default_scoring_mode"] == mode.value


HEX = "a" * 64


@pytest.mark.parametrize("change", [{"stage": "pretrained"}, {"adapter_kind": "dora"}, {"stage": np.array(["base"])},
                                    {"adapter_kind": np.array(["none"])}, {"merged_from_lora": 1},
                                    {"parent_checkpoint_sha256": "abc"}, {"parent_checkpoint_sha256": "A" * 64},
                                    {"midtraining_spec_sha256": 5}, {"stage": None}],
                         ids=["stage", "adapter", "stage_array", "adapter_array", "merged_int", "short_hash", "uppercase_hash",
                              "spec_int", "stage_none"])
def test_a_lineage_record_uses_the_project_vocabulary_real_booleans_and_lowercase_hex_digests(change):
    with pytest.raises(ValueError):
        ModelLineage(**change)


def test_every_project_stage_and_adapter_kind_is_a_valid_lineage_and_the_defaults_are_the_dplm_adapters():
    for stage in ("base", "midtrained", "sft_parent", "posttrained"):
        for kind in ("none", "full", "lora", "reft"):
            ModelLineage(stage=stage, adapter_kind=kind, parent_checkpoint_sha256=HEX, midtraining_spec_sha256=None,
                         merged_from_lora=False)
    assert ModelLineage() == ModelLineage(stage="base", adapter_kind="none")        # the defaults the DPLM adapter relies on


# -- checkpoints: an atomic save and an all-or-nothing load ---------------------------------------------------------------

def snapshot_of(pol):
    """An independent CLONE of every tensor (``checkpoint_state()`` alone hands out live views of the model)."""
    return {key: value.detach().clone() for key, value in pol.model.state_dict().items()}


def assert_unchanged(pol, before):
    after = pol.model.state_dict()
    assert set(after) == set(before)
    for key, value in before.items():
        assert torch.equal(after[key], value), f"{key} was modified by a load that failed"


def test_a_save_that_fails_midway_leaves_the_existing_checkpoint_byte_identical_and_no_temporary(tmp_path, monkeypatch):
    pol = policy(seed=1)
    path = tmp_path / "policy.pt"
    pol.save_checkpoint(path)
    good = path.read_bytes()

    def write_a_prefix_then_fail(obj, destination, *args, **kwargs):
        """Whatever it is handed (the unfixed code passes a PATH, the fixed code a temporary's STREAM), it writes the same
        prefix and raises the same error, so the two versions differ only in what happens to the DESTINATION bytes."""
        if hasattr(destination, "write"):
            destination.write(b"PARTIAL-WRITE-NOT-A-CHECKPOINT")
        else:
            with open(destination, "wb") as handle:
                handle.write(b"PARTIAL-WRITE-NOT-A-CHECKPOINT")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", write_a_prefix_then_fail)
    with pytest.raises(OSError, match="disk full"):
        pol.save_checkpoint(path)
    monkeypatch.undo()
    assert path.read_bytes() == good and sorted(p.name for p in tmp_path.iterdir()) == ["policy.pt"]
    policy(seed=1).load_checkpoint(path)                                            # the old file is still a loadable checkpoint (same base identity)
    fresh = tmp_path / "new.pt"
    monkeypatch.setattr(torch, "save", write_a_prefix_then_fail)
    with pytest.raises(OSError):
        pol.save_checkpoint(fresh)
    monkeypatch.undo()
    assert not fresh.exists() and sorted(p.name for p in tmp_path.iterdir()) == ["policy.pt"]    # nothing truncated left behind


class CountingPolicy(AntibodyPolicy):
    """A receiver that records whether the loader ever reached it."""
    name = "counting"

    def __init__(self):
        self.delegated = 0

    capabilities = property(lambda self: PolicyCapabilities(**CAPS))
    lineage = property(lambda self: ModelLineage())

    def condition_vocabulary(self):
        return {}

    def score_sequences(self, seqs):
        raise NotImplementedError

    def checkpoint_state(self):
        return {}, {}

    def load_checkpoint_state(self, state, meta):
        self.delegated += 1
        return {}

    def state_sha256(self):
        return hashlib.sha256(b"").hexdigest()


@pytest.mark.parametrize("payload", [b"", b"garbage that is not a checkpoint", b"PK\x03\x04truncated-zip-header"],
                         ids=["empty", "garbage", "truncated_zip"])
def test_an_undecodable_checkpoint_file_is_a_value_error_and_never_reaches_the_receiver(payload, tmp_path):
    path = tmp_path / "bad.pt"
    path.write_bytes(payload)
    receiver = CountingPolicy()
    with pytest.raises(ValueError, match="checkpoint"):
        receiver.load_checkpoint(path)
    assert receiver.delegated == 0


@pytest.mark.parametrize("saved", [[1, 2], {"state": {}}, {"meta": {}}, {"state": [], "meta": {}}, {"state": {}, "meta": []},
                                   {"state": {}, "meta": None}, 5],
                         ids=["list", "no_meta", "no_state", "state_list", "meta_list", "meta_none", "int"])
def test_a_checkpoint_whose_envelope_is_not_state_and_meta_mappings_is_refused_before_delegation(saved, tmp_path):
    path = tmp_path / "envelope.pt"
    torch.save(saved, path)
    receiver = CountingPolicy()
    with pytest.raises(ValueError, match="checkpoint"):
        receiver.load_checkpoint(path)
    assert receiver.delegated == 0
    torch.save({"state": {}, "meta": {}}, path)                                     # control: a well-formed envelope is delegated
    receiver.load_checkpoint(path)
    assert receiver.delegated == 1


@pytest.mark.parametrize("failure", [torch.OutOfMemoryError("out of memory"), AssertionError("an implementation bug")],
                         ids=["torch_oom", "assertion"])
def test_only_decode_failures_become_value_errors_oom_and_implementation_bugs_stay_loud(failure, tmp_path, monkeypatch):
    path = tmp_path / "ok.pt"
    torch.save({"state": {}, "meta": {}}, path)

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(torch, "load", fail)
    with pytest.raises(type(failure)):
        CountingPolicy().load_checkpoint(path)


def test_a_decode_failure_keeps_its_cause(tmp_path):
    path = tmp_path / "bad.pt"
    path.write_bytes(b"garbage that is not a checkpoint")
    with pytest.raises(ValueError) as caught:
        CountingPolicy().load_checkpoint(path)
    assert caught.value.__cause__ is not None                                         # the diagnostic survives for whoever debugs it


def test_a_missing_checkpoint_stays_a_filesystem_error_not_a_value_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        CountingPolicy().load_checkpoint(tmp_path / "no_such_file.pt")


EARLY, LATE = "native.esm.encoder.layer.0.attention.self.query.bias", "native.lm_head.layer_norm.bias"


def _matched_pair():
    """Donor and receiver over the SAME pretrained identity (the seed names it), so identity checks pass and only the weights differ.

    Unconditioned on purpose: that is the model for which the legacy ``/1`` format is loadable at all."""
    donor = DPLMPolicy(conditioned(None, seed=1))
    receiver = DPLMPolicy(conditioned(None, seed=1))
    with torch.no_grad():
        for parameter in receiver.model.parameters():
            parameter.add_(0.01)
    return donor, receiver


def _corrupt(state):
    """EARLY loads fine but changed; LATE has the right key, shape and dtype and is sparse, so only ``copy_`` can fail on it."""
    broken = {key: value.detach().clone() for key, value in state.items()}
    broken[EARLY] = broken[EARLY] + 1.0
    broken[LATE] = torch.zeros_like(state[LATE]).to_sparse()
    return broken


@pytest.mark.parametrize("route", ["legacy_v1", "native_v2"])
def test_a_load_that_would_fail_partway_is_refused_before_any_tensor_is_copied(route):
    """Envelope validation cannot see this. On the legacy route, where no export digest guards the tensors, the unfixed loader
    had already overwritten every tensor in front of the bad one when it raised; on the native route a digest computation happens
    to crash first. Neither is a refusal."""
    donor, receiver = _matched_pair()
    state, meta = donor.checkpoint_state()
    meta = legacy_of(meta) if route == "legacy_v1" else meta
    before = snapshot_of(receiver)
    with pytest.raises(ValueError, match="dense"):
        receiver.load_checkpoint_state(_corrupt(state), meta)
    assert_unchanged(receiver, before)
    receiver.load_checkpoint_state(state, meta)                                       # control: the dense checkpoint loads
    assert torch.equal(receiver.model.state_dict()[EARLY], state[EARLY])


@pytest.mark.parametrize("route", ["legacy_v1", "native_v2"])
def test_the_same_refusal_holds_at_the_public_file_boundary(route, tmp_path):
    donor, receiver = _matched_pair()
    state, meta = donor.checkpoint_state()
    meta = legacy_of(meta) if route == "legacy_v1" else meta
    path = tmp_path / "sparse.pt"
    torch.save({"state": _corrupt(state), "meta": meta}, path)                        # a sparse tensor survives a weights_only read
    before = snapshot_of(receiver)
    with pytest.raises(ValueError, match="dense"):
        receiver.load_checkpoint(path)
    assert_unchanged(receiver, before)
    torch.save({"state": state, "meta": meta}, path)
    receiver.load_checkpoint(path)                                                    # control: the dense file loads
    assert torch.equal(receiver.model.state_dict()[EARLY], state[EARLY])
