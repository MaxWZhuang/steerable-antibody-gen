"""The p-IgGen policy adapter (``policies/piggen.py``): exact autoregressive scoring, representation, offline loading, identity,
checkpoints, the frozen reference and the O10 unconditioned audit, on a tiny REAL CPU ``GPTNeoXForCausalLM``.

Contract under test. ``score_sequences`` returns the SUMMED log-likelihood of the whole serialisation ``"1" + VH + VL + "2"`` given
the start token, with every conditional normalised over ALL 26 native tokens (``ScoringMode.EXACT_AR``, higher is better); valid
``edit_sites`` are annotations that leave the score unchanged; a condition or an edit span is refused; the batch is preflighted before
the first forward. ``representation`` is the final normalised backbone state, pooled over positions ``0..L-1`` or sliced to the
residues ``1..L-2``. The loader is offline and fail-closed. Identity, checkpoints and the frozen reference follow the policy base.

Oracles. The exact score is re-derived WITHOUT the adapter's batching, padding, shifting or masking: every proper prefix of a
hand-written token row (``AR|C -> [23, 1, 2, 6, 24]``, ``RA -> [23, 2, 1, 24]``; the audited ids A=1, R=2, C=6, "1"=23, "2"=24) is run
through the native model on its own, and the next token's ``logit - logsumexp(all 26 logits)`` is taken in float64. Representation is
anchored to the native backbone run on each unpadded row. The weights are re-drawn with a wide spread so the logits are strongly
nonuniform (a 20-way softmax, a dropped terminal term, an inserted separator or a length average each give a visibly different
number: ``test_the_fixture_distinguishes_...`` checks that by hand). No test needs downloaded weights; the loader tests write their
own tiny release into ``tmp_path``.

Boundary, stated so it is not mistaken for coverage:
* The real 22.1M release weights are NOT used here. ``test_release_architecture_...`` builds the release-sized architecture with
  random weights (it writes an ~88 MB file under ``tmp_path``) to pin the parameter count and the fully verified loader path.
* Causal right-padding can hide an omitted attention mask from a parity test, so the mask is observed at the model boundary once.
* Nothing here is evidence about p-IgGen's biology or about generalisation; the fixtures are implementation checks.
* No fault-injection (mutant) run is recorded by this file; that evidence belongs in a review run folder.
"""
from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
import math
import re

import pytest
import torch

from smallAntibodyGen.eval_harness import (
    AuditTarget, EligibleFrame, UnconditionedAuditMode, run_unconditioned_audit, verify_unconditioned_audit,
)
from smallAntibodyGen.eval_harness import unconditioned_audit as ua
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import BINS, FAMILIES, Condition, unconditioned_vocabulary
from smallAntibodyGen.models.dplm_policy import state_tensors_digest
from smallAntibodyGen.policies import (
    AntibodySequence, ModelLineage, PolicyCapabilities, ScoreDirection, ScoringMode, UnsupportedCapability,
)
from smallAntibodyGen.policies import piggen as pg
from smallAntibodyGen.policies import registry
from smallAntibodyGen.policies.base import digest

H, L = serial.HEAVY, serial.LIGHT

#: The audited vocabulary of the pinned release (reference/evidence/piggen-release-audit-2026-09-14.json), written out independently.
VOCAB = {"<PAD>": 0, "A": 1, "R": 2, "N": 3, "D": 4, "B": 5, "C": 6, "E": 7, "Q": 8, "Z": 9, "G": 10, "H": 11, "I": 12, "L": 13,
         "K": 14, "M": 15, "F": 16, "P": 17, "S": 18, "T": 19, "W": 20, "Y": 21, "V": 22, "1": 23, "2": 24, "3": 25}
CANONICAL_IDS = [VOCAB[residue] for residue in "ACDEFGHIKLMNPQRSTVWY"]

#: A tiny config shaped like the release config.json (same keys and non-architectural settings).
TINY_CONFIG = {
    "architectures": ["GPTNeoXForCausalLM"], "attention_bias": True, "attention_dropout": 0.0, "bos_token_id": 0,
    "classifier_dropout": 0.1, "eos_token_id": 2, "hidden_act": "gelu", "hidden_dropout": 0.0, "hidden_size": 32,
    "initializer_range": 0.02, "intermediate_size": 64, "layer_norm_eps": 1e-05, "max_position_embeddings": 64,
    "model_type": "gpt_neox", "num_attention_heads": 4, "num_hidden_layers": 2, "rope_scaling": None, "rotary_emb_base": 10000,
    "rotary_pct": 0.25, "tie_word_embeddings": False, "torch_dtype": "float32", "transformers_version": "4.42.3", "use_cache": True,
    "use_parallel_residual": True, "vocab_size": 26,
}
#: The release dimensions (4 layers, 8 heads, hidden 768, intermediate 2048, 400 positions), written out independently.
RELEASE_CONFIG = {**TINY_CONFIG, "hidden_size": 768, "intermediate_size": 2048, "max_position_embeddings": 400,
                  "num_attention_heads": 8, "num_hidden_layers": 4}
HIDDEN = TINY_CONFIG["hidden_size"]
LIMIT = TINY_CONFIG["max_position_embeddings"]


# -- fixtures ------------------------------------------------------------------------------------------------------------------

def tiny_model(seed=0, config=None):
    """A seeded real CPU FP32 ``GPTNeoXForCausalLM`` whose matrices are re-drawn wide enough that the logits are strongly nonuniform.
    The class comes from its defining module, so a test that patches ``transformers.GPTNeoXForCausalLM`` does not count this build."""
    pytest.importorskip("transformers")
    from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
    from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM
    native = GPTNeoXConfig.from_dict(copy.deepcopy(TINY_CONFIG if config is None else config))
    with torch.random.fork_rng(devices=[]):
        model = GPTNeoXForCausalLM(native)
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if parameter.dim() >= 2:
                parameter.copy_(torch.randn(parameter.shape, generator=generator) * 0.35)
            elif name.endswith("bias"):
                parameter.zero_()                                                      # no dependence on the global RNG at all
    return model.float().eval()


def make_policy(model=None, **kwargs):
    return pg.PIgGenPolicy(tiny_model() if model is None else model, dict(VOCAB), **kwargs)


def row_of(heavy, light=""):
    """The serialisation, written from the documented layout (``1 VH VL 2``, no separator)."""
    return [VOCAB["1"], *[VOCAB[residue] for residue in heavy], *[VOCAB[residue] for residue in light], VOCAB["2"]]


def prefix_terms(model, row):
    """``log p(row[t+1] | row[:t+1])`` over ALL 26 tokens, float64. Each proper prefix is run through the native model on its own: no
    padding, no mask, no shifted gather. Shares no indexing with the adapter."""
    terms = []
    for t in range(len(row) - 1):
        with torch.no_grad():
            last = model(input_ids=torch.tensor([row[:t + 1]]), use_cache=False).logits[0, -1].double()
        terms.append(float(last[row[t + 1]] - torch.logsumexp(last, dim=0)))
    return terms


def native_hidden(model, row):
    with torch.no_grad():
        return model.gpt_neox(input_ids=torch.tensor([row]), use_cache=False).last_hidden_state[0]


def reference_score(model, sequence):
    return sum(prefix_terms(model, row_of(sequence.heavy, sequence.light or "")))


class Spy:
    """Records every forward of one module (its kwargs and whether it was in training mode); optionally raises from the forward."""

    def __init__(self, module, fail=None):
        self.module, self.fail, self.calls, self.handle = module, fail, [], None

    def __enter__(self):
        self.handle = self.module.register_forward_pre_hook(self._record, with_kwargs=True)
        return self

    def __exit__(self, *exc):
        self.handle.remove()
        return False

    def _record(self, module, args, kwargs):
        self.calls.append({"training": module.training, "kwargs": dict(kwargs)})
        if self.fail is not None:
            raise self.fail


def flags(model):
    return {name: module.training for name, module in model.named_modules()}


def state_of(policy):
    return {name: tensor.detach().clone() for name, tensor in policy.model.state_dict().items()}


def same_state(left, right):
    return left.keys() == right.keys() and all(torch.equal(left[key], right[key]) for key in left)


PAIRED = AntibodySequence("AR", "C")
HEAVY_ONLY = AntibodySequence("RA")
MIXED = [AntibodySequence("ACDEFGHIKL", "MNPQRSTVWY"), AntibodySequence("RA"), AntibodySequence("QQQQ", "YY")]    # lengths 22, 4, 8
AT_CAP = AntibodySequence("ACDEFGHIKL" * 4, "MNPQRSTVWY" * 2 + "AC")                                          # 2 + 40 + 22 = 64
OVER_CAP = AntibodySequence("ACDEFGHIKL" * 4 + "A", "MNPQRSTVWY" * 2 + "AC")                                   # 65


# -- exact autoregressive scoring ------------------------------------------------------------------------------------------------

def test_the_hand_written_rows_are_the_documented_serialisation():
    assert row_of("AR", "C") == [23, 1, 2, 6, 24] and row_of("RA") == [23, 2, 1, 24]


@pytest.mark.parametrize("sequence,row,sites", [
    (PAIRED, [23, 1, 2, 6, 24], ((H, 0), (L, 0))),
    (HEAVY_ONLY, [23, 2, 1, 24], ((H, 1),)),
], ids=["paired", "heavy_only"])
def test_exact_ar_is_the_summed_26_way_log_likelihood_of_the_whole_serialisation(sequence, row, sites):
    """Wrong shifting, an inserted separator, stopping at R, dropping the terminal term, site-only scoring, canonical renormalisation
    and length averaging each give another number on this fixture (see the discrimination test)."""
    model = tiny_model()
    policy = make_policy(model)
    expected = sum(prefix_terms(model, row))
    with Spy(model) as spy:
        default = policy.score_sequences([sequence])
    assert spy.calls[0]["kwargs"]["input_ids"].tolist() == [row]               # the model really saw 1 .. 2, no separator
    explicit = policy.score_sequences([sequence], mode=ScoringMode.EXACT_AR)
    annotated = policy.score_sequences([dataclasses.replace(sequence, edit_sites=sites)])
    assert default.values == explicit.values == annotated.values                # valid edit sites are metadata
    assert default.values[0] == pytest.approx(expected, abs=1e-4)
    assert default.mode is ScoringMode.EXACT_AR and default.direction is ScoreDirection.HIGHER_IS_BETTER and default.calls == 1
    assert "26-token" in default.detail and isinstance(default.values[0], float) and math.isfinite(default.values[0])


def test_the_fixture_distinguishes_the_plausible_wrong_scores():
    model = tiny_model()
    row = [23, 1, 2, 6, 24]
    terms = prefix_terms(model, row)
    full = sum(terms)
    with torch.no_grad():
        spread = model(input_ids=torch.tensor([row]), use_cache=False).logits[0].double().std()
    assert float(spread) > 1.0                                                    # genuinely nonuniform logits

    def twenty_way(t):
        with torch.no_grad():
            last = model(input_ids=torch.tensor([row[:t + 1]]), use_cache=False).logits[0, -1].double()
        return float(last[row[t + 1]] - torch.logsumexp(last[CANONICAL_IDS], dim=0))

    wrong = {
        "dropped terminal term": sum(terms[:-1]),
        "stopped at R": sum(terms[:2]),
        "length average": full / len(terms),
        "inserted separator": sum(prefix_terms(model, [23, 1, 2, 25, 6, 24])),
    }
    for label, value in wrong.items():
        assert abs(value - full) > 1e-2, label
    assert abs(sum(twenty_way(t) for t in range(3)) - sum(terms[:3])) > 1e-3        # a 20-way softmax is another model


def test_unequal_rows_score_the_same_batched_singly_reversed_and_in_chunks():
    model = tiny_model()
    policy = make_policy(model)
    expected = [reference_score(model, sequence) for sequence in MIXED]
    batched = policy.score_sequences(MIXED)
    assert batched.calls == 3 and list(batched.values) == pytest.approx(expected, abs=5e-4)
    singles = [policy.score_sequences([sequence]).values[0] for sequence in MIXED]
    reverse = policy.score_sequences(MIXED[::-1]).values[::-1]
    chunked = make_policy(model, score_batch_size=2).score_sequences(MIXED).values
    unchunked = make_policy(model, score_batch_size=None).score_sequences(MIXED).values
    for got in (singles, reverse, chunked, unchunked):
        assert list(got) == pytest.approx(expected, abs=5e-4)
    assert len({round(value, 3) for value in expected}) == 3                       # the three rows really are different numbers


def test_the_model_receives_right_padded_ids_the_exact_mask_and_no_cache():
    """Causal right-padding hides an omitted mask from a parity test, so the mask is read at the model boundary."""
    model = tiny_model()
    policy = make_policy(model)
    lengths, expected_mask = [22, 4, 8], torch.tensor([[1] * n + [0] * (22 - n) for n in (22, 4, 8)])
    with Spy(model) as scoring:
        policy.score_sequences(MIXED)
    with Spy(model.gpt_neox) as representing:
        policy.representation(MIXED)
    for call in (scoring.calls[0]["kwargs"], representing.calls[0]["kwargs"]):
        assert torch.equal(call["attention_mask"].long(), expected_mask) and call["use_cache"] is False
        ids = call["input_ids"]
        assert ids[1, :4].tolist() == row_of("RA") and ids[1, 4:].eq(0).all() and ids[2, 8:].eq(0).all()
        assert [int(ids.size(0)), int(ids.size(1))] == [3, max(lengths)]


# -- representation ------------------------------------------------------------------------------------------------------------

def test_representation_is_anchored_to_the_unpadded_native_backbone_states():
    model = tiny_model()
    policy = make_policy(model)
    pooled, per_residue = policy.representation(MIXED), policy.representation(MIXED, per_residue=True)
    assert pooled.shape == (3, HIDDEN) and pooled.device == next(model.parameters()).device and len(per_residue) == 3
    for index, sequence in enumerate(MIXED):
        row = row_of(sequence.heavy, sequence.light or "")
        hidden = native_hidden(model, row)
        torch.testing.assert_close(pooled[index], hidden.mean(0), atol=1e-5, rtol=1e-4)                   # both sentinels, own length
        assert per_residue[index].shape == (len(sequence.heavy) + len(sequence.light or ""), HIDDEN)
        torch.testing.assert_close(per_residue[index], hidden[1:len(row) - 1], atol=1e-5, rtol=1e-4)      # biological residue order
        assert not torch.allclose(pooled[index], hidden[1:-1].mean(0), atol=1e-4)                         # sentinels are in the pool
        single = policy.representation([sequence])[0]
        torch.testing.assert_close(single, pooled[index], atol=1e-5, rtol=1e-4)                           # no batch-partner dependence
    reverse = policy.representation(MIXED[::-1]).flip(0)
    torch.testing.assert_close(reverse, pooled, atol=1e-5, rtol=1e-4)


@pytest.mark.parametrize("operation", ["score", "pooled", "per_residue"])
def test_training_flags_are_restored_per_module_after_success_and_after_a_forward_failure(operation):
    model = tiny_model()
    policy = make_policy(model)
    model.train()
    model.gpt_neox.layers[0].eval()
    model.gpt_neox.final_layer_norm.eval()
    before = flags(model)
    assert set(before.values()) == {True, False}                                   # genuinely mixed flags
    run = {"score": lambda: policy.score_sequences(MIXED), "pooled": lambda: policy.representation(MIXED),
           "per_residue": lambda: policy.representation(MIXED, per_residue=True)}[operation]
    target = model if operation == "score" else model.gpt_neox
    with Spy(target) as spy:
        run()
    assert spy.calls and all(not call["training"] for call in spy.calls) and flags(model) == before
    with Spy(target, fail=RuntimeError("boom")):
        with pytest.raises(RuntimeError, match="boom"):
            run()
    assert flags(model) == before


# -- boundary and refusals -----------------------------------------------------------------------------------------------------

def test_the_position_cap_is_inclusive_and_overflow_is_refused_before_any_forward():
    model = tiny_model()
    policy = make_policy(model)
    assert policy.max_positions == LIMIT == 64
    assert math.isfinite(policy.score_sequences([AT_CAP]).values[0])                # 64 positions: exactly the cap
    assert policy.representation([AT_CAP], per_residue=True)[0].shape == (62, HIDDEN)
    assert policy.representation([AT_CAP]).shape == (1, HIDDEN)
    operations = [lambda batch: policy.score_sequences(batch), lambda batch: policy.representation(batch),
                  lambda batch: policy.representation(batch, per_residue=True)]
    for run in operations:
        with Spy(model) as outer, Spy(model.gpt_neox) as inner:
            with pytest.raises(ValueError, match="positions"):
                run([MIXED[1], OVER_CAP])                                           # the offender is SECOND, after a valid row
        assert outer.calls == [] and inner.calls == []


def test_a_tightened_cap_is_enforced_and_a_looser_or_malformed_cap_is_refused():
    model = tiny_model()
    tight = make_policy(model, max_positions=10)
    assert math.isfinite(tight.score_sequences([AntibodySequence("ACDEFGHI")]).values[0])         # 2 + 8 = 10
    with pytest.raises(ValueError, match="positions"):
        tight.score_sequences([AntibodySequence("ACDEFGHIK")])                                   # 11
    assert make_policy(model, max_positions=LIMIT).max_positions == LIMIT
    for bad in (0, -1, True, 1.5, "10", LIMIT + 1):
        with pytest.raises(ValueError):
            make_policy(model, max_positions=bad)


@pytest.mark.parametrize("operation", ["score", "pooled", "per_residue"])
@pytest.mark.parametrize("bad", [
    AntibodySequence("AR", "C", edit_spans=((H, 0, 1),)),
    AntibodySequence("AR", "C", condition=Condition(FAMILIES[0], BINS[0], "some_assay")),
], ids=["edit_spans", "condition"])
def test_a_condition_or_an_edit_span_is_refused_for_the_whole_batch_before_any_forward(bad, operation):
    model = tiny_model()
    policy = make_policy(model)
    run = {"score": policy.score_sequences, "pooled": policy.representation,
           "per_residue": lambda batch: policy.representation(batch, per_residue=True)}[operation]
    assert run([PAIRED]) is not None                                                # positive control: the valid row alone succeeds
    with Spy(model) as outer, Spy(model.gpt_neox) as inner:
        with pytest.raises(UnsupportedCapability):
            run([PAIRED, bad])
    assert outer.calls == [] and inner.calls == []


def test_the_mode_is_resolved_before_the_batch_is_read():
    policy = make_policy()
    for batch in ([], [PAIRED]):
        with pytest.raises(UnsupportedCapability):
            policy.score_sequences(batch, mode=ScoringMode.MASKED_PLL)
        for raw in ("exact_ar", 3, object()):
            with pytest.raises(ValueError):
                policy.score_sequences(batch, mode=raw)                             # a raw string never names a mode
    assert policy.score_sequences([PAIRED], mode=None).mode is ScoringMode.EXACT_AR


def test_empty_batches_run_no_forward_and_keep_their_shapes():
    model = tiny_model()
    policy = make_policy(model)
    with Spy(model) as outer, Spy(model.gpt_neox) as inner:
        scored = policy.score_sequences([])
        pooled, rows = policy.representation([]), policy.representation([], per_residue=True)
    assert scored.values == () and scored.calls == 0 and scored.mode is ScoringMode.EXACT_AR
    assert pooled.shape == (0, HIDDEN) and pooled.device == next(model.parameters()).device and rows == []
    assert outer.calls == [] and inner.calls == []


def test_malformed_inputs_are_refused():
    policy = make_policy()
    for bad in ("AR", ["AR"], [PAIRED, "AR"]):
        with pytest.raises(ValueError):
            policy.score_sequences(bad)
        with pytest.raises(ValueError):
            policy.representation(bad)
    with pytest.raises(ValueError):
        policy.representation([PAIRED], per_residue=1)
    with pytest.raises(TypeError):
        policy.sample("AR")                                                          # sample() is implemented: a string is no template
    with pytest.raises(ValueError):
        pg.PIgGenPolicy(torch.nn.Linear(2, 2), dict(VOCAB))
    with pytest.raises(ValueError):
        pg.PIgGenPolicy(tiny_model(), {**VOCAB, "A": 99})


# -- declared capabilities, identity and the registry entry ----------------------------------------------------------------------

def test_declared_capabilities_vocabulary_lineage_and_identity_fields():
    model = tiny_model()
    policy = make_policy(model)
    assert policy.name == "piggen"
    assert policy.capabilities == PolicyCapabilities(
        family="ar_causal", default_scoring_mode=ScoringMode.EXACT_AR, supports_exact_logprob=True, supports_bf16=False,
        supports_conditions=False, supports_paired=True, supports_variable_length=True, supports_sampling=True,
        supports_representation=True)
    assert policy.condition_vocabulary() == {"conditioned": False, "families": [], "bins": [], "assays": []}
    assert policy.lineage == ModelLineage()
    identity = policy.identity()
    assert identity["policy"] == "piggen" and identity["capabilities"]["supports_conditions"] is False
    assert identity["condition_vocabulary_sha256"] == digest(unconditioned_vocabulary())
    assert identity["state_sha256"] == state_tensors_digest(model.state_dict()) == policy.state_sha256() == policy.weight_fingerprint()
    assert identity["effective_config_sha256"] == digest(identity["effective_config"])
    for refused in (ModelLineage(adapter_kind="lora"), ModelLineage(adapter_kind="reft"), ModelLineage(merged_from_lora=True)):
        with pytest.raises(ValueError):
            make_policy(model, lineage=refused)
    assert make_policy(model, lineage=ModelLineage(stage="midtrained", adapter_kind="full")).lineage.stage == "midtrained"


def test_the_registry_metadata_for_piggen_matches_the_live_capabilities():
    spec, capabilities = registry.get_backbone_spec("piggen"), make_policy().capabilities
    assert (spec.family, spec.default_scoring_mode) == (capabilities.family, capabilities.default_scoring_mode.value)


def test_identity_binds_weights_config_cap_vocabulary_and_executed_rotary_state():
    base = make_policy(tiny_model(0))
    other_weights = make_policy(tiny_model(1))
    assert other_weights.identity()["state_sha256"] != base.identity()["state_sha256"]
    assert other_weights.identity()["effective_config_sha256"] == base.identity()["effective_config_sha256"]     # same architecture
    tighter = make_policy(tiny_model(0), max_positions=32)
    assert tighter.identity()["state_sha256"] == base.identity()["state_sha256"]
    assert tighter.identity()["effective_config_sha256"] != base.identity()["effective_config_sha256"]
    swapped = {**VOCAB, "B": VOCAB["Z"], "Z": VOCAB["B"]}                                                   # two ids no residue uses
    reordered = pg.PIgGenPolicy(tiny_model(0), swapped)
    assert reordered.identity()["state_sha256"] == base.identity()["state_sha256"]
    assert reordered.identity()["effective_config_sha256"] != base.identity()["effective_config_sha256"]


def test_a_nonpersistent_rotary_buffer_is_part_of_the_config_and_a_derived_cache_is_not():
    model = tiny_model()
    policy = make_policy(model)
    persistent = set(model.state_dict())
    frequencies = [name for name, _ in model.named_buffers() if name not in persistent and name.endswith("inv_freq")]
    if not frequencies:
        pytest.skip("this transformers build keeps no rotary frequency buffer outside the state dict")
    before = policy.identity()
    model.gpt_neox.register_buffer("cos_cached", torch.ones(3), persistent=False)               # incidental cache occupancy
    cached = policy.identity()
    model.gpt_neox.cos_cached.mul_(7.0)
    assert policy.identity() == before == cached
    with torch.no_grad():
        dict(model.named_buffers())[frequencies[0]].mul_(1.5)
    after = policy.identity()
    assert after["state_sha256"] == before["state_sha256"] and after["effective_config_sha256"] != before["effective_config_sha256"]


def test_scoring_and_representation_leave_the_identity_unchanged_and_the_config_is_detached():
    policy = make_policy()
    before = policy.identity()
    policy.score_sequences(MIXED)
    policy.representation(MIXED)
    assert policy.identity() == before
    config = policy.effective_config()
    config["max_positions"], config["token_map"]["A"] = 1, 99
    identity = policy.identity()
    identity["effective_config"]["position_limit"] = 1
    assert policy.effective_config()["max_positions"] == LIMIT and policy.vocab["A"] == VOCAB["A"]
    assert policy.identity() == before


def test_a_config_that_the_executed_modules_contradict_is_rejected_not_described():
    model = tiny_model()
    policy = make_policy(model)
    declared = model.config.num_hidden_layers
    model.config.num_hidden_layers = declared + 1
    try:
        with pytest.raises(ValueError, match="num_hidden_layers"):
            policy.identity()
    finally:
        model.config.num_hidden_layers = declared
    assert policy.identity()["effective_config_sha256"]


# -- checkpoints ---------------------------------------------------------------------------------------------------------------

def test_a_checkpoint_snapshot_is_independent_of_the_live_model():
    source = make_policy(tiny_model(0))
    tensors, meta = source.checkpoint_state()
    assert meta["format"] == "piggen-policy/1" and meta["policy"] == "piggen" and meta["lineage"] == ModelLineage().document()
    assert meta["condition_vocabulary"] == unconditioned_vocabulary() and meta["state_sha256"] == source.state_sha256()
    assert meta["effective_config_sha256"] == digest(meta["effective_config"]) and meta["base_provenance"] == source.provenance
    assert all(tensor.device.type == "cpu" for tensor in tensors.values())
    with torch.no_grad():
        source.model.embed_out.weight.add_(1.0)
    assert state_tensors_digest(tensors) == meta["state_sha256"] != source.state_sha256()


def test_a_checkpoint_loads_into_a_differently_initialised_compatible_receiver(tmp_path):
    source, receiver = make_policy(tiny_model(0)), make_policy(tiny_model(1))
    assert not same_state(state_of(source), state_of(receiver)) and source.identity() != receiver.identity()
    tensors, meta = source.checkpoint_state()
    returned = receiver.load_checkpoint_state(tensors, meta)
    assert returned == meta and returned is not meta
    assert same_state(state_of(receiver), state_of(source)) and receiver.identity() == source.identity()
    assert receiver.score_sequences(MIXED) == source.score_sequences(MIXED)
    assert torch.equal(receiver.representation(MIXED), source.representation(MIXED))
    path, later = tmp_path / "piggen.pt", make_policy(tiny_model(2))                    # and through a real file (weights_only load)
    source.save_checkpoint(path)
    assert later.load_checkpoint(path)["format"] == "piggen-policy/1"
    assert same_state(state_of(later), state_of(source)) and later.identity() == source.identity()


def _last(tensors):
    return list(tensors)[-1]


def _redigest(tensors, meta):
    meta["state_sha256"] = state_tensors_digest(tensors)


def _resize(tensors, meta):
    tensors[_last(tensors)] = torch.zeros(7)
    _redigest(tensors, meta)


def _retype(tensors, meta):
    tensors[_last(tensors)] = tensors[_last(tensors)].double()
    _redigest(tensors, meta)


def _extra_key(tensors, meta):
    tensors["extra.weight"] = torch.zeros(1)
    _redigest(tensors, meta)


def _drop_key(tensors, meta):
    del tensors[_last(tensors)]
    _redigest(tensors, meta)


def _non_finite(tensors, meta):
    tensors[_last(tensors)] = tensors[_last(tensors)].clone()
    tensors[_last(tensors)].view(-1)[0] = float("nan")
    _redigest(tensors, meta)


def _config_cap(tensors, meta):
    meta["effective_config"]["max_positions"] = 32
    meta["effective_config_sha256"] = digest(meta["effective_config"])                   # self-consistent, but not this receiver's


CHECKPOINT_FAULTS = {
    "format": (lambda t, m: m.update(format="piggen-policy/2"), "format"),
    "policy_name": (lambda t, m: m.update(policy="dplm"), "policy"),
    "provenance": (lambda t, m: m["base_provenance"].update(verified=True), "provenance"),
    "lineage": (lambda t, m: m["lineage"].update(stage="posttrained"), "lineage"),
    "vocabulary": (lambda t, m: m["condition_vocabulary"].update(conditioned=True), "vocabulary"),
    "config_cap": (_config_cap, "effective config is not this policy's"),
    "config_stale_digest": (lambda t, m: m["effective_config"].update(max_positions=32), "recorded digest"),
    "config_digest": (lambda t, m: m.update(effective_config_sha256="0" * 64), "recorded digest"),
    "payload_digest": (lambda t, m: m.update(state_sha256="f" * 64), "payload digest"),
    "tampered_tensor": (lambda t, m: t[_last(t)].add_(1.0), "payload digest"),
    "late_key_missing": (_drop_key, "missing"),
    "extra_key": (_extra_key, "unexpected"),
    "late_shape": (_resize, "shape"),
    "late_dtype": (_retype, "dtype"),
    "non_tensor": (lambda t, m: t.update({_last(t): 3.0}), "not a tensor"),
    "non_finite": (_non_finite, "non-finite"),
    "unknown_metadata_field": (lambda t, m: m.update(surprise=1), "fields"),
}


@pytest.mark.parametrize("fault", sorted(CHECKPOINT_FAULTS))
def test_a_corrupt_checkpoint_is_refused_before_any_receiver_tensor_changes(fault):
    edit, pattern = CHECKPOINT_FAULTS[fault]
    source = make_policy(tiny_model(0))
    tensors, meta = source.checkpoint_state()
    control = make_policy(tiny_model(3))                                                  # positive control: the pristine payload loads
    control.load_checkpoint_state({k: v.clone() for k, v in tensors.items()}, copy.deepcopy(meta))
    assert same_state(state_of(control), state_of(source))
    receiver = make_policy(tiny_model(2))
    before, identity_before = state_of(receiver), receiver.identity()
    edit(tensors, meta)
    with pytest.raises(ValueError, match=re.escape(pattern)):
        receiver.load_checkpoint_state(tensors, meta)
    assert same_state(state_of(receiver), before) and receiver.identity() == identity_before


def test_a_checkpoint_made_under_a_tighter_cap_is_not_loadable_into_a_default_receiver():
    tight = make_policy(tiny_model(0), max_positions=32)
    tensors, meta = tight.checkpoint_state()
    receiver = make_policy(tiny_model(1))
    before = state_of(receiver)
    with pytest.raises(ValueError, match="effective config"):
        receiver.load_checkpoint_state(tensors, meta)
    assert same_state(state_of(receiver), before)
    assert make_policy(tiny_model(1), max_positions=32).load_checkpoint_state(tensors, meta)["format"] == "piggen-policy/1"


# -- the frozen reference ------------------------------------------------------------------------------------------------------

def test_the_frozen_reference_is_an_independent_eval_mode_non_trainable_copy():
    policy = make_policy(tiny_model(), max_positions=40, lineage=ModelLineage(stage="midtrained"))
    policy.model.train()
    reference = policy.frozen_reference()
    assert isinstance(reference, pg.PIgGenPolicy) and reference is not policy and reference.model is not policy.model
    assert reference.identity() == policy.identity() and reference.score_sequences(MIXED) == policy.score_sequences(MIXED)
    assert reference.max_positions == 40 and reference.lineage == policy.lineage
    assert not any(module.training for module in reference.model.modules()) and policy.model.training
    assert all(not parameter.requires_grad for parameter in reference.model.parameters())
    assert all(parameter.requires_grad for parameter in policy.model.parameters())
    storage = lambda model: {tensor.data_ptr() for tensor in (*model.parameters(), *model.buffers()) if tensor.numel()}   # noqa: E731
    assert storage(reference.model).isdisjoint(storage(policy.model))
    assert reference.vocab is not policy.vocab and reference.model.config is not policy.model.config

    reference_state, reference_scores, reference_identity = reference.state_sha256(), reference.score_sequences(MIXED), reference.identity()
    with torch.no_grad():
        policy.model.embed_out.weight.add_(0.5)
    policy.model.config.initializer_range = 0.5
    assert reference.state_sha256() == reference_state and reference.score_sequences(MIXED) == reference_scores
    assert reference.identity() == reference_identity and reference.model.config.initializer_range != 0.5
    assert policy.state_sha256() != reference_state

    policy_state = policy.state_sha256()
    with torch.no_grad():
        reference.model.embed_out.weight.add_(0.25)
    reference.vocab["A"], reference.provenance["verified"] = 99, True
    assert policy.state_sha256() == policy_state and policy.vocab["A"] == VOCAB["A"] and policy.provenance["verified"] is False


# -- the offline loader --------------------------------------------------------------------------------------------------------

def tokenizer_document(vocab=None):
    return {"version": "1.0", "added_tokens": [{"id": 0, "content": "<PAD>", "special": True}],
            "model": {"type": "BPE", "merges": [], "vocab": dict(VOCAB if vocab is None else vocab)}}


def write_json(path, document):
    path.write_text(json.dumps(document, indent=2), encoding="utf-8")


def write_release(directory, model, *, config=None, tokenizer=None):
    """A complete seven-file release in ``directory`` (the layout the loader expects), built from ``model``'s own state."""
    safetensors_torch = pytest.importorskip("safetensors.torch")
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "README.md").write_text("fixture release\n", encoding="utf-8")
    write_json(directory / "config.json", TINY_CONFIG if config is None else config)
    write_json(directory / "generation_config.json", {"bos_token_id": 0, "eos_token_id": 2})
    write_json(directory / "special_tokens_map.json", {"pad_token": "<PAD>"})
    write_json(directory / "tokenizer.json", tokenizer_document() if tokenizer is None else tokenizer)
    write_json(directory / "tokenizer_config.json", {"tokenizer_class": "PreTrainedTokenizerFast"})
    state = {key: value.detach().clone().contiguous() for key, value in model.state_dict().items()}
    safetensors_torch.save_file(state, str(directory / "model.safetensors"))
    return directory


def pin_manifest(monkeypatch, path, directory, *, revision=None, drop=None):
    """A CONTROLLED test pin for ``directory``'s files, in the tracked manifest's shape; the loader is pointed at it."""
    entries = [{"relative_path": f"piggen/{name}", "sha256": hashlib.sha256((directory / name).read_bytes()).hexdigest(),
                "size_bytes": len((directory / name).read_bytes())} for name in pg.RELEASE_FILES if name != drop]
    write_json(path, {"dataset_name": "piggen_backbone", "files": entries, "schema_version": "1",
                      "release_version": pg.PIGGEN_REVISION if revision is None else revision})
    monkeypatch.setattr(pg, "PIGGEN_MANIFEST_PATH", path)


def edit_json(path, edit):
    document = json.loads(path.read_text(encoding="utf-8"))
    edit(document)
    write_json(path, document)


def edit_state(directory, edit):
    """Rewrite ``model.safetensors`` with ``edit`` applied. Read from bytes (not ``load_file``), so no memory map keeps the file open
    while it is overwritten (Windows refuses to replace a mapped file)."""
    safetensors_torch = pytest.importorskip("safetensors.torch")
    path = directory / "model.safetensors"
    state = dict(safetensors_torch.load(path.read_bytes()))
    edit(state)
    safetensors_torch.save_file(state, str(path))


class ConstructionCounter:
    """Stands in for ``transformers.GPTNeoXForCausalLM`` and counts how many native models the loader built."""

    def __init__(self, real):
        self.real, self.count = real, 0

    def __call__(self, config):
        self.count += 1
        return self.real(config)


@pytest.fixture
def release(tmp_path, monkeypatch):
    model = tiny_model(0)
    directory = write_release(tmp_path / "release", model)
    pin_manifest(monkeypatch, tmp_path / "manifest.json", directory)
    return directory, model


@pytest.fixture
def construction(monkeypatch):
    transformers = pytest.importorskip("transformers")
    counter = ConstructionCounter(transformers.GPTNeoXForCausalLM)
    monkeypatch.setattr(transformers, "GPTNeoXForCausalLM", counter)
    return counter


def test_the_tracked_manifest_pins_the_audited_revision_and_all_seven_files():
    pins, manifest_sha = pg._load_release_pins()
    assert set(pins) == {"README.md", "config.json", "generation_config.json", "model.safetensors", "special_tokens_map.json",
                         "tokenizer.json", "tokenizer_config.json"} and len(manifest_sha) == 64
    assert pins["model.safetensors"] == (88395416, "4fac8e89ae5abb432e29c3af2ca5176da6b6bbeef64ea6847bd51393180918bd")
    assert pg.PIGGEN_REVISION == "0e5c4ed4e4c6bed0a0c7e56ad6fa24c63ed56023" and pg.PIGGEN_PARAMETERS == 22097408


def test_the_loader_round_trips_a_verified_release_into_the_source_models_scores(release, construction):
    directory, model = release
    loaded = pg.load_pinned_piggen(directory, expect_architecture=False)
    assert construction.count == 1
    assert same_state({k: v.clone() for k, v in loaded.model.state_dict().items()}, {k: v.clone() for k, v in model.state_dict().items()})
    assert loaded.vocab == VOCAB and not loaded.model.training and loaded.model.config.model_type == "gpt_neox"
    provenance = loaded.provenance
    assert provenance["verified"] is True and provenance["revision"] == pg.PIGGEN_REVISION and set(provenance["files"]) == set(pg.RELEASE_FILES)
    assert provenance["weights_sha256"] == hashlib.sha256((directory / "model.safetensors").read_bytes()).hexdigest()
    policy = pg.PIgGenPolicy(loaded.model, loaded.vocab, provenance=provenance)
    assert list(policy.score_sequences(MIXED).values) == pytest.approx(list(make_policy(model).score_sequences(MIXED).values), abs=1e-6)
    assert policy.identity()["effective_config"]["base_provenance"]["verified"] is True


def test_ordinary_metadata_files_beside_the_weights_are_allowed(release):
    directory, _ = release
    for name in ("notes.txt", "manifest.json", "LICENSE", ".gitattributes"):
        (directory / name).write_text("metadata\n", encoding="utf-8")
    assert pg.load_pinned_piggen(directory, expect_architecture=False).provenance["verified"] is True


TOKENIZER_FAULTS = {
    "merge": (lambda m: m["merges"].append(["A", "C"]), "merges"),
    "model_type": (lambda m: m.update(type="WordPiece"), "BPE"),
    "residue_R": (lambda m: m["vocab"].update(R=m["vocab"]["N"], N=m["vocab"]["R"]), "'R' must have id 2"),
    "pad": (lambda m: m["vocab"].update({"<PAD>": 1, "A": 0}), "'<PAD>' must have id 0"),
    "start_end_swapped": (lambda m: m["vocab"].update({"1": 24, "2": 23}), "must have id"),
    "missing_residue": (lambda m: m["vocab"].update({"X": m["vocab"].pop("W")}), "lacks canonical"),
    "duplicate_id": (lambda m: m["vocab"].update(W=m["vocab"]["Y"]), "distinct integers"),
    "id_gap": (lambda m: m["vocab"].update(Z=26), "distinct integers"),
    "string_id": (lambda m: m["vocab"].update(A="1"), "ids are integers"),
    "too_few_tokens": (lambda m: m["vocab"].pop("3"), "exactly 26"),
}


@pytest.mark.parametrize("fault", sorted(TOKENIZER_FAULTS))
def test_a_faulty_tokenizer_is_refused_before_any_model_is_built(fault, release, construction):
    directory, _ = release
    edit, pattern = TOKENIZER_FAULTS[fault]
    edit_json(directory / "tokenizer.json", lambda document: edit(document["model"]))
    with pytest.raises(ValueError, match=re.escape(pattern)):
        pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=False)
    assert construction.count == 0


CONFIG_FAULTS = {
    "bos_token_id": (lambda c: c.update(bos_token_id=3), "bos_token_id"),
    "bos_is_not_an_int": (lambda c: c.update(bos_token_id=False), "bos_token_id"),
    "eos_token_id": (lambda c: c.update(eos_token_id=24), "eos_token_id"),
    "architectures": (lambda c: c.update(architectures=["GPTNeoXModel"]), "architectures"),
    "model_type": (lambda c: c.update(model_type="gpt2"), "model_type"),
    "vocab_size": (lambda c: c.update(vocab_size=27), "vocab_size"),
}


@pytest.mark.parametrize("fault", sorted(CONFIG_FAULTS))
def test_a_faulty_config_is_refused_before_any_model_is_built(fault, release, construction):
    directory, _ = release
    edit, pattern = CONFIG_FAULTS[fault]
    edit_json(directory / "config.json", edit)
    with pytest.raises(ValueError, match=re.escape(pattern)):
        pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=False)
    assert construction.count == 0


RELEASE_FAULTS = {
    "num_hidden_layers": 3, "num_attention_heads": 4, "hidden_size": 512, "intermediate_size": 1024, "max_position_embeddings": 512,
    "hidden_dropout": 0.1, "attention_dropout": 0.1, "tie_word_embeddings": True, "rotary_pct": 0.5, "rotary_emb_base": 500,
    "layer_norm_eps": 1e-06, "hidden_act": "relu", "use_parallel_residual": False, "attention_bias": False,
    "rope_scaling": {"type": "linear", "factor": 2.0},
}


def test_the_release_config_passes_the_architecture_check_and_the_tiny_one_does_not():
    assert pg.validate_config_document(RELEASE_CONFIG, expect_architecture=True) is None
    assert pg.validate_config_document(TINY_CONFIG, expect_architecture=False) is None
    with pytest.raises(ValueError, match="num_hidden_layers"):
        pg.validate_config_document(TINY_CONFIG, expect_architecture=True)


@pytest.mark.parametrize("key", sorted(RELEASE_FAULTS))
def test_each_release_dimension_and_setting_is_enforced_before_any_model_is_built(key, tmp_path, construction):
    directory = tmp_path / "release"
    directory.mkdir()
    write_json(directory / "config.json", {**RELEASE_CONFIG, key: RELEASE_FAULTS[key]})
    write_json(directory / "tokenizer.json", tokenizer_document())
    (directory / "model.safetensors").write_bytes(b"\0")                                    # never reached
    with pytest.raises(ValueError, match=re.escape(key)):
        pg.load_pinned_piggen(directory, expect_architecture=True, verify_manifest=False)
    assert construction.count == 0


def test_a_tiny_release_is_refused_when_the_release_architecture_is_expected(release, construction):
    directory, _ = release
    with pytest.raises(ValueError, match="num_hidden_layers"):
        pg.load_pinned_piggen(directory, expect_architecture=True)
    assert construction.count == 0


STATE_FAULTS = {
    "missing_key": (lambda s: s.pop(list(s)[-1]), "missing"),
    "unexpected_key": (lambda s: s.update({"extra.weight": torch.zeros(1)}), "unexpected"),
    "dtype": (lambda s: s.update({"embed_out.weight": s["embed_out.weight"].double()}), "dtype"),
    "shape": (lambda s: s.update({"gpt_neox.embed_in.weight": torch.zeros(26, 16)}), "shape"),
}


@pytest.mark.parametrize("fault", sorted(STATE_FAULTS))
def test_a_native_state_that_does_not_match_the_architecture_is_refused(fault, release):
    directory, _ = release
    edit, pattern = STATE_FAULTS[fault]
    edit_state(directory, edit)
    with pytest.raises(ValueError, match=pattern):
        pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=False)


COMPETING = ["extra.safetensors", "EXTRA.SAFETENSORS", "model-00001-of-00002.SafeTensors", "model.safetensors.index.json",
             "Model.Safetensors.Index.JSON", "pytorch_model.bin", "Pytorch_Model.BIN", "pytorch_model.bin.index.json", "optimizer.PT",
             "weights.pth", "TF_MODEL.H5", "tf_model.h5.index.json", "tf_model-00001-of-00002.h5",
             "Flax_Model.msgpack", "flax_model.msgpack.index.json", "flax_model-00001-of-00002.msgpack",
             "adapter_config.json", "ADAPTER_CONFIG.JSON", "adapter_model.safetensors", "Adapter_Model.BIN"]


@pytest.mark.parametrize("verify", [False, True], ids=["unverified", "verified"])
@pytest.mark.parametrize("name", COMPETING)
def test_competing_weight_and_adapter_files_are_refused_before_anything_is_deserialised(name, verify, release, construction):
    directory, _ = release
    (directory / "model.safetensors").write_bytes(b"not a safetensors file")
    with pytest.raises(ValueError, match="cannot be deserialized"):                          # control: without the extra file it IS read
        pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=False)
    (directory / name).write_bytes(b"x")
    with pytest.raises(ValueError, match="unpinned weight or adapter"):
        pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=verify)
    assert construction.count == 1                                                           # only the control reached model construction


def test_the_only_permitted_weights_name_is_the_exact_case_sensitive_one(release):
    directory, _ = release
    (directory / "model.safetensors").rename(directory / "Model.safetensors")
    with pytest.raises(ValueError, match="unpinned weight or adapter"):
        pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=False)


def test_manifest_verification_catches_same_size_corruption_and_the_bypass_is_marked_unverified(release, construction):
    directory, _ = release
    weights = directory / "model.safetensors"
    data = bytearray(weights.read_bytes())
    data[-1] ^= 0x01                                                                          # same size, still a loadable float
    weights.write_bytes(bytes(data))
    with pytest.raises(ValueError, match="sha256"):
        pg.load_pinned_piggen(directory, expect_architecture=False)
    assert construction.count == 0
    loaded = pg.load_pinned_piggen(directory, expect_architecture=False, verify_manifest=False)
    assert loaded.provenance["verified"] is False and loaded.provenance["revision"] is None
    assert loaded.provenance["manifest_sha256"] is None and "UNVERIFIED" in loaded.provenance["verification"]
    assert loaded.provenance["weights_sha256"] == hashlib.sha256(bytes(data)).hexdigest()


def test_manifest_verification_covers_every_file_and_the_revision(release, monkeypatch, tmp_path, construction):
    directory, _ = release
    readme = directory / "README.md"
    readme.write_text("fixtuRe release\n", encoding="utf-8")                                  # same size, one letter changed
    with pytest.raises(ValueError, match="README.md has sha256"):
        pg.load_pinned_piggen(directory, expect_architecture=False)
    readme.write_text("fixture release\n!", encoding="utf-8")
    with pytest.raises(ValueError, match="README.md is"):
        pg.load_pinned_piggen(directory, expect_architecture=False)
    readme.write_text("fixture release\n", encoding="utf-8")
    assert pg.load_pinned_piggen(directory, expect_architecture=False).provenance["verified"] is True      # control
    (directory / "generation_config.json").unlink()
    with pytest.raises(FileNotFoundError):
        pg.load_pinned_piggen(directory, expect_architecture=False)
    write_json(directory / "generation_config.json", {"bos_token_id": 0, "eos_token_id": 2})
    pin_manifest(monkeypatch, tmp_path / "wrong_revision.json", directory, revision="0" * 40)
    with pytest.raises(ValueError, match="revision"):
        pg.load_pinned_piggen(directory, expect_architecture=False)
    pin_manifest(monkeypatch, tmp_path / "short.json", directory, drop="tokenizer_config.json")
    with pytest.raises(ValueError, match="lacks"):
        pg.load_pinned_piggen(directory, expect_architecture=False)
    assert construction.count == 1


def test_release_architecture_builds_exactly_the_pinned_parameter_count_and_loads_with_full_verification(tmp_path, monkeypatch):
    """Writes an ~88 MB release-sized file under ``tmp_path``. The count is a literal here, independent of ``pg.PIGGEN_PARAMETERS``."""
    pytest.importorskip("transformers")
    from transformers.models.gpt_neox.configuration_gpt_neox import GPTNeoXConfig
    from transformers.models.gpt_neox.modeling_gpt_neox import GPTNeoXForCausalLM
    with torch.random.fork_rng(devices=[]):
        model = GPTNeoXForCausalLM(GPTNeoXConfig.from_dict(copy.deepcopy(RELEASE_CONFIG))).float()
    assert sum(parameter.numel() for parameter in model.parameters()) == 22_097_408
    directory = write_release(tmp_path / "release", model, config=RELEASE_CONFIG)
    pin_manifest(monkeypatch, tmp_path / "manifest.json", directory)
    loaded = pg.load_pinned_piggen(directory)                                                  # the defaults: release architecture, verified
    assert loaded.provenance["parameters"] == 22_097_408 and loaded.provenance["verified"] is True
    assert loaded.provenance["expect_architecture"] is True and loaded.vocab == pg.PIGGEN_AUDITED_VOCABULARY
    assert same_state({k: v.clone() for k, v in loaded.model.state_dict().items()}, {k: v.clone() for k, v in model.state_dict().items()})
    policy = pg.PIgGenPolicy(loaded.model, loaded.vocab, provenance=loaded.provenance)
    assert policy.position_limit == policy.max_positions == 400 and math.isfinite(policy.score_sequences([PAIRED]).values[0])


def test_from_pretrained_dir_delegates_to_the_verified_loader_with_default_strictness(monkeypatch):
    model, calls = tiny_model(), []

    def fake_loader(weights_dir, **kwargs):
        calls.append((weights_dir, kwargs))
        return pg.PinnedPIgGen(model, dict(VOCAB), {"schema": pg.PROVENANCE_SCHEMA, "verified": True, "marker": 1})

    monkeypatch.setattr(pg, "load_pinned_piggen", fake_loader)
    policy = pg.PIgGenPolicy.from_pretrained_dir("somewhere", device="cpu", max_positions=16)
    assert calls == [("somewhere", {"device": "cpu"})]                                     # no bypass: architecture and manifest default on
    assert policy.model is model and policy.max_positions == 16 and policy.provenance["marker"] == 1
    for bad in ({"max_positions": 0}, {"score_batch_size": True}, {"lineage": ModelLineage(adapter_kind="lora")}):
        with pytest.raises(ValueError):
            pg.PIgGenPolicy.from_pretrained_dir("somewhere", **bad)
    assert len(calls) == 1                                                                 # refused before the weights were read


# -- O10: the real policy through the unconditioned audit ----------------------------------------------------------------------------

O10_SEQS = {
    "z": AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2))),
    "b": AntibodySequence("QVQLQESGPGLVKPSE", "EIVLTQSPG", edit_sites=((H, 5),)),
    "a": AntibodySequence("EVQLVESGGGLVQ", "DIVMTQSPDSLAV", edit_sites=((H, 4), (L, 6))),
    "h": AntibodySequence("EVQLLESGGGLVQPGG", edit_sites=((H, 7),)),                         # heavy-only; lengths 22, 27, 28, 18
}
O10_DRAWS = (0.1, 0.35, None, 0.6, 0.95)
O10_TABLES = {"colX": {"z": (True, True), "b": (False, False), "a": (True, False), "h": (False, True)},
              "colY": {"z": (False, True), "b": (True, False), "a": (False, False), "h": (True, True)}}


def ranked(scores, draws):
    """Books ``ranking[floor(draw * n)]`` over the descending ranking; an empty slot for a ``None`` draw."""
    order = sorted(scores, key=lambda key: -scores[key])
    return tuple(None if draw is None else order[math.floor(draw * len(order))] for draw in draws)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_the_real_policy_runs_the_request_blind_null_control_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(ua, "code_revision", lambda: {"git_commit": "0" * 40, "git_dirty": False})
    model = tiny_model()
    policy = make_policy(model)
    frame, directory = EligibleFrame.lock(O10_SEQS), tmp_path / "audit"
    with Spy(model) as spy:
        audit = run_unconditioned_audit(
            policy, frame, [AuditTarget("T1", "colX"), AuditTarget("T2", "colY")], mode=UnconditionedAuditMode.REQUEST_BLIND_NULL_CONTROL,
            scorer_call_budget=len(frame.ids), slot_budget=len(O10_DRAWS), draws=O10_DRAWS, selector=ranked,
            selector_spec={"name": "descending-rank-floor", "version": "1", "params": {}},
            assay_loader=lambda column: (column, O10_TABLES[column], {}), directory=directory)
    assert len(spy.calls) == 2                                                                # two request-blind passes, one chunk each
    expected = [reference_score(model, O10_SEQS[candidate]) for candidate in frame.ids]
    booked = list(ranked(dict(zip(frame.ids, expected)), O10_DRAWS))
    freezes = [read_json(directory / f"frozen_{index}.json") for index in range(2)]
    for freeze in freezes:
        provenance = freeze["provenance"]
        assert [row[0] for row in provenance["score_rows"]] == list(frame.ids) == ["z", "b", "a", "h"]       # frame order
        assert [row[1] for row in provenance["score_rows"]] == pytest.approx(expected, abs=5e-4)           # the independent oracle
        assert provenance["scoring"]["mode"] == "exact_ar" and provenance["scoring"]["direction"] == "higher_is_better"
        assert provenance["scoring"]["calls"] == provenance["scorer_calls"] == len(frame.ids)
        assert provenance["policy_conditioned"] is False and provenance["request_condition"] is None
        assert provenance["benchmark_grade"] is True and digest(provenance["model"]) == digest(policy.identity())
        assert freeze["bookings"] == booked
    assert freezes[0]["bookings"] == freezes[1]["bookings"] and freezes[0]["provenance"]["score_rows"] == freezes[1]["provenance"]["score_rows"]
    manifest = read_json(directory / "freeze_manifest.json")
    assert manifest["policy"] == json.loads(json.dumps(policy.identity())) and manifest["policy_identity_sha256"] == digest(manifest["policy"])
    assert manifest["policy_conditioned"] is False and manifest["condition_vocabulary"] == unconditioned_vocabulary()
    assert manifest["scoring_mode"] == "exact_ar" and manifest["benchmark_grade"] is True
    assert audit["mode"] == "request_blind_null_control" and audit["condition"] is None and audit["policy_conditioned"] is False
    assert audit["scoring_mode"] == "exact_ar" and audit["diagonal_minus_off_diagonal"] == {"requested_hits": 0, "joint_hits": 0, "distinct_joint_hits": 0}
    assert audit == verify_unconditioned_audit(directory)


# -- Astra R1 regression checks ------------------------------------------------------------------------------------------------------

def test_noncausal_model_is_refused_at_construction_scoring_representation_and_identity():
    """Bidirectional attention must NEVER silently emit a score labeled EXACT_AR or a causal policy identity."""
    model = tiny_model()
    model.config.is_causal = False
    with pytest.raises(ValueError, match="causal"):
        make_policy(model)

    pol = make_policy(tiny_model())
    pol.model.config.is_causal = False
    with pytest.raises(ValueError, match="causal"):
        pol.score_sequences([AntibodySequence("AR", "C")])
    with pytest.raises(ValueError, match="causal"):
        pol.representation([AntibodySequence("AR", "C")])
    with pytest.raises(ValueError, match="causal"):
        pol.identity()

    pol2 = make_policy(tiny_model())
    pol2.model.gpt_neox.layers[-1].attention.is_causal = False
    with pytest.raises(ValueError, match="causal"):
        pol2.score_sequences([AntibodySequence("AR", "C")])


def test_per_layer_attention_scaling_is_bound_in_effective_config_and_checkpoint_preflight():
    """Altering a layer's ``attention.scaling`` must move ``effective_config_sha256`` and block checkpoint transfer into an unmodified receiver."""
    src = make_policy(tiny_model(seed=0))
    dst = make_policy(tiny_model(seed=7))
    id_before = src.identity()
    src.model.gpt_neox.layers[-1].attention.scaling *= 0.5
    id_after = src.identity()
    assert id_after["effective_config_sha256"] != id_before["effective_config_sha256"]
    state, meta = src.checkpoint_state()
    dst_before = dst.state_sha256()
    with pytest.raises(ValueError, match="effective config"):
        dst.load_checkpoint_state(state, meta)
    assert dst.state_sha256() == dst_before


def test_release_manifest_crlf_and_lf_line_endings_produce_identical_provenance_and_compatible_checkpoints(tmp_path, monkeypatch):
    """Git CRLF vs LF checkout line endings in ``piggen_backbone.json`` must produce identical provenance and transferable checkpoints."""
    src_dir = tmp_path / "release"
    src_dir.mkdir()
    model = tiny_model(seed=1)
    from safetensors.torch import save_file
    cfg = model.config.to_dict()
    cfg["architectures"] = ["GPTNeoXForCausalLM"]
    (src_dir / "config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")
    (src_dir / "tokenizer.json").write_text(
        json.dumps({"model": {"type": "BPE", "vocab": pg.PIGGEN_AUDITED_VOCABULARY, "merges": []}}), encoding="utf-8"
    )
    save_file(model.state_dict(), str(src_dir / "model.safetensors"))
    for extra in pg.RELEASE_FILES:
        if not (src_dir / extra).exists():
            (src_dir / extra).write_text("{}", encoding="utf-8")

    entries = []
    for name in pg.RELEASE_FILES:
        raw = (src_dir / name).read_bytes()
        entries.append({"relative_path": f"piggen/{name}", "size_bytes": len(raw), "sha256": hashlib.sha256(raw).hexdigest()})
    doc = {"release_version": pg.PIGGEN_REVISION, "files": entries}

    lf_manifest = tmp_path / "manifest_lf.json"
    crlf_manifest = tmp_path / "manifest_crlf.json"
    lf_bytes = (json.dumps(doc, indent=2) + "\n").encode("utf-8")
    crlf_bytes = lf_bytes.replace(b"\n", b"\r\n")
    assert lf_bytes != crlf_bytes
    lf_manifest.write_bytes(lf_bytes)
    crlf_manifest.write_bytes(crlf_bytes)

    monkeypatch.setattr(pg, "PIGGEN_MANIFEST_PATH", lf_manifest)
    loaded_lf = pg.load_pinned_piggen(src_dir, expect_architecture=False, verify_manifest=True)
    monkeypatch.setattr(pg, "PIGGEN_MANIFEST_PATH", crlf_manifest)
    loaded_crlf = pg.load_pinned_piggen(src_dir, expect_architecture=False, verify_manifest=True)

    assert loaded_lf.provenance == loaded_crlf.provenance
    pol_lf = pg.PIgGenPolicy(loaded_lf.model, loaded_lf.vocab, provenance=loaded_lf.provenance)
    pol_crlf = pg.PIgGenPolicy(loaded_crlf.model, loaded_crlf.vocab, provenance=loaded_crlf.provenance)
    state, meta = pol_lf.checkpoint_state()
    pol_crlf.load_checkpoint_state(state, meta)
    assert pol_crlf.state_sha256() == pol_lf.state_sha256()


def test_tied_embedding_receiver_refuses_conflicting_checkpoint_aliases_before_write():
    """A tied-embedding receiver must refuse a checkpoint whose ``embed_in.weight`` and ``embed_out.weight`` disagree."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(11)
    cfg = GPTNeoXConfig(
        vocab_size=26, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, bos_token_id=0, eos_token_id=2, hidden_dropout=0.0, attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    model = GPTNeoXForCausalLM(cfg)
    model.tie_weights()
    assert model.embed_out.weight is model.gpt_neox.embed_in.weight
    pol = make_policy(model)
    before = pol.state_sha256()
    state, meta = pol.checkpoint_state()
    state["embed_out.weight"] = state["embed_out.weight"] + 1.0
    meta["state_sha256"] = pg.state_tensors_digest(state)
    with pytest.raises(ValueError, match="ties embed_in.weight and embed_out.weight"):
        pol.load_checkpoint_state(state, meta)
    assert pol.state_sha256() == before


def test_return_dict_false_on_native_model_still_scores_and_reads_representations():
    """Passing ``return_dict=True`` explicitly makes scoring and representation resilient to ``model.config.return_dict = False``."""
    ref = make_policy(tiny_model(seed=3))
    pol = make_policy(tiny_model(seed=3))
    pol.model.config.return_dict = False
    seq = AntibodySequence("AR", "C")
    assert pol.score_sequences([seq]).values == pytest.approx(ref.score_sequences([seq]).values, abs=1e-6)
    torch.testing.assert_close(pol.representation([seq]), ref.representation([seq]), atol=1e-6, rtol=1e-6)


def test_score_chunk_moves_mps_tensor_to_cpu_before_fp64_accumulation(monkeypatch):
    """Behaviorally verify that when ``masked`` reports ``device.type == 'mps'``, ``_score_chunk`` moves it to CPU BEFORE
    casting to ``torch.float64`` (calling ``.to(torch.float64)`` directly on an MPS tensor raises TypeError)."""
    pol = make_policy(tiny_model(seed=5))
    seq = AntibodySequence("AR", "C")
    expected = pol.score_sequences([seq]).values[0]
    real_where = torch.where
    cpu_calls = [0]

    class _FakeMpsTensor:
        device = type("_Dev", (), {"type": "mps"})()

        def __init__(self, inner: torch.Tensor):
            self._inner = inner

        def cpu(self):
            cpu_calls[0] += 1
            return self._inner

        def to(self, *args, **kwargs):
            if torch.float64 in args or kwargs.get("dtype") is torch.float64:
                raise TypeError("Cannot convert a MPS Tensor to float64 dtype as the MPS framework doesn't support float64")
            return self._inner.to(*args, **kwargs)

    monkeypatch.setattr(pg.torch, "where", lambda *a, **kw: _FakeMpsTensor(real_where(*a, **kw)))
    got = pol.score_sequences([seq]).values[0]
    assert cpu_calls[0] == 1
    assert got == pytest.approx(expected, abs=1e-12)


def test_replaced_backbone_with_noncausal_config_is_refused():
    """Setting ``model.gpt_neox.config.is_causal = False`` on a separately constructed backbone must be refused everywhere."""
    import copy
    model = tiny_model(seed=2)
    other_backbone = copy.deepcopy(model.gpt_neox)
    other_backbone.config.is_causal = False
    model.set_submodule("gpt_neox", other_backbone)
    assert getattr(model.config, "is_causal", True) is True and model.gpt_neox.config.is_causal is False
    with pytest.raises(ValueError, match="gpt_neox.config.is_causal"):
        make_policy(model)

    pol = make_policy(tiny_model(seed=2))
    pol.model.set_submodule("gpt_neox", copy.deepcopy(other_backbone))
    with pytest.raises(ValueError, match="gpt_neox.config.is_causal"):
        pol.score_sequences([AntibodySequence("AR", "C")])
    with pytest.raises(ValueError, match="gpt_neox.config.is_causal"):
        pol.representation([AntibodySequence("AR", "C")])
    with pytest.raises(ValueError, match="gpt_neox.config.is_causal"):
        pol.identity()


def test_untied_receiver_with_storage_aliased_embeddings_from_assign_true_is_refused_before_copy():
    """Loading a tied state_dict into an untied receiver with ``assign=True`` creates two distinct Parameter objects sharing
    storage; restoring an ordinary untied checkpoint must refuse BEFORE overwriting the receiver."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(13)
    tied_cfg = GPTNeoXConfig(
        vocab_size=26, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, bos_token_id=0, eos_token_id=2, hidden_dropout=0.0, attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    tied_src = GPTNeoXForCausalLM(tied_cfg)
    tied_src.tie_weights()

    untied_cfg = GPTNeoXConfig(
        vocab_size=26, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, bos_token_id=0, eos_token_id=2, hidden_dropout=0.0, attention_dropout=0.0,
        tie_word_embeddings=False,
    )
    receiver_model = GPTNeoXForCausalLM(untied_cfg)
    receiver_model.load_state_dict(tied_src.state_dict(), assign=True)
    assert receiver_model.embed_out.weight is not receiver_model.gpt_neox.embed_in.weight
    assert receiver_model.embed_out.weight.untyped_storage().data_ptr() == receiver_model.gpt_neox.embed_in.weight.untyped_storage().data_ptr()

    source = make_policy(GPTNeoXForCausalLM(untied_cfg))
    state, meta = source.checkpoint_state()
    receiver = make_policy(receiver_model)
    before = receiver.state_sha256()
    with pytest.raises(ValueError):
        receiver.load_checkpoint_state(state, meta)
    assert receiver.state_sha256() == before


def test_flat_packed_untied_parameters_preserve_identity_and_checkpoint_restore():
    """Disjoint slices of one flat buffer (``vector_to_parameters``) are untied and must keep identity and checkpoint restore working."""
    from torch.nn.utils import parameters_to_vector, vector_to_parameters
    model = tiny_model(seed=4)
    pol = make_policy(model)
    before_id = pol.identity()
    flat = parameters_to_vector(model.parameters()).detach().clone()
    # Rebind each parameter as a disjoint view into the single packed buffer (as FSDP/ZeRO/flat-param buffers do)
    offset = 0
    for parent_name, module in model.named_modules():
        for pname, param in list(module._parameters.items()):
            if param is None:
                continue
            n = param.numel()
            module._parameters[pname] = torch.nn.Parameter(flat[offset:offset + n].view_as(param), requires_grad=param.requires_grad)
            offset += n
    assert model.embed_out.weight.untyped_storage().data_ptr() == model.gpt_neox.embed_in.weight.untyped_storage().data_ptr()
    assert model.embed_out.weight.data_ptr() != model.gpt_neox.embed_in.weight.data_ptr()
    assert pol.identity() == before_id
    state, meta = pol.checkpoint_state()
    pol.load_checkpoint_state(state, meta)
    assert pol.identity() == before_id


def test_tied_assign_true_model_preserves_tie_and_identity_in_frozen_reference():
    """A tied model loaded via ``assign=True`` (distinct Parameter objects sharing elements) must yield a ``frozen_reference``
    whose embeddings remain tied and whose identity equals the source policy's."""
    from transformers import GPTNeoXConfig, GPTNeoXForCausalLM
    torch.manual_seed(17)
    cfg = GPTNeoXConfig(
        vocab_size=26, hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32,
        max_position_embeddings=32, bos_token_id=0, eos_token_id=2, hidden_dropout=0.0, attention_dropout=0.0,
        tie_word_embeddings=True,
    )
    src = GPTNeoXForCausalLM(cfg)
    src.tie_weights()
    dst = GPTNeoXForCausalLM(cfg)
    dst.load_state_dict(src.state_dict(), assign=True)
    pol = make_policy(dst)
    ref = pol.frozen_reference()
    assert ref.model.embed_out.weight is ref.model.gpt_neox.embed_in.weight
    assert ref.identity() == pol.identity()
