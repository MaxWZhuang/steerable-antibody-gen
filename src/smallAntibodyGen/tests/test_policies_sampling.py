"""``sample()`` through the policy boundary: the ``SampledSequences`` record, the shared request checks, Law 9 (only declared
sites change), the p-IgGen teacher-forced sampler and the DPLM monotone-unmasking sampler.

Contract. A request is judged BEFORE any forward or random draw (narrow types, no coercion). Every returned sequence keeps all fixed
residues, both chain lengths, ``light is None``, the template's ``edit_sites`` (same order), ``edit_spans == ()`` and ``condition``, and
takes at each edit site a residue its alphabet permits. p-IgGen reports ``log_probs`` (exact 26-way AR score) and ``proposal_log_probs``
(``sum log q`` of the distribution it actually drew from: allowed letters, temperature, nucleus). DPLM reports neither.

Oracles (none calls the code under test): p-IgGen probabilities come from running every prefix through the native model alone and
re-deriving ``q`` in float64 from its definition; the importance-weight tests use a hand-built causal LM whose conditionals give target
masses ``(0.03, 0.06)``, proposal ``(0.75, 0.25)``, weights ``(0.04, 0.24)`` and ``sum q*w = 0.09``; the DPLM tests re-derive the
categoricals from hand-written native token rows (``<cls> VH <eos> [<eos>] <cls> VL <eos>``), apply the documented selection rule
(descending max q, ties to the earlier serialised position) and read the real ``torch.multinomial`` arguments. Singleton alphabets
create exact confidence ties, so the tie-break is decided by the contract, not by random weights.

Boundary: tiny random CPU models only. Nothing here says anything about real p-IgGen/DPLM weights, calibration or biology. The
statistical checks use a fixed seed and 5-sigma tolerances. No fault-injection (mutant) run is recorded by this file.
"""
from __future__ import annotations

import contextlib
import dataclasses
import math
import random
import types

import numpy as np
import pytest
import torch

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition
from smallAntibodyGen.policies import AntibodySequence, ScoringMode, UnsupportedCapability
from smallAntibodyGen.policies import base as policy_base
from smallAntibodyGen.policies import piggen as pg
from smallAntibodyGen.policies.base import SampledSequences, canonical_categorical
from smallAntibodyGen.policies.dplm import DPLMPolicy

from test_dplm_policy import conditioned, randomise_tables
from test_policies_ablang2 import policy as ablang2_policy
from test_policies_dplm import A as REQUEST_A, B as REQUEST_B, SPEC, _Stub
from test_policies_piggen import VOCAB, flags, make_policy, prefix_terms, row_of, tiny_model

H, L = serial.HEAVY, serial.LIGHT
CANON = "ACDEFGHIKLMNPQRSTVWY"                                   # written out, not imported
LAYOUTS = ("single_eos", "legacy_double_eos")
BOTH = ("piggen", "dplm:single_eos")
ALL_KINDS = ("piggen", "dplm:single_eos", "dplm:legacy_double_eos")
HEAVY_TXT, LIGHT_TXT = "QVQLVESGGGLVQ", "DIQMTQSPSSLSA"          # 13 + 13 residues
#: DPLM native ids, read off the pinned 33-token vocabulary (<cls> <pad> <eos> <unk> L A G V S E R T I D P K Q N F Y M H W C ... <mask>).
NATIVE = {"L": 4, "A": 5, "G": 6, "V": 7, "S": 8, "E": 9, "R": 10, "T": 11, "I": 12, "D": 13, "P": 14, "K": 15, "Q": 16, "N": 17,
          "F": 18, "Y": 19, "M": 20, "H": 21, "W": 22, "C": 23}
CANON_NATIVE = [NATIVE[r] for r in CANON]
CANON_PIGGEN = [VOCAB[r] for r in CANON]
CLS, EOS, MASK = 0, 2, 32
NAN, INF = float("nan"), float("inf")

_SHARED: dict = {}


def build(kind, **kwargs):
    """A fresh tiny policy: ``piggen`` or ``dplm:<layout>`` (conditioned, randomised tables)."""
    if kind == "piggen":
        return make_policy(tiny_model(seed=0), **kwargs)
    model = conditioned(SPEC, seed=1, token_layout=kind.split(":")[1])
    randomise_tables(model, std=0.4, seed=7)
    return DPLMPolicy(model, **kwargs)


def shared(kind):
    """One policy per kind for READ-ONLY tests (hooks are always removed; nobody patches or trains these)."""
    if kind not in _SHARED:
        _SHARED[kind] = build(kind)
    return _SHARED[kind]


def native_of(policy):
    return policy.model if isinstance(policy, pg.PIgGenPolicy) else policy.model.native


@contextlib.contextmanager
def hooked(policy, hook):
    handle = native_of(policy).register_forward_pre_hook(hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@contextlib.contextmanager
def watch_forwards(policy):
    """``(batch, width)`` of every native forward."""
    seen = []
    with hooked(policy, lambda module, args, kwargs: seen.append(tuple((kwargs["input_ids"] if "input_ids" in kwargs else args[0]).shape))):
        yield seen


@contextlib.contextmanager
def fail_on_forward(policy, nth, error):
    count = [0]

    def hook(module, args, kwargs):
        count[0] += 1
        if count[0] == nth:
            raise error

    with hooked(policy, hook):
        yield


@contextlib.contextmanager
def tap_logits(model):
    """Every ``logits_native_ids`` call of a ConditionedDPLM: input tokens, condition indices and the logits returned (cloned)."""
    calls, real = [], model.logits_native_ids

    def wrapper(native_tokens, *, condition_indices=None):
        logits = real(native_tokens, condition_indices=condition_indices)
        calls.append({"tokens": native_tokens.detach().clone(), "logits": logits.detach().clone(),
                      "condition_indices": None if condition_indices is None else condition_indices.detach().clone()})
        return logits

    model.logits_native_ids = wrapper
    try:
        yield calls
    finally:
        del model.logits_native_ids


def spy_multinomial(monkeypatch):
    seen, real = [], torch.multinomial

    def spy(probs, *args, **kwargs):
        seen.append(probs.detach().clone())
        return real(probs, *args, **kwargs)

    monkeypatch.setattr(torch, "multinomial", spy)
    return seen


def global_rngs():
    numpy_state = np.random.get_state()
    return (random.getstate(), numpy_state[0], numpy_state[1].tolist(), numpy_state[2:], torch.default_generator.get_state().tolist())


@contextlib.contextmanager
def evaluating(module):
    saved = [(m, m.training) for m in module.modules()]
    module.eval()
    try:
        with torch.no_grad():
            yield
    finally:
        for m, flag in saved:
            m.training = flag


def letter_at(seq, site):
    return (seq.heavy if site[0] == H else seq.light)[site[1]]


def oracle_proposal(z, letters, temperature, top_p):
    """The 20 probabilities of the proposal from its definition: mask to ``letters``, divide by T, softmax, keep the smallest
    prefix (descending q, ties to the earlier canonical letter) reaching ``top_p``, renormalise. Float64, pure Python."""
    scaled = [v / temperature if CANON[i] in letters else None for i, v in enumerate(z)]
    peak = max(s for s in scaled if s is not None)
    weights = [0.0 if s is None else math.exp(s - peak) for s in scaled]
    q = [w / sum(weights) for w in weights]
    if top_p < 1.0:
        kept, mass = [], 0.0
        for i in sorted(range(20), key=lambda i: (-q[i], i)):
            assert abs(mass - top_p) > 1e-5, "the fixture sits on a nucleus boundary"
            if mass >= top_p:
                break
            kept.append(i)
            mass += q[i]
        total = sum(q[i] for i in kept)
        q = [q[i] / total if i in kept else 0.0 for i in range(20)]
    return q


def nucleus_midpoint(probs, keep):
    """A ``top_p`` that keeps exactly the ``keep`` likeliest letters, as far from both boundaries as possible."""
    ranked = sorted(probs, reverse=True)
    return (sum(ranked[:keep - 1]) + sum(ranked[:keep])) / 2


def masked_row(layout, template):
    """``<cls> VH <eos> [<eos>] <cls> VL <eos>`` with every edit site ``<mask>``, and ``{site: position}``; written by hand."""
    sites = set(template.edit_sites)

    def ids(chain, text):
        return [MASK if (chain, i) in sites else NATIVE[r] for i, r in enumerate(text)]

    row = [CLS, *ids(H, template.heavy), EOS] + ([EOS] if layout == "legacy_double_eos" else [])
    positions = {(H, i): 1 + i for i in range(len(template.heavy))}
    if template.light:
        row.append(CLS)
        positions.update({(L, j): len(row) + j for j in range(len(template.light))})
        row += [*ids(L, template.light), EOS]
    return row, positions


def dplm_logits(model, row, triple=None):
    indices = None if triple is None else torch.tensor([triple], dtype=torch.long)
    with evaluating(model):
        return model.logits_native_ids(torch.tensor([row]), condition_indices=indices)[0].double()


def site_logits(logits, position):
    return [float(logits[position, i]) for i in CANON_NATIVE]


def assert_hard_support(template, result, allowed=None):
    """Law 9, re-stated independently of ``require_preserved``."""
    allowed = allowed or {}
    for seq in result.sequences:
        assert seq.edit_sites == template.edit_sites and seq.edit_spans == () and seq.condition == template.condition
        assert len(seq.heavy) == len(template.heavy) and (seq.light is None) == (template.light is None)
        assert len(seq.light or "") == len(template.light or "")
        for chain, new, old in ((H, seq.heavy, template.heavy), (L, seq.light or "", template.light or "")):
            for index, (letter, parent) in enumerate(zip(new, old)):
                if (chain, index) in template.edit_sites:
                    assert letter in allowed.get((chain, index), CANON)
                else:
                    assert letter == parent


# -- 1. the result record, the request checks, and refusals that touch nothing ---------------------------------------------------

SEQ = AntibodySequence("AC", "D", edit_sites=((H, 0),))
NAMED = AntibodySequence("AC", "D", edit_sites=((H, 0), (L, 0)), condition=REQUEST_A)


def sampled(**changes):
    fields = dict(sequences=(SEQ,), log_probs=(-1.5,), proposal_log_probs=(-0.5,), scoring_mode=ScoringMode.EXACT_AR, sampling_method="x/v1")
    return SampledSequences(**{**fields, **changes})


RECORD_TYPE_ERRORS = {
    "sequences_list": dict(sequences=[SEQ]), "sequence_text": dict(sequences=("AC|D",)), "sequence_none": dict(sequences=(None,)),
    "log_probs_list": dict(log_probs=[-1.5]), "log_prob_bool": dict(log_probs=(False,)), "log_prob_int": dict(log_probs=(-1,)),
    "log_prob_numpy": dict(log_probs=(np.float64(-1.5),)), "log_prob_tensor": dict(log_probs=(torch.tensor(-1.5),)),
    "proposal_list": dict(proposal_log_probs=[-0.5]), "proposal_int_zero": dict(proposal_log_probs=(0,)),
    "mode_text": dict(scoring_mode="exact_ar"), "method_bytes": dict(sampling_method=b"x/v1"), "method_none": dict(sampling_method=None),
}
RECORD_VALUE_ERRORS = {
    "no_sequences": dict(sequences=()), "too_few_log_probs": dict(sequences=(SEQ, SEQ)),
    "too_many_proposals": dict(proposal_log_probs=(-0.5, -0.5)), "positive_log_prob": dict(log_probs=(0.25,)),
    "positive_proposal": dict(proposal_log_probs=(1e-9,)), "nan": dict(log_probs=(NAN,)), "inf": dict(log_probs=(INF,)),
    "minus_inf": dict(proposal_log_probs=(-INF,)), "empty_method": dict(sampling_method=""),
}


def test_a_valid_sample_record_is_accepted_including_its_boundaries():
    assert sampled().sequences == (SEQ,)
    assert sampled(log_probs=None, proposal_log_probs=None, scoring_mode=None).scoring_mode is None
    assert sampled(log_probs=(0.0,), proposal_log_probs=(0.0,)).log_probs == (0.0,)                   # probability 1 is allowed
    assert sampled(log_probs=(-1.0,), proposal_log_probs=None).proposal_log_probs is None             # either may be absent alone
    assert sampled(sequences=(SEQ, NAMED), log_probs=(-1.0, -2.0), proposal_log_probs=(-0.5, -0.25)).sequences[1] is NAMED


@pytest.mark.parametrize("name", sorted(RECORD_TYPE_ERRORS))
def test_a_sample_record_of_the_wrong_type_is_a_type_error(name):
    with pytest.raises(TypeError):
        sampled(**RECORD_TYPE_ERRORS[name])


@pytest.mark.parametrize("name", sorted(RECORD_VALUE_ERRORS))
def test_a_sample_record_with_a_bad_value_is_a_value_error(name):
    with pytest.raises(ValueError):
        sampled(**RECORD_VALUE_ERRORS[name])


def test_the_record_document_adds_the_request_per_sequence_while_the_sequence_document_stays_unchanged():
    record = sampled(sequences=(NAMED, SEQ), log_probs=(-1.5, -2.5), proposal_log_probs=(-0.5, -0.25))
    assert record.document() == {
        "sequences": [{"heavy": "AC", "light": "D", "edit_sites": [["H", 0], ["L", 0]], "edit_spans": [],
                       "condition": {"family": "affinity", "bin": "high", "assay": "tA"}},
                      {"heavy": "AC", "light": "D", "edit_sites": [["H", 0]], "edit_spans": [], "condition": None}],
        "log_probs": [-1.5, -2.5], "proposal_log_probs": [-0.5, -0.25], "scoring_mode": "exact_ar", "sampling_method": "x/v1"}
    assert set(NAMED.document()) == {"heavy", "light", "edit_sites", "edit_spans"}                  # the request is still omitted here
    bare = sampled(log_probs=None, proposal_log_probs=None, scoring_mode=None).document()
    assert bare["log_probs"] is None and bare["proposal_log_probs"] is None and bare["scoring_mode"] is None


TEMPLATE = AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2)))
WRONG_TYPE = {
    "n_samples_bool": dict(n_samples=True), "n_samples_float": dict(n_samples=2.0), "n_samples_text": dict(n_samples="2"),
    "n_samples_tensor": dict(n_samples=torch.tensor(2)), "batch_size_bool": dict(batch_size=True),
    "batch_size_float": dict(batch_size=2.0), "batch_size_text": dict(batch_size="2"), "batch_size_tensor": dict(batch_size=torch.tensor(2)),
    "temperature_bool": dict(temperature=True), "temperature_text": dict(temperature="1.0"),
    "temperature_tensor": dict(temperature=torch.tensor(1.0)), "top_p_bool": dict(top_p=True), "top_p_text": dict(top_p="0.9"),
    "top_p_tensor": dict(top_p=torch.tensor(0.9)), "seed_bool": dict(seed=True), "seed_float": dict(seed=1.0), "seed_text": dict(seed="7"),
    "seed_tensor": dict(seed=torch.tensor(7)), "steps_bool": dict(steps=True), "steps_float": dict(steps=2.0), "steps_text": dict(steps="2"),
    "allowed_list": dict(allowed_residues_by_site=[((H, 3), "AC")]), "allowed_text": dict(allowed_residues_by_site="AC"),
    "key_text": dict(allowed_residues_by_site={"H3": "AC"}), "key_triple": dict(allowed_residues_by_site={(H, 3, 0): "AC"}),
    "key_chain_int": dict(allowed_residues_by_site={(1, 3): "AC"}), "key_index_text": dict(allowed_residues_by_site={(H, "3"): "AC"}),
    "key_index_bool": dict(allowed_residues_by_site={(H, True): "AC"}), "key_index_numpy": dict(allowed_residues_by_site={(H, np.int64(3)): "AC"}),
    "letters_list": dict(allowed_residues_by_site={(H, 3): ["A", "C"]}), "letters_int": dict(allowed_residues_by_site={(H, 3): 5}),
    "letters_none": dict(allowed_residues_by_site={(H, 3): None}), "letters_set": dict(allowed_residues_by_site={(H, 3): frozenset("AC")}),
    "template_text": dict(template="QVQLVESGGG|DIQMTQSPSS"), "template_none": dict(template=None),
    "template_dict": dict(template={"heavy": "QVQ"}),
}
BAD_VALUE = {
    "n_samples_zero": dict(n_samples=0), "n_samples_negative": dict(n_samples=-1), "batch_size_zero": dict(batch_size=0),
    "batch_size_negative": dict(batch_size=-3), "temperature_zero": dict(temperature=0), "temperature_negative": dict(temperature=-0.5),
    "temperature_inf": dict(temperature=INF), "temperature_nan": dict(temperature=NAN), "top_p_zero": dict(top_p=0.0),
    "top_p_negative": dict(top_p=-0.1), "top_p_above_one": dict(top_p=1.0000001), "top_p_nan": dict(top_p=NAN), "top_p_inf": dict(top_p=INF),
    "seed_negative": dict(seed=-1), "seed_2_64": dict(seed=2 ** 64), "seed_huge": dict(seed=2 ** 70),
    "steps_zero": dict(steps=0), "steps_negative": dict(steps=-2),
    "no_edit_sites": dict(template=AntibodySequence("QVQLVESGGG", "DIQMTQSPSS")),
    "unknown_site_heavy": dict(allowed_residues_by_site={(H, 0): "A"}), "unknown_site_light": dict(allowed_residues_by_site={(L, 0): "A"}),
    "unknown_chain": dict(allowed_residues_by_site={("X", 3): "A"}), "empty_letters": dict(allowed_residues_by_site={(H, 3): ""}),
    "duplicate_letters": dict(allowed_residues_by_site={(H, 3): "AA"}), "noncanonical_B": dict(allowed_residues_by_site={(H, 3): "AB"}),
    "noncanonical_X": dict(allowed_residues_by_site={(H, 3): "AX"}), "lowercase": dict(allowed_residues_by_site={(H, 3): "a"}),
    "space": dict(allowed_residues_by_site={(H, 3): "A C"}),
    "bad_site_after_a_good_one": dict(allowed_residues_by_site={(H, 3): "AC", (L, 2): "KK"}),
}


def baseline(**overrides):
    return {"template": TEMPLATE, "n_samples": 2, "batch_size": 2, "seed": torch.Generator().manual_seed(77), **overrides}


def assert_rejected(policy, error, match=None, **overrides):
    """The request raises ``error`` and NOTHING else happened: no model forward, no change to the supplied generator or to any global RNG."""
    request = baseline(**overrides)
    generator = request["seed"] if isinstance(request["seed"], torch.Generator) else None
    state, rngs = (None if generator is None else generator.get_state().clone()), global_rngs()
    with watch_forwards(policy) as forwards:
        with pytest.raises(error, match=match):
            policy.sample(**request)
    assert forwards == [] and global_rngs() == rngs
    if generator is not None:
        assert torch.equal(generator.get_state(), state)


@pytest.mark.parametrize("kind", BOTH)
def test_the_baseline_request_that_each_rejection_perturbs_is_valid(kind):
    policy = shared(kind)
    assert policy.capabilities.supports_sampling is True
    assert len(policy.sample(**baseline()).sequences) == 2
    assert len(policy.sample(**baseline(allowed_residues_by_site={})).sequences) == 2


@pytest.mark.parametrize("kind", BOTH)
@pytest.mark.parametrize("name", sorted(WRONG_TYPE))
def test_a_wrong_type_is_a_type_error_before_any_forward_or_draw(kind, name):
    assert_rejected(shared(kind), TypeError, **WRONG_TYPE[name])


@pytest.mark.parametrize("kind", BOTH)
@pytest.mark.parametrize("name", sorted(BAD_VALUE))
def test_a_bad_value_is_a_value_error_before_any_forward_or_draw(kind, name):
    assert_rejected(shared(kind), ValueError, **BAD_VALUE[name])


@pytest.mark.parametrize("kind", BOTH)
def test_edit_spans_are_unsupported_before_any_forward(kind):
    assert_rejected(shared(kind), UnsupportedCapability, template=dataclasses.replace(TEMPLATE, edit_spans=((H, 0, 2),)))


def test_piggen_refuses_a_named_request_and_every_positive_steps_value_before_any_forward():
    policy = shared("piggen")
    assert_rejected(policy, UnsupportedCapability, template=dataclasses.replace(TEMPLATE, condition=REQUEST_A))
    for steps in (1, 2, 3):                                               # 3 > the two sites: still the declared diffusion setting
        assert_rejected(policy, UnsupportedCapability, steps=steps)


def test_dplm_steps_must_lie_between_one_and_the_number_of_sites():
    policy = shared("dplm:single_eos")
    for steps in (0, -1, 3):
        assert_rejected(policy, ValueError, steps=steps)
    for steps in (1, 2):
        assert len(policy.sample(**baseline(steps=steps)).sequences) == 2


@pytest.mark.parametrize("kind", BOTH)
def test_a_generator_on_an_incompatible_device_is_refused_before_any_draw(kind, monkeypatch):
    policy = shared(kind)
    monkeypatch.setattr(policy_base, "_generator_device", lambda generator: torch.device("cuda", 1))
    assert_rejected(policy, ValueError, match="generator")
    monkeypatch.setattr(policy_base, "_generator_device", lambda generator: torch.device("cpu"))
    assert len(policy.sample(**baseline()).sequences) == 2                # the positive control: a CPU generator is fine


@pytest.mark.parametrize("kind", BOTH)
def test_the_position_budget_is_inclusive_and_overflow_is_refused_before_any_forward(kind):
    width = 22 if kind == "piggen" else len(masked_row(kind.split(":")[1], TEMPLATE)[0])      # 1 + 10 + 10 + 1, or the hand layout
    assert len(build(kind, max_positions=width).sample(**baseline()).sequences) == 2
    assert_rejected(build(kind, max_positions=width - 1), ValueError, match="positions")


# -- 2. Law 9 and the hard support --------------------------------------------------------------------------------------------------

SCENARIOS = {
    "heavy_sites": AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((H, 2), (H, 6))),
    "light_sites": AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((L, 1), (L, 4))),
    "both_chains": AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((H, 0), (L, 0), (H, 4))),
    "heavy_only": AntibodySequence(HEAVY_TXT, None, edit_sites=((H, 1), (H, 3))),
    "shuffled_order": AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((L, 3), (H, 5), (H, 1), (L, 0))),
}


@pytest.mark.parametrize("kind", ALL_KINDS)
@pytest.mark.parametrize("name", sorted(SCENARIOS))
def test_only_declared_sites_change_and_the_template_order_and_both_chains_survive(kind, name):
    template = SCENARIOS[name]
    result = shared(kind).sample(template, n_samples=6, batch_size=4, seed=3)
    assert len(result.sequences) == 6
    assert_hard_support(template, result)
    assert any(s.heavy != template.heavy or (s.light or "") != (template.light or "") for s in result.sequences)   # not a no-op


@pytest.mark.parametrize("kind", ALL_KINDS)
def test_singleton_and_partial_alphabets_override_the_parent_and_leave_unlisted_sites_free(kind):
    template = AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((H, 2), (L, 1), (H, 6), (L, 5)))
    allowed = {(H, 2): "W", (L, 1): "KR"}
    assert HEAVY_TXT[2] != "W" and LIGHT_TXT[1] not in "KR"               # the parent residue is NOT permitted: it must be replaced
    result = shared(kind).sample(template, n_samples=16, batch_size=5, seed=8, allowed_residues_by_site=allowed)
    assert_hard_support(template, result, allowed)
    assert {s.heavy[2] for s in result.sequences} == {"W"} and allowed == {(H, 2): "W", (L, 1): "KR"}


# -- 3. p-IgGen probabilities ----------------------------------------------------------------------------------------------------

PROPOSAL_CASES = {
    "plain": dict(temperature=1.0, top_p=1.0, allowed=None),
    "temperature": dict(temperature=0.6, top_p=1.0, allowed=None),
    "nucleus": dict(temperature=1.0, top_p=0.8, allowed=None),
    "everything": dict(temperature=1.7, top_p=0.9, allowed={(H, 5): "ADEKR", (L, 3): "W"}),
}
PIGGEN_SITES = AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((L, 3), (H, 5), (H, 1)))        # serialised positions 17, 6, 2


def oracle_log_q(model, template, seq, allowed, temperature, top_p):
    """``sum log q`` of the drawn letters, sites in ascending serialised position, each from the prefix alone run through the model;
    also the same sum under the plain softmax (T=1, no nucleus) and whether any site was truncated."""
    row, offset = row_of(seq.heavy, seq.light or ""), {H: 1, L: 1 + len(template.heavy)}
    total = plain = 0.0
    truncated = False
    for site in sorted(template.edit_sites, key=lambda s: offset[s[0]] + s[1]):
        with torch.no_grad():
            logits = model(input_ids=torch.tensor([row[:offset[site[0]] + site[1]]]), use_cache=False).logits[0, -1].double()
        z, letters, drawn = [float(logits[i]) for i in CANON_PIGGEN], allowed.get(site, CANON), CANON.index(letter_at(seq, site))
        q = oracle_proposal(z, letters, temperature, top_p)
        assert q[drawn] > 0.0
        total += math.log(q[drawn])
        plain += math.log(oracle_proposal(z, letters, 1.0, 1.0)[drawn])
        truncated = truncated or sum(v > 0 for v in q) < len(letters)
    return total, plain, truncated


@pytest.mark.parametrize("name", sorted(PROPOSAL_CASES))
def test_piggen_reports_the_exact_26_way_score_and_the_proposal_it_drew_from(name):
    """Discriminating: ignoring T, the nucleus or the alphabet, dropping the terminal '2' term or using a 20-way softmax each move a
    reported number by far more than the tolerance (``shift`` and the terminal-term assertions pin that for this fixture)."""
    cfg, policy = PROPOSAL_CASES[name], shared("piggen")
    result = policy.sample(PIGGEN_SITES, n_samples=3, batch_size=2, seed=21, temperature=cfg["temperature"], top_p=cfg["top_p"],
                           allowed_residues_by_site=cfg["allowed"])
    rescored, shift, truncated = policy.score_sequences(result.sequences).values, 0.0, False
    assert result.scoring_mode is ScoringMode.EXACT_AR and result.sampling_method == "piggen_teacher_forced/v1"
    for i, seq in enumerate(result.sequences):
        terms = prefix_terms(policy.model, row_of(seq.heavy, seq.light))             # all 26 tokens, terminal "2" included
        assert terms[-1] < -0.1
        assert result.log_probs[i] == pytest.approx(rescored[i], abs=1e-5)
        assert result.log_probs[i] == pytest.approx(sum(terms), abs=1e-4)
        log_q, plain, cut = oracle_log_q(policy.model, PIGGEN_SITES, seq, cfg["allowed"] or {}, cfg["temperature"], cfg["top_p"])
        assert result.proposal_log_probs[i] == pytest.approx(log_q, abs=1e-4)
        shift, truncated = max(shift, abs(log_q - plain)), truncated or cut
    assert (name == "plain") or shift > 0.05
    assert (cfg["top_p"] == 1.0) or truncated


def test_batch_size_bounds_every_sampling_and_every_scoring_forward():
    policy = shared("piggen")
    with watch_forwards(policy) as seen:
        policy.sample(PIGGEN_SITES, n_samples=5, batch_size=2, seed=4)
    # chunks of 2, 2, 1; per chunk one forward per site over the prefix before it (widths 2, 6, 17); then scoring in the same chunks of 28.
    assert seen == [(b, w) for b in (2, 2, 1) for w in (2, 6, 17)] + [(2, 28), (2, 28), (1, 28)]
    with watch_forwards(policy) as seen:
        policy.sample(PIGGEN_SITES, n_samples=3, seed=4)                                   # the default batch_size (32) holds all three
    assert seen == [(3, 2), (3, 6), (3, 17), (3, 28)]


# -- 4. the exact importance-weight oracle -------------------------------------------------------------------------------------------

START, END = VOCAB["1"], VOCAB["2"]


def ctx(text):
    return (START, *[VOCAB[x] for x in text])


#: Next-token conditionals of the toy causal LM. Sequences "A?D": target mass of AGD = 1 * .3 * .1 * 1 = .03, of ASD = 1 * .1 * .6 * 1 = .06
#: (the downstream D differs between the draws); the proposal over {G, S} is .3:.1 = (.75, .25); C holds .6 of the 26-way mass at the site.
TOY = {
    ctx(""): {VOCAB["A"]: 1.0}, ctx("A"): {VOCAB["G"]: 0.3, VOCAB["S"]: 0.1, VOCAB["C"]: 0.6},
    ctx("AG"): {VOCAB["D"]: 0.1, VOCAB["W"]: 0.9}, ctx("AS"): {VOCAB["D"]: 0.6, VOCAB["W"]: 0.4},
    ctx("AGD"): {END: 1.0}, ctx("ASD"): {END: 1.0},
}
TOY_TEMPLATE = AntibodySequence("AAD", None, edit_sites=((H, 1),))                  # the parent residue A is not an allowed one
TOY_ALLOWED = {(H, 1): "GS"}
TARGET = {"AGD": 0.03, "ASD": 0.06}


def toy_policy():
    """A real p-IgGen policy whose native forward is replaced by the lookup LM above (the sampler and the scorer stay real)."""
    table = {}
    for context, dist in TOY.items():
        table[context] = torch.full((26,), -1e9)
        for token, probability in dist.items():
            table[context][token] = math.log(probability)

    def forward(input_ids=None, attention_mask=None, use_cache=None, return_dict=None, **_):
        batch, width = input_ids.shape
        logits = torch.zeros(batch, width, 26)                                         # unlisted prefixes are only ever padding
        for b in range(batch):
            ids = input_ids[b].tolist()
            for t in range(width):
                if tuple(ids[:t + 1]) in table:
                    logits[b, t] = table[tuple(ids[:t + 1])]
        return types.SimpleNamespace(logits=logits)

    policy = build("piggen")
    policy.model.forward = forward
    return policy


def test_the_toy_model_has_the_hand_derived_target_masses():
    scores = toy_policy().score_sequences([AntibodySequence("AGD"), AntibodySequence("ASD")]).values
    assert [math.exp(v) for v in scores] == pytest.approx([0.03, 0.06], abs=1e-6)


@pytest.mark.parametrize("temperature", [1.0, 2.0, 0.5])
def test_importance_weights_are_exact_on_the_full_support_at_any_temperature(temperature):
    """q(G):q(S) = 3**(1/T) : 1, so q = (.75, .25) at T=1, (.9, .1) at T=.5. Weights p/q; sum_x q w = .03 + .06 = .09 whatever q is."""
    n, ratio = 1500, 3 ** (1 / temperature)
    q_g = ratio / (1 + ratio)
    proposal = {"AGD": q_g, "ASD": 1 - q_g}
    result = toy_policy().sample(TOY_TEMPLATE, n_samples=n, batch_size=500, seed=2026, temperature=temperature, allowed_residues_by_site=TOY_ALLOWED)
    pairs = {}
    for seq, lp, lq in zip(result.sequences, result.log_probs, result.proposal_log_probs):
        pairs.setdefault(seq.heavy, []).append((lp, lq))
    assert set(pairs) == set(TARGET)                                                  # the whole support is reached, and nothing else
    q, w = {}, {}
    for variant, rows in pairs.items():
        lps, lqs = zip(*rows)
        assert max(lps) - min(lps) < 1e-6 and max(lqs) - min(lqs) < 1e-6              # one exact pair per variant
        assert math.exp(lps[0]) == pytest.approx(TARGET[variant], abs=1e-6)
        assert math.exp(lqs[0]) == pytest.approx(proposal[variant], abs=1e-6)
        q[variant], w[variant] = math.exp(lqs[0]), math.exp(lps[0] - lqs[0])
        assert q[variant] * w[variant] == pytest.approx(TARGET[variant], abs=1e-6)      # E_q[w I(x = v)] = p(v)
    assert sum(q.values()) == pytest.approx(1.0, abs=1e-6) and sum(q[v] * w[v] for v in q) == pytest.approx(0.09, abs=1e-6)
    if temperature == 1.0:
        assert (w["AGD"], w["ASD"]) == pytest.approx((0.04, 0.24), abs=1e-6)
    variance = sum(q[v] * w[v] ** 2 for v in q) - 0.09 ** 2                              # the draws really follow the reported q
    assert sum(s.heavy == "AGD" for s in result.sequences) / n == pytest.approx(q_g, abs=5 * math.sqrt(q_g * (1 - q_g) / n))
    mean_weight = sum(math.exp(lp - lq) for lp, lq in zip(result.log_probs, result.proposal_log_probs)) / n
    assert mean_weight == pytest.approx(0.09, abs=5 * math.sqrt(variance / n))


def test_a_nucleus_that_drops_a_variant_leaves_the_weighted_integral_short_and_is_not_corrected():
    policy = toy_policy()
    kept = policy.sample(TOY_TEMPLATE, n_samples=400, batch_size=200, seed=5, top_p=0.8, allowed_residues_by_site=TOY_ALLOWED)
    assert {s.heavy for s in kept.sequences} == set(TARGET)                           # .75 < .8: both letters survive, q is unchanged
    cut = policy.sample(TOY_TEMPLATE, n_samples=200, batch_size=100, seed=5, top_p=0.7, allowed_residues_by_site=TOY_ALLOWED)
    assert {s.heavy for s in cut.sequences} == {"AGD"}                               # .75 >= .7: ASD (target mass .06) is unreachable
    assert all(lq == pytest.approx(0.0, abs=1e-6) for lq in cut.proposal_log_probs)  # q(AGD) = 1
    assert all(math.exp(lp) == pytest.approx(0.03, abs=1e-6) for lp in cut.log_probs)    # the model's own score: nothing renormalised
    lp, lq = cut.log_probs[0], cut.proposal_log_probs[0]                              # the one reachable variant: q = 1, w = p / 1
    integral = math.exp(lq) * math.exp(lp - lq)                                       # sum_x q(x) w(x) over the support actually drawn
    assert integral == pytest.approx(0.03, abs=1e-6) and integral < 0.09 - 0.05       # short of the target mass of the full support


# -- 5. DPLM categoricals and the reveal schedule ----------------------------------------------------------------------------------

def mask_of(letters):
    return torch.tensor([r in letters for r in CANON])


def logits_of(values, fill=0.0):
    z = torch.full((20,), fill)
    for letter, value in values.items():
        z[CANON.index(letter)] = value
    return z


@pytest.mark.parametrize("temperature, expected", [(1.0, 0.9), (2.0, 0.75), (0.5, 81 / 82)])
def test_temperature_and_the_allowed_mask_on_a_hand_worked_pair(temperature, expected):
    """A:C logits ln 9 : 0 give 9:1; at T=2 the weights are 3:1 and at T=.5 they are 81:1. Disallowed logits (5.0) would dominate if unmasked."""
    allowed = mask_of("AC")
    probs, log_probs = canonical_categorical(logits_of({"A": math.log(9), "C": 0.0}, fill=5.0), allowed, temperature=temperature, top_p=1.0)
    assert probs[CANON.index("A")].item() == pytest.approx(expected, abs=1e-6)
    assert probs[CANON.index("C")].item() == pytest.approx(1 - expected, abs=1e-6)
    assert bool((probs[~allowed] == 0).all()) and bool(torch.isinf(log_probs[~allowed]).all())


@pytest.mark.parametrize("top_p, letters, logits, expected", [
    (0.12, CANON, {}, {"A": 1 / 3, "C": 1 / 3, "D": 1 / 3}),         # uniform .05: A, C, D reach .15 >= .12; equal q keeps the earlier canonical letters
    (0.40, "YWA", {}, {"A": 0.5, "W": 0.5}),                          # thirds: A and W (canonical order), Y's mass-before .667 >= .4
    (0.45, "ACD", {"A": math.log(.5), "C": math.log(.3), "D": math.log(.2)}, {"A": 1.0}),
    (0.55, "ACD", {"A": math.log(.5), "C": math.log(.3), "D": math.log(.2)}, {"A": 0.625, "C": 0.375}),
    (0.85, "ACD", {"A": math.log(.5), "C": math.log(.3), "D": math.log(.2)}, {"A": 0.5, "C": 0.3, "D": 0.2}),
])
def test_the_nucleus_keeps_the_smallest_prefix_with_ties_to_the_earlier_canonical_letter(top_p, letters, logits, expected):
    probs, _ = canonical_categorical(logits_of(logits), mask_of(letters), temperature=1.0, top_p=top_p)
    want = torch.zeros(20)
    for letter, value in expected.items():
        want[CANON.index(letter)] = value
    torch.testing.assert_close(probs, want, atol=1e-6, rtol=0)


@pytest.mark.parametrize("bad", [NAN, INF, -INF])
def test_a_nonfinite_eligible_logit_is_refused_and_a_nonfinite_ineligible_one_is_ignored(bad):
    allowed = mask_of("AC")
    with pytest.raises(ValueError, match="NaN or infinite"):
        canonical_categorical(logits_of({"A": 0.0, "C": bad}), allowed, temperature=1.0, top_p=1.0)
    for top_p in (1.0, 0.9):
        probs, _ = canonical_categorical(logits_of({"A": 0.0, "C": 0.0, "W": bad}), allowed, temperature=1.0, top_p=top_p)
        assert bool(torch.isfinite(probs).all()) and probs[CANON.index("W")].item() == 0.0
        assert probs[CANON.index("A")].item() == pytest.approx(0.5, abs=1e-6)
    with pytest.raises(TypeError):
        canonical_categorical(logits_of({}), torch.ones(20), temperature=1.0, top_p=1.0)          # allowed is a bool tensor
    with pytest.raises(ValueError):
        canonical_categorical(torch.zeros(19), mask_of(CANON)[:19], temperature=1.0, top_p=1.0)   # twenty residues


@pytest.mark.parametrize("layout", LAYOUTS)
def test_one_step_draws_every_site_from_its_independent_categorical_in_confidence_order(layout, monkeypatch):
    policy = shared(f"dplm:{layout}")
    template = AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((L, 1), (H, 7), (H, 2), (H, 5)))
    allowed, temperature = {(H, 2): "A", (L, 1): "W", (H, 7): "KRD"}, 1.3                    # (H, 5) is unlisted: all twenty letters
    row, positions = masked_row(layout, template)
    logits = dplm_logits(policy.model, row)
    z = {site: site_logits(logits, positions[site]) for site in template.edit_sites}
    top_p = nucleus_midpoint(oracle_proposal(z[(H, 5)], CANON, temperature, 1.0), keep=5)
    q = {s: oracle_proposal(z[s], allowed.get(s, CANON), temperature, top_p) for s in template.edit_sites}
    order = sorted(template.edit_sites, key=lambda s: (-max(q[s]), positions[s]))
    # H2 and L1 are singletons: confidence exactly 1.0. The tie goes to the earlier SERIALISED position (heavy), not to edit_sites order.
    assert max(q[(H, 2)]) == max(q[(L, 1)]) == 1.0 and order.index((H, 2)) < order.index((L, 1))
    assert abs(max(q[order[2]]) - max(q[order[3]])) > 1e-4 and sum(v > 0 for v in q[(H, 5)]) == 5
    seen = spy_multinomial(monkeypatch)
    result = policy.sample(template, n_samples=1, steps=1, seed=5, temperature=temperature, top_p=top_p, allowed_residues_by_site=allowed)
    assert len(seen) == 1
    torch.testing.assert_close(seen[0].double(), torch.tensor([q[s] for s in order], dtype=torch.float64), atol=1e-5, rtol=0)
    final = result.sequences[0]
    assert (letter_at(final, (H, 2)), letter_at(final, (L, 1))) == ("A", "W") and letter_at(final, (H, 7)) in "KRD"
    assert q[(H, 5)][CANON.index(letter_at(final, (H, 5)))] > 0                                  # drawn inside the truncated nucleus
    assert result.log_probs is None and result.proposal_log_probs is None and result.scoring_mode is None
    assert result.sampling_method == "dplm_monotone_unmask/v1"
    assert_hard_support(template, result, allowed)


SCHEDULE_TEMPLATE = AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((L, 5), (H, 3), (L, 2), (H, 1), (H, 6)))
SCHEDULE_ALLOWED = {(H, 3): "W", (H, 6): "Y", (L, 2): "F", (L, 5): "KR"}          # H3, H6, L2: confidence exactly 1.0; H1 free


@pytest.mark.parametrize("layout", LAYOUTS)
def test_three_steps_over_five_sites_reveal_two_two_one_by_confidence_with_position_ties(layout):
    policy, template = shared(f"dplm:{layout}"), SCHEDULE_TEMPLATE
    row0, positions = masked_row(layout, template)
    sites, site_slots = set(template.edit_sites), {positions[s] for s in template.edit_sites}
    with tap_logits(policy.model) as calls:
        result = policy.sample(template, n_samples=1, batch_size=1, steps=3, seed=11, allowed_residues_by_site=SCHEDULE_ALLOWED)
    assert len(calls) == 3                                                                # one forward per step: reveals are simultaneous
    remaining = [{s for s in sites if int(c["tokens"][0, positions[s]]) == MASK} for c in calls] + [set()]
    assert [len(r) for r in remaining] == [5, 3, 1, 0]                                    # cumulative reveals ceil(t*5/3) = 2, 4, 5
    revealed, final = [remaining[t] - remaining[t + 1] for t in range(3)], result.sequences[0]
    assert all(remaining[t + 1] <= remaining[t] for t in range(3)) and [len(r) for r in revealed] == [2, 2, 1]
    assert revealed[0] == {(H, 3), (H, 6)} and (L, 2) in revealed[1]                     # three-way tie at 1.0 -> the two earliest positions
    for t, call in enumerate(calls):
        tokens = call["tokens"][0].tolist()
        assert all(tokens[p] == token for p, token in enumerate(row0) if p not in site_slots)       # fixed context never changes
        assert all(tokens[positions[s]] == NATIVE[letter_at(final, s)] for s in sites - remaining[t])   # revealed tokens never change
        q = {s: oracle_proposal(site_logits(call["logits"][0], positions[s]), SCHEDULE_ALLOWED.get(s, CANON), 1.0, 1.0) for s in remaining[t]}
        ranked, count = sorted(remaining[t], key=lambda s: (-max(q[s]), positions[s])), len(revealed[t])
        if count < len(ranked):
            gap = max(q[ranked[count - 1]]) - max(q[ranked[count]])
            assert gap == 0.0 or gap > 1e-5
        assert revealed[t] == set(ranked[:count])
        assert all(q[s][CANON.index(letter_at(final, s))] > 0 for s in revealed[t])
    assert_hard_support(template, result, SCHEDULE_ALLOWED)
    assert result.log_probs is None and result.proposal_log_probs is None and result.scoring_mode is None


@pytest.mark.parametrize("steps, masked_counts", [(None, [5, 4, 3, 2, 1]), (1, [5]), (2, [5, 2]), (3, [5, 3, 1]), (5, [5, 4, 3, 2, 1])])
def test_the_forward_count_and_masked_counts_follow_ceil_t_m_over_steps(steps, masked_counts):
    """steps=2 over 5 sites reveals 3 then 2 (ceil), not 2 then 3 (floor); None means one site per forward."""
    policy = shared("dplm:legacy_double_eos")
    _, positions = masked_row("legacy_double_eos", SCHEDULE_TEMPLATE)
    with tap_logits(policy.model) as calls:
        policy.sample(SCHEDULE_TEMPLATE, n_samples=1, steps=steps, seed=2)
    assert [sum(int(c["tokens"][0, positions[s]]) == MASK for s in SCHEDULE_TEMPLATE.edit_sites) for c in calls] == masked_counts


def test_dplm_batch_size_bounds_every_forward():
    policy = shared("dplm:single_eos")
    with tap_logits(policy.model) as calls:
        policy.sample(SCHEDULE_TEMPLATE, n_samples=5, batch_size=2, steps=2, seed=2)
    assert [c["tokens"].shape[0] for c in calls] == [2, 2, 2, 2, 1, 1]               # chunks 2, 2, 1, each with two steps


# -- 6. conditioning, RNG isolation, inference state -------------------------------------------------------------------------------

@pytest.mark.parametrize("layout", LAYOUTS)
def test_none_passes_no_indices_and_a_named_request_passes_its_exact_triple_and_moves_the_distribution(layout, monkeypatch):
    """Tables are randomised, so an all-zero triple selects real rows: 'no request' passed as zeros would change the distribution."""
    policy = shared(f"dplm:{layout}")
    base = AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((H, 4),))
    row, positions = masked_row(layout, base)
    requests = {"none": (None, None), "A": (REQUEST_A, (1, 2, 0)), "B": (REQUEST_B, (1, 2, 1))}      # family affinity=1, bin high=2, assay tA/tB=0/1
    q = {name: oracle_proposal(site_logits(dplm_logits(policy.model, row, triple), positions[(H, 4)]), CANON, 1.0, 1.0)
         for name, (_, triple) in requests.items()}
    q["zeros"] = oracle_proposal(site_logits(dplm_logits(policy.model, row, (0, 0, 0)), positions[(H, 4)]), CANON, 1.0, 1.0)
    names = sorted(q)
    assert all(max(abs(x - y) for x, y in zip(q[a], q[b])) > 1e-3 for i, a in enumerate(names) for b in names[i + 1:])
    seen = spy_multinomial(monkeypatch)
    for name, (condition, triple) in requests.items():
        with tap_logits(policy.model) as calls:
            result = policy.sample(dataclasses.replace(base, condition=condition), n_samples=3, batch_size=2, seed=1)
        assert [c["tokens"].shape[0] for c in calls] == [2, 1]
        for call in calls:
            if triple is None:
                assert call["condition_indices"] is None                                  # never an all-zero triple
            else:
                assert torch.equal(call["condition_indices"], torch.tensor([triple] * call["tokens"].shape[0]))
        assert all(s.condition == condition for s in result.sequences)
        torch.testing.assert_close(seen[0][0].double(), torch.tensor(q[name], dtype=torch.float64), atol=1e-5, rtol=0)
        seen.clear()


def test_an_unknown_request_and_a_request_to_an_unconditioned_model_fail_before_the_first_forward():
    unknown = Condition(family="affinity", bin="high", assay="tZ")
    assert_rejected(shared("dplm:single_eos"), ValueError, match="not enrolled", template=dataclasses.replace(TEMPLATE, condition=unknown))
    plain = DPLMPolicy(conditioned(None, seed=1, token_layout="single_eos"))
    assert_rejected(plain, UnsupportedCapability, match="unconditioned", template=dataclasses.replace(TEMPLATE, condition=REQUEST_A))
    with tap_logits(plain.model) as calls:
        assert len(plain.sample(**baseline()).sequences) == 2
    assert calls and all(c["condition_indices"] is None for c in calls)


SEED_TEMPLATE = AntibodySequence(HEAVY_TXT, LIGHT_TXT, edit_sites=((H, 2), (L, 1), (H, 6)))


def draw(policy, **kwargs):
    return policy.sample(SEED_TEMPLATE, n_samples=6, batch_size=4, **kwargs)


@pytest.mark.parametrize("kind", BOTH)
def test_equal_integer_seeds_reproduce_exactly_and_no_seed_kind_touches_a_global_rng(kind):
    policy, runs = shared(kind), {}
    for seed in (0, 1234, 2 ** 64 - 1):                                                    # including both edges of the seed range
        first = draw(policy, seed=seed)
        assert first.document() == draw(policy, seed=seed).document()
        runs[seed] = tuple(s.identity() for s in first.sequences)
    assert len(set(runs.values())) > 1                                                    # different seeds are different streams
    assert draw(policy, seed=1234).document() == draw(policy, seed=torch.Generator().manual_seed(1234)).document()
    before = global_rngs()
    for seed in (None, 77, torch.Generator().manual_seed(5)):
        assert len(draw(policy, seed=seed).sequences) == 6
    assert global_rngs() == before                                                         # random, NumPy and torch.default_generator


@pytest.mark.parametrize("kind", BOTH)
def test_a_supplied_generator_advances_across_calls_and_chunks_and_replays_from_a_restored_state(kind):
    policy, generator = shared(kind), torch.Generator().manual_seed(9)
    start = generator.get_state().clone()
    first = draw(policy, seed=generator)
    middle = generator.get_state().clone()
    second = draw(policy, seed=generator)
    assert not torch.equal(start, middle) and not torch.equal(middle, generator.get_state()) and first.sequences != second.sequences
    generator.set_state(start)
    assert draw(policy, seed=generator).document() == first.document()
    assert draw(policy, seed=generator).document() == second.document()
    for seed in (13, torch.Generator().manual_seed(13)):                                   # chunks of 2: a restarted stream would repeat
        result = policy.sample(SEED_TEMPLATE, n_samples=4, batch_size=2, seed=seed)
        assert result.sequences[:2] != result.sequences[2:]


@pytest.mark.parametrize("kind", ["piggen", "dplm:single_eos"])
@pytest.mark.parametrize("failure", [False, True], ids=["normal_exit", "failure_mid_forward"])
def test_weights_grads_config_and_every_modules_training_flag_are_restored(kind, failure):
    policy = build(kind)
    model = policy.model
    model.train()
    (model.gpt_neox.layers[0] if kind == "piggen" else model.native.esm.encoder.layer[0]).eval()       # a frozen child in a training root
    if kind == "piggen":
        model.config.return_dict = False
    for parameter in model.parameters():
        parameter.grad = torch.full_like(parameter, 0.125)
    before_flags = flags(model)
    before_state = {k: v.clone() for k, v in model.state_dict().items()}
    before_requires = {n: p.requires_grad for n, p in model.named_parameters()}
    assert set(before_flags.values()) == {True, False}
    training = []
    with hooked(policy, lambda module, args, kwargs: training.append(any(m.training for m in model.modules()))):
        if failure:
            with fail_on_forward(policy, 2, RuntimeError("boom")), pytest.raises(RuntimeError, match="boom"):
                draw(policy, seed=1)
        else:
            assert len(draw(policy, seed=1).sequences) == 6
    assert training and not any(training)                                                  # eval everywhere while the forwards ran
    assert flags(model) == before_flags and torch.is_grad_enabled()
    assert all(torch.equal(v, model.state_dict()[k]) for k, v in before_state.items())
    assert all(torch.equal(p.grad, torch.full_like(p, 0.125)) and p.requires_grad == before_requires[n] for n, p in model.named_parameters())
    if kind == "piggen":
        assert model.config.return_dict is False


# -- 7. policies without sampling ---------------------------------------------------------------------------------------------------

def test_a_policy_that_does_not_advertise_sampling_refuses_it_by_declaration():
    template = AntibodySequence("MC", "Y", edit_sites=((H, 1),))
    for policy in (ablang2_policy(), _Stub()):
        assert policy.capabilities.supports_sampling is False
        with pytest.raises(UnsupportedCapability, match="sample"):
            policy.sample(template, n_samples=1, seed=0)
