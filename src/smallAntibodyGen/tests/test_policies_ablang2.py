"""The AbLang2 adapter behind the policy boundary (CUT-10b): scoring, readout, checkpoint, identity, and the O10 audit.

Every test runs on ONE deterministic CPU fixture shaped like the released model and needs no external weight file: a tied
embedding/head (``AbHead.weights is AbRep.aa_embed_layer.weight``), a context-sensitive attention block with the native double
query scaling, a rotary module that WRITES a non-persistent ``cached_freqs`` and a valid-length counter during a forward, a
final normalisation with a non-identity affine (``layer_norm_after_encoder_blocks``, applied BEFORE the head), distinct nonzero
condition rows, and a special token (``<end>``, id 22) with a large logit, so that a normalisation over the full vocabulary
instead of the twenty canonical residues is visibly wrong. The real wrapper, policy, serialisers and checkpoint boundary run;
only the trunk is a stand-in. Nothing here says anything about a pretrained model: the release-weight acceptance (strict native
load, 44,811,050 native parameters, measured 1/24 attention scale, object tie, direct native-forward parity) is a separate check.

Oracles are written by hand, not read from the code under test: token rows are literal lists (``<0> VH <22> <25> <0> VL <22>``,
mask 23, pad 21); a masked log probability is ``logits[target] - logsumexp(logits[1:21])`` computed from a forward that this file
re-implements from the fixture's own modules (it never goes through the wrapper's injection hook or the policy's capture hook);
a representation is the head input captured by a hook this file registers itself.
"""
from __future__ import annotations

import dataclasses
import hashlib
import inspect
import json
import math
import sys
from pathlib import Path

import pytest
import torch
from torch import nn

from smallAntibodyGen.eval_harness import unconditioned_audit as ua
from smallAntibodyGen.eval_harness.base_audit import EligibleFrame
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import Condition, ConditionSpec
from smallAntibodyGen.models import ablang2_policy as ab
from smallAntibodyGen.policies import (
    AbLang2Policy, AntibodySequence, DPLMPolicy, ModelLineage, ScoreDirection, ScoringMode, UnsupportedCapability,
)
from smallAntibodyGen.policies.base import digest

H, L = serial.HEAVY, serial.LIGHT
PAD, MASK = serial.ABLANG_PAD_ID, serial.ABLANG_MASK_ID
HIDDEN, HEADS, BLOCKS, VOCAB, EPS = 8, 2, 2, 26, 1e-5
HPARAMS = {"vocab_size": VOCAB, "hidden_embed_size": HIDDEN, "n_attn_heads": HEADS, "n_encoder_blocks": BLOCKS,
           "padding_tkn": PAD, "mask_tkn": MASK, "layer_norm_eps": EPS, "a_fn": "gelu", "dropout": 0.0}

SPEC = ConditionSpec(assays=("tA", "tB"))
A = Condition(family="affinity", bin="high", assay="tA")
B = Condition(family="affinity", bin="high", assay="tB")
#: ``(family, bin, assay)`` row indices, worked out by hand from the orders ``(display, affinity, enrichment)``, ``(low, mid, high, null)``
#: and ``(tA, tB, null)``: affinity is family 1, high is bin 2, tA is assay 0 and tB assay 1.
A_TRIPLE, B_TRIPLE = (1, 2, 0), (1, 2, 1)
#: The four condition rows the fixture installs, authored here as literals so the named results are anchored independently of the
#: lookup (a swapped table, a sorted-wrongly assay order or a dropped addend moves a score).
FAMILY_AFFINITY = torch.tensor([0.5, -0.4, 0.3, -0.2, 0.1, 0.0, -0.1, 0.2])
BIN_HIGH = torch.tensor([-0.3, 0.2, 0.6, -0.5, 0.4, 0.1, -0.2, 0.3])
ASSAY_TA = torch.tensor([0.25, 0.35, -0.45, 0.15, -0.05, 0.55, -0.25, 0.1])
ASSAY_TB = torch.tensor([-0.4, 0.1, 0.2, 0.45, -0.35, 0.05, 0.3, -0.15])
INJECTION = {"A": FAMILY_AFFINITY + BIN_HIGH + ASSAY_TA, "B": FAMILY_AFFINITY + BIN_HIGH + ASSAY_TB, None: None}

#: Hand-authored native views (see the module docstring). ``(row, query slot, native target id)``.
PAIRED = AntibodySequence("MC", "Y", edit_sites=((H, 1), (L, 0)))
HEAVY_ONLY = AntibodySequence("MCYW", None, edit_sites=((H, 2),))
PAIRED_VIEWS = [([0, 1, 23, 22, 25, 0, 18, 22], 2, 11), ([0, 1, 11, 22, 25, 0, 23, 22], 6, 18)]
HEAVY_ONLY_VIEWS = [([0, 1, 11, 23, 19, 22, 25], 3, 18)]
SHORT_ROW, SHORT_SLOTS = [0, 1, 11, 22, 25, 0, 18, 22], [1, 2, 6]
HEAVY_ONLY_ROW, HEAVY_ONLY_SLOTS = [0, 1, 11, 18, 19, 22, 25], [1, 2, 3, 4]
LONG_ROW = [0, 1, 11, 18, 19, 15, 20, 4, 22, 25, 0, 5, 6, 17, 12, 3, 22]                   # MCYWVLK | DEFGH
LONG_SLOTS = [1, 2, 3, 4, 5, 6, 7, 11, 12, 13, 14, 15]
AB_IDS = {"M": 1, "R": 2, "H": 3, "K": 4, "D": 5, "E": 6, "S": 7, "T": 8, "N": 9, "Q": 10, "C": 11, "G": 12, "P": 13, "A": 14,
          "V": 15, "I": 16, "F": 17, "Y": 18, "W": 19, "L": 20}


def with_request(seq, condition):
    return dataclasses.replace(seq, condition=condition)


# -- the fixture trunk -----------------------------------------------------------------------------------------------------------------

class Rotary(nn.Module):
    """The cache behaviour of the installed rotary implementation: non-persistent ``cached_freqs`` and a valid-length counter, both
    WRITTEN during an ordinary forward and trusted by a later one while the counter covers the length. The frequency table is a frozen
    persistent parameter (state); ``dummy`` is a non-persistent SEMANTIC buffer that is not a cache."""

    def __init__(self, dim):
        super().__init__()
        self.dim, self.theta = dim, 10.0
        self.freqs = nn.Parameter(1.0 / self.theta ** (torch.arange(0, dim, 2).float() / dim), requires_grad=False)
        self.register_buffer("cached_freqs", None, persistent=False)
        self.register_buffer("cached_freqs_seq_len", torch.tensor(0), persistent=False)
        self.register_buffer("dummy", torch.tensor(0), persistent=False)

    def forward(self, length):
        if self.cached_freqs is not None and int(self.cached_freqs_seq_len) >= length:
            return self.cached_freqs[:length]
        angles = torch.arange(length, dtype=torch.float32)[:, None] * self.freqs[None, :]
        features = torch.cat([angles.sin(), angles.cos()], dim=-1)
        self.cached_freqs, self.cached_freqs_seq_len = features.detach(), torch.tensor(length)
        return features


class Attention(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.heads, self.head_dim = heads, hidden // heads
        self.scaling = self.head_dim ** -0.5                  # queries are scaled AND the scores divided again, as in the pinned encoder
        self.q, self.k, self.v, self.o = (nn.Linear(hidden, hidden) for _ in range(4))
        self.rotary = Rotary(hidden)

    def forward(self, x, pad):
        batch, length, hidden = x.shape
        position = self.rotary(length)
        split = lambda y: y.view(batch, length, self.heads, self.head_dim).transpose(1, 2)           # noqa: E731
        q, k, v = split(self.q(x) + position), split(self.k(x) + position), split(self.v(x))
        scores = (q * self.scaling) @ k.transpose(-1, -2) / math.sqrt(self.head_dim)
        scores = scores.masked_fill(pad[:, None, None, :], float("-inf"))
        return self.o((scores.softmax(-1) @ v).transpose(1, 2).reshape(batch, length, hidden))


class Block(nn.Module):
    def __init__(self, hidden, heads):
        super().__init__()
        self.multihead_attention = Attention(hidden, heads)
        self.attention_norm, self.ff_norm = nn.LayerNorm(hidden, eps=EPS), nn.LayerNorm(hidden, eps=EPS)
        self.ff, self.act = nn.Linear(hidden, hidden), nn.GELU()

    def forward(self, x, pad):
        x = self.attention_norm(x + self.multihead_attention(x, pad))
        return self.ff_norm(x + self.act(self.ff(x)))


class Rep(nn.Module):
    def __init__(self):
        super().__init__()
        self.padding_tkn, self.mask_tkn = PAD, MASK
        self.aa_embed_layer = nn.Embedding(VOCAB, HIDDEN, padding_idx=PAD)
        self.encoder_blocks = nn.ModuleList([Block(HIDDEN, HEADS) for _ in range(BLOCKS)])
        self.layer_norm_after_encoder_blocks = nn.LayerNorm(HIDDEN, eps=EPS)

    def forward(self, tokens):
        pad = tokens.eq(self.padding_tkn)
        x = self.aa_embed_layer(tokens)
        for block in self.encoder_blocks:
            x = block(x, pad)
        return self.layer_norm_after_encoder_blocks(x)


class Head(nn.Module):
    def __init__(self, weights):
        super().__init__()
        self.dense, self.norm = nn.Linear(HIDDEN, HIDDEN), nn.LayerNorm(HIDDEN, eps=EPS)
        self.weights = weights                                 # the tie: one Parameter object, two names
        self.bias = nn.Parameter(torch.zeros(VOCAB))

    def forward(self, x):
        return self.norm(nn.functional.gelu(self.dense(x))) @ self.weights.T + self.bias


class Native(nn.Module):
    def __init__(self):
        super().__init__()
        self.AbRep = Rep()
        self.AbHead = Head(self.AbRep.aa_embed_layer.weight)

    def forward(self, tokens):
        return self.AbHead(self.AbRep(tokens))


def make_native(seed=0):
    torch.manual_seed(seed)
    native = Native()
    with torch.no_grad():
        embedding = native.AbRep.aa_embed_layer
        embedding.weight.normal_(0, 1.0)
        embedding.weight[PAD].zero_()
        generator = torch.Generator().manual_seed(1000 + seed)
        for module in native.modules():
            if isinstance(module, nn.LayerNorm):                # a non-identity affine: the pre- and post-norm states differ
                module.weight.copy_(1 + 0.3 * torch.randn(module.weight.shape, generator=generator))
                module.bias.copy_(0.3 * torch.randn(module.bias.shape, generator=generator))
        native.AbHead.bias[serial.ABLANG_END_ID] = 30.0         # a special token with a large logit
    return native


def make_model(spec, *, seed=0, release="1"):
    native = make_native(seed)
    record = {"weights_sha256": release * 64, "hparams_sha256": "2" * 64,
              "parameters": sum(p.numel() for p in native.parameters()),
              "native_source_sha256": {"ablang2/models/ablang2/ablang.py": "3" * 64},
              "mapping": {"kwargs": dict(HPARAMS), "renamed": {"pad_tkn": "padding_tkn"}}}
    return ab.ConditionedAbLang2(ab.NativeAbLang2(native, dict(HPARAMS), record), spec, pointer_positions=16)


def set_tables(model, seed=7):
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for table in (model.condition_family, model.condition_bin, model.condition_assay):
            table.weight.copy_(0.3 * torch.randn(table.weight.shape, generator=generator))
        model.condition_family.weight[1] = FAMILY_AFFINITY
        model.condition_bin.weight[2] = BIN_HIGH
        model.condition_assay.weight[0] = ASSAY_TA
        model.condition_assay.weight[1] = ASSAY_TB


def policy(spec=SPEC, *, seed=0, tables=True, release="1", **kwargs):
    model = make_model(spec, seed=seed, release=release)
    if spec is not None and tables:
        set_tables(model)
    return AbLang2Policy(model, **kwargs)


def rotaries(pol):
    return [block.multihead_attention.rotary for block in pol.model.native.AbRep.encoder_blocks]


class Tap:
    """Every batch the native trunk is asked to run: a forward pre-hook on the native root (so a refusal before the first forward
    leaves ``batches == []``)."""

    def __init__(self, pol):
        self.batches, self.rows = [], []
        pol.model.native.register_forward_pre_hook(self)

    def __call__(self, module, args):
        self.batches.append(int(args[0].shape[0]))
        self.rows.extend(args[0].tolist())


# -- the independent oracles --------------------------------------------------------------------------------------------------------------

def run_native(model, row, injection):
    """One row through the fixture's own modules: embed, add the literal injection at the non-pad slots, blocks, final norm, head.
    Returns ``(head input, logits)``. It never uses the wrapper's injection hook or the policy's capture hook."""
    native = model.native
    with torch.no_grad():
        native.eval()
        tokens = torch.tensor([row])
        pad = tokens.eq(PAD)
        x = native.AbRep.aa_embed_layer(tokens)
        if injection is not None:
            x = x + injection[None, None, :] * (~pad)[..., None]
        for block in native.AbRep.encoder_blocks:
            x = block(x, pad)
        x = native.AbRep.layer_norm_after_encoder_blocks(x)
        return x[0], native.AbHead(x)[0]


def hand_pll(model, views, injection):
    """``sum over views of logits[target] - logsumexp(logits[1:21])`` at the query slot: the twenty canonical native ids are 1..20."""
    total = 0.0
    for row, slot, target in views:
        at = run_native(model, row, injection)[1][slot]
        total += float(at[target] - torch.logsumexp(at[1:21], dim=0))
    return total


def hand_views(seq):
    """The native rows written from ``<0> VH <22> <25> [<0> VL <22>]``: one view per edit site, that residue replaced by 23."""
    heavy, light = [AB_IDS[r] for r in seq.heavy], [AB_IDS[r] for r in (seq.light or "")]
    views = []
    for chain, index in seq.edit_sites:
        h, l = list(heavy), list(light)
        chain_ids = h if chain == H else l
        target, chain_ids[index] = chain_ids[index], 23
        views.append(([0, *h, 22, 25] + ([0, *l, 22] if light else []), 1 + index if chain == H else len(heavy) + 4 + index, target))
    return views


def capture_head_input(model, row, triple):
    """The actual input of ``AbHead`` for one row run alone, captured by a hook registered HERE."""
    seen = []
    handle = model.native.AbHead.register_forward_pre_hook(lambda _module, args: seen.append(args[0].detach().clone()))
    try:
        with torch.no_grad():
            model.eval()
            model.forward(torch.tensor([row]), condition_indices=None if triple is None else torch.tensor([triple]))
    finally:
        handle.remove()
    assert len(seen) == 1
    return seen[0][0]


def snapshot(model):
    return {key: value.detach().clone() for key, value in model.state_dict().items()}


def assert_unchanged(model, before):
    """EVERY receiver tensor (both names of the tie included) is what it was."""
    after = model.state_dict()
    assert set(after) == set(before)
    for key, value in before.items():
        assert torch.equal(after[key], value), f"{key} changed"


# =====================================================================================================================================
# 0. The fixture is the shape it claims, and the oracle agrees with the wrapper before anything else is built on it
# =====================================================================================================================================

def test_the_fixture_and_the_literal_rows_are_what_the_other_tests_assume():
    pol = policy()
    native = pol.model.native
    assert native.AbHead.weights is native.AbRep.aa_embed_layer.weight                       # the release's tie, by object
    assert hand_views(PAIRED) == PAIRED_VIEWS and hand_views(HEAVY_ONLY) == HEAVY_ONLY_VIEWS
    assert [serial.ablang_token_ids(serial.Construct(s.heavy, s.light or "", (), source="t", record_id="t")) for s in
            (PAIRED, HEAVY_ONLY)] == [tuple(SHORT_ROW), tuple(HEAVY_ONLY_ROW)]               # the unmasked rows the readout reads
    # Full-vocabulary normalisation must be visibly wrong, or the canonical renormalisation is not tested at all.
    row, slot, target = PAIRED_VIEWS[0]
    at = run_native(pol.model, row, None)[1][slot]
    assert abs(float(at[target] - torch.logsumexp(at, dim=0)) - float(at[target] - torch.logsumexp(at[1:21], dim=0))) > 5.0
    # The wrapper's own injection (looked up through the tables) equals the literal sum of the four authored rows.
    tokens = torch.tensor([SHORT_ROW])
    with torch.no_grad():
        wrapped = pol.model.forward(tokens, condition_indices=torch.tensor([A_TRIPLE]))
    torch.testing.assert_close(wrapped[0], run_native(pol.model, SHORT_ROW, INJECTION["A"])[1], atol=1e-5, rtol=1e-5)
    assert pol.model.condition_spec.encode(A) == A_TRIPLE and pol.model.condition_spec.encode(B) == B_TRIPLE


# =====================================================================================================================================
# 1. PLL and chunking
# =====================================================================================================================================

BATCH = [with_request(PAIRED, A), HEAVY_ONLY, PAIRED, with_request(HEAVY_ONLY, B), with_request(PAIRED, B)]


@pytest.mark.parametrize("chunk", [None, 1], ids=["all-views-at-once", "one-view-per-forward"])
def test_the_score_is_the_sum_of_single_site_canonical_masked_log_probabilities(chunk):
    """Hand-worked: for ``VH="MC", VL="Y"`` and sites H1, L0 the two views are ``[0,1,23,22,25,0,18,22]`` (slot 2, target C=11) and
    ``[0,1,11,22,25,0,23,22]`` (slot 6, target Y=18). Each is ``logit[target] - logsumexp(logits[1:21])``, and the candidate's score is
    their SUM. The heavy-only row ends ``22,25``. Named and absent requests are interleaved, so the order, the per-candidate request and
    the chunk size are all visible; the fixture's ``<end>`` logit makes a full-vocabulary normalisation fail by more than 5 nats."""
    pol = policy(score_batch_size=chunk)
    tap = Tap(pol)
    scored = pol.score_sequences(BATCH)
    views = [PAIRED_VIEWS, HEAVY_ONLY_VIEWS, PAIRED_VIEWS, HEAVY_ONLY_VIEWS, PAIRED_VIEWS]
    injections = [INJECTION["A"], None, None, INJECTION["B"], INJECTION["B"]]
    expected = [hand_pll(pol.model, v, i) for v, i in zip(views, injections)]
    assert scored.values == pytest.approx(expected, abs=1e-5)
    assert scored.mode is ScoringMode.MASKED_PLL and scored.direction is ScoreDirection.HIGHER_IS_BETTER and scored.calls == 5
    assert "canonical" in scored.detail and "log p(candidate residue" in scored.detail
    assert all(isinstance(v, float) and v < 0 for v in scored.values) and len({round(v, 5) for v in scored.values}) == 5
    assert tap.rows == [row for candidate in views for row, _, _ in candidate]                 # the literal rows, in input order
    assert tap.batches == ([2, 1, 2, 1, 2] if chunk is None else [1] * 8) and max(tap.batches) == (2 if chunk is None else 1)
    assert abs(scored.values[0] - scored.values[2]) > 1e-3 and abs(scored.values[3] - scored.values[1]) > 1e-3      # a request moves the score
    assert abs(scored.values[0] - scored.values[4]) > 1e-3                                                          # A and B are different rows


def test_chunk_size_changes_the_number_of_forwards_and_not_the_score():
    whole, single = policy().score_sequences(BATCH).values, policy(score_batch_size=1).score_sequences(BATCH).values
    assert whole == pytest.approx(single, abs=1e-5)


def test_a_request_the_policy_has_no_row_for_is_scored_only_through_its_decoded_triple():
    """Swapping the two assay rows must swap the A and B scores: an implementation that ignores the assay index, or sorts the assay
    order differently from the spec, passes the absent-request cases and fails here."""
    pol = policy()
    a, b = (pol.score_sequences([with_request(PAIRED, c)]).values[0] for c in (A, B))
    with torch.no_grad():
        swap = pol.model.condition_assay.weight[:2].clone()
        pol.model.condition_assay.weight[0], pol.model.condition_assay.weight[1] = swap[1], swap[0]
    assert pol.score_sequences([with_request(PAIRED, A)]).values[0] == pytest.approx(b, abs=1e-5)
    assert pol.score_sequences([with_request(PAIRED, B)]).values[0] == pytest.approx(a, abs=1e-5)


# =====================================================================================================================================
# 2. Refusal and restoration
# =====================================================================================================================================

def test_refusals_precede_the_first_forward_and_the_exact_budget_succeeds():
    pol = policy(max_positions=8)                                                         # the paired "MC"|"Y" row is exactly 8 tokens
    tap = Tap(pol)
    unknown = Condition(family="affinity", bin="high", assay="tZ")
    cases = [(AntibodySequence("MC", "Y", edit_spans=((H, 0, 1),), edit_sites=((H, 1),)), UnsupportedCapability, "edit_spans"),
             (AntibodySequence("MC", "Y"), ValueError, "at least one edit site"),
             (with_request(PAIRED, unknown), ValueError, "not enrolled"),
             (AntibodySequence("MCY", "Y", edit_sites=((H, 1),)), ValueError, "needs 9 positions, budget 8")]
    for bad, error, match in cases:
        with pytest.raises(error, match=match):
            pol.score_sequences([PAIRED, bad])                                            # the bad candidate comes AFTER a valid one
    assert tap.batches == []
    assert pol.score_sequences([PAIRED]).calls == 1 and tap.batches == [2]                 # control: equality with the budget succeeds
    bare = policy(None)
    bare_tap = Tap(bare)
    with pytest.raises(UnsupportedCapability, match="unconditioned"):
        bare.score_sequences([PAIRED, with_request(PAIRED, A)])
    assert bare_tap.batches == [] and bare.score_sequences([PAIRED]).calls == 1 and bare.capabilities.supports_conditions is False


def test_a_named_request_on_a_detached_injection_hook_is_refused_not_ignored():
    pol = policy()
    pol.model.disable_conditioning()
    with pytest.raises(ValueError, match="detached"):
        pol.score_sequences([with_request(PAIRED, A)])
    assert pol.score_sequences([PAIRED]).calls == 1                                       # an absent request needs no hook


def dplm_policy():
    from test_dplm_policy import conditioned
    return DPLMPolicy(conditioned(SPEC, seed=1))


@pytest.mark.parametrize("make", [lambda: policy(), dplm_policy], ids=["ablang2", "dplm"])
def test_the_scoring_mode_is_resolved_and_validated_on_both_adapters_even_for_an_empty_batch(make):
    """``ScoringMode`` is a ``str`` enum: ``"masked_pll" == ScoringMode.MASKED_PLL``, so a value-first comparison would accept the raw
    string. A member this adapter does not implement is ``UnsupportedCapability``; a non-member is ``ValueError``."""
    pol = make()
    batch = [PAIRED]
    omitted = pol.score_sequences(batch).values
    assert pol.score_sequences(batch, mode=None).values == omitted == pol.score_sequences(batch, mode=ScoringMode.MASKED_PLL).values
    for member in (ScoringMode.SYNTHETIC, ScoringMode.EXACT_AR, ScoringMode.DIFFUSION_ELBO):
        with pytest.raises(UnsupportedCapability):
            pol.score_sequences(batch, mode=member)
    for raw in ("masked_pll", "MASKED_PLL", 1, True):
        with pytest.raises(ValueError, match="ScoringMode"):
            pol.score_sequences(batch, mode=raw)
    empty = pol.score_sequences([])
    assert empty.values == () and empty.calls == 0 and empty.mode is ScoringMode.MASKED_PLL
    assert pol.score_sequences([], mode=ScoringMode.MASKED_PLL).values == ()
    with pytest.raises(ValueError, match="ScoringMode"):
        pol.score_sequences([], mode="masked_pll")
    with pytest.raises(UnsupportedCapability):
        pol.score_sequences([], mode=ScoringMode.SYNTHETIC)


def mixed_tree(pol):
    """A tree whose flags are NOT uniform: a training root with an eval block, an eval head and an eval table."""
    model = pol.model
    model.train()
    model.native.AbRep.encoder_blocks[0].eval()
    model.native.AbHead.eval()
    model.condition_assay.eval()
    return [(module, module.training) for module in model.modules()]


def hooks_of(pol):
    return [(module, tuple(module._forward_pre_hooks), tuple(module._forward_hooks)) for module in pol.model.modules()]


@pytest.mark.parametrize("operation", ["score", "represent"])
@pytest.mark.parametrize("failing", ["second-block", "head"])
def test_a_forward_that_raises_restores_every_flag_and_leaves_no_temporary_hook_or_injection(operation, failing):
    pol = policy()
    flags, hooks = mixed_tree(pol), hooks_of(pol)
    assert any(flag for _, flag in flags) and any(not flag for _, flag in flags)

    def explode(*_args, **_kwargs):
        raise RuntimeError("forced forward failure")

    target = pol.model.native.AbRep.encoder_blocks[1] if failing == "second-block" else pol.model.native.AbHead
    target.forward = explode
    call = (lambda: pol.score_sequences([with_request(PAIRED, A)])) if operation == "score" else \
        (lambda: pol.representation([with_request(PAIRED, A)]))
    with pytest.raises(RuntimeError, match="forced forward failure"):
        call()
    assert [(module, module.training) for module in pol.model.modules()] == flags                       # each flag, individually
    assert hooks_of(pol) == hooks                                                                       # the capture hook was removed
    assert getattr(pol.model.native.AbRep.encoder_blocks[0], pol.model._slot) is None                   # and no injection was left behind
    del target.forward
    assert call() is not None                                                                           # the policy still works


# =====================================================================================================================================
# 3. Representation
# =====================================================================================================================================

def test_the_readout_is_the_actual_head_input_pooled_and_per_residue_in_input_order_with_mixed_requests():
    """Oracle: each row is run ALONE and its head input captured by a hook registered in this test; the pooled value is the mean over
    every slot of the row (the delimiters included) and the per-residue value the hand-picked amino-acid slots. The policy batches them
    TOGETHER (padded beside a 17-token row), with absent and named requests mixed in one input batch. The pre-final-norm state is
    different from the head input (non-identity affine), the named rows differ from the absent row of the same text, and the edit sites
    of the last sequence must not mask anything."""
    pol = policy()
    seqs = [PAIRED, with_request(PAIRED, A), AntibodySequence("MCYWVLK", "DEFGH"), with_request(HEAVY_ONLY, B),
            AntibodySequence("MC", "Y", edit_sites=((H, 1), (L, 0)))]
    rows, slots, triples = [SHORT_ROW, SHORT_ROW, LONG_ROW, HEAVY_ONLY_ROW, SHORT_ROW], \
        [SHORT_SLOTS, SHORT_SLOTS, LONG_SLOTS, HEAVY_ONLY_SLOTS, SHORT_SLOTS], [None, A_TRIPLE, None, B_TRIPLE, None]
    states = [capture_head_input(pol.model, row, triple) for row, triple in zip(rows, triples)]
    for state, row, injection in zip(states, rows, (None, INJECTION["A"], None, INJECTION["B"], None)):       # the captures are the head inputs
        torch.testing.assert_close(state, run_native(pol.model, row, injection)[0], atol=1e-5, rtol=1e-5)
    tap = Tap(pol)

    pooled = pol.representation(seqs)
    assert tuple(pooled.shape) == (5, HIDDEN) and pooled.device == pol.model.condition_family.weight.device
    for i, state in enumerate(states):
        torch.testing.assert_close(pooled[i], state.mean(dim=0), atol=1e-5, rtol=1e-5)
    assert tap.batches == [3, 2]                                       # the three absent requests together, the two named ones together
    assert not torch.allclose(pooled[0], pooled[1], atol=1e-4)         # same text: a named request really conditioned its row
    torch.testing.assert_close(pooled[0], pooled[4], atol=1e-6, rtol=1e-6)    # the edit sites of seq 4 masked nothing
    pre_norm = pol.model.representation(torch.tensor([SHORT_ROW]))     # the model-level readout is the PRE-final-norm last block
    assert not torch.allclose(pre_norm[0], pooled[0], atol=1e-3)

    per_residue = pol.representation(seqs, per_residue=True)
    assert isinstance(per_residue, list) and [tuple(t.shape) for t in per_residue] == [(3, 8), (3, 8), (12, 8), (4, 8), (3, 8)]
    for i, state in enumerate(states):
        torch.testing.assert_close(per_residue[i], state[slots[i]], atol=1e-5, rtol=1e-5)
    assert len(pol.model.native.AbHead._forward_pre_hooks) == 0         # the temporary capture hook is gone


def test_a_short_row_reads_the_same_alone_and_padded_beside_a_longer_row_and_empty_input_runs_no_forward():
    pol = policy()
    tap = Tap(pol)
    alone = pol.representation([PAIRED])
    beside = pol.representation([AntibodySequence("MCYWVLK", "DEFGH"), PAIRED])[1:2]
    torch.testing.assert_close(alone, beside, atol=1e-5, rtol=1e-5)
    padded_mean = capture_head_input(pol.model, SHORT_ROW + [PAD] * 9, None).mean(dim=0)
    assert not torch.allclose(alone[0], padded_mean, atol=1e-4)           # the mean is over the row's OWN tokens, not the padded width
    tap.batches.clear()
    pooled, residues = pol.representation([]), pol.representation([], per_residue=True)
    assert tuple(pooled.shape) == (0, HIDDEN) and pooled.device == pol.model.condition_family.weight.device and residues == []
    assert tap.batches == []


def test_representation_refusals_precede_the_first_forward():
    pol = policy(max_positions=8)
    tap = Tap(pol)
    unknown = Condition(family="affinity", bin="high", assay="tZ")
    for bad, error in ((AntibodySequence("MC", "Y", edit_spans=((H, 0, 1),)), UnsupportedCapability), (with_request(PAIRED, unknown), ValueError),
                       (AntibodySequence("MCY", "Y"), ValueError)):
        for per_residue in (False, True):
            with pytest.raises(error):
                pol.representation([PAIRED, bad], per_residue=per_residue)
    with pytest.raises(ValueError, match="per_residue"):
        pol.representation([PAIRED], per_residue=1)
    with pytest.raises(UnsupportedCapability, match="unconditioned"):
        policy(None).representation([with_request(PAIRED, A)])
    assert tap.batches == []
    assert pol.representation([PAIRED]).shape == (1, HIDDEN) and tap.batches == [1]       # equality with the budget succeeds


def test_the_model_level_readout_keeps_its_meaning_and_the_head_input_is_the_post_norm_state():
    """``ConditionedAbLang2.representation`` is the mean of the LAST BLOCK's output (before ``layer_norm_after_encoder_blocks``); the
    new ``head_input_states`` is what ``AbHead`` receives (after it). The existing ``_TokenIdentity`` regression (6 and 2) is untouched."""
    pol = policy()
    model, tokens = pol.model, torch.tensor([SHORT_ROW])
    seen = []
    handle = model.native.AbRep.encoder_blocks[-1].register_forward_hook(lambda _m, _a, out: seen.append(out.detach().clone()))
    with torch.no_grad():
        model.eval()
        pooled = model.representation(tokens)
    handle.remove()
    torch.testing.assert_close(pooled[0], seen[0][0].mean(dim=0), atol=1e-6, rtol=1e-6)
    with torch.no_grad():
        head = model.head_input_states(tokens)
    torch.testing.assert_close(head[0], capture_head_input(model, SHORT_ROW, None), atol=0, rtol=0)
    expected = model.native.AbRep.layer_norm_after_encoder_blocks(seen[0])
    torch.testing.assert_close(head, expected, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(head, seen[0], atol=1e-3)
    assert len(model.native.AbHead._forward_pre_hooks) == 0 and len(model.native.AbRep.encoder_blocks[-1]._forward_hooks) == 0
    bare = make_model(None)
    del bare.native.AbHead
    with pytest.raises(ValueError, match="no AbHead"):
        bare.head_input_states(torch.zeros((1, 2), dtype=torch.long))


# =====================================================================================================================================
# 4. Checkpoint
# =====================================================================================================================================

@pytest.mark.parametrize("conditioned_flag", [True, False], ids=["conditioned", "unconditioned"])
def test_a_saved_policy_reloads_into_an_independently_initialised_receiver(conditioned_flag, tmp_path):
    spec = SPEC if conditioned_flag else None
    source, receiver = policy(spec, seed=0), policy(spec, seed=5, tables=False)                   # same base identity, other values
    batch = [PAIRED, HEAVY_ONLY] + ([with_request(PAIRED, A), with_request(HEAVY_ONLY, B)] if conditioned_flag else [])
    assert receiver.state_sha256() != source.state_sha256() and receiver.score_sequences(batch).values != source.score_sequences(batch).values
    parameters = {name: id(p) for name, p in receiver.model.named_parameters()}
    path = tmp_path / "policy.pt"
    source.save_checkpoint(path)
    record = receiver.load_checkpoint(path)
    assert record == {"format": ab.ConditionedAbLang2.FORMAT, "keys": len(source.model.state_dict())}
    assert receiver.state_sha256() == source.state_sha256() == source.weight_fingerprint()
    assert receiver.score_sequences(batch).values == source.score_sequences(batch).values          # exactly, not approximately
    native = receiver.model.native
    assert native.AbHead.weights is native.AbRep.aa_embed_layer.weight                           # the tie survived, as ONE object
    assert {name: id(p) for name, p in receiver.model.named_parameters()} == parameters             # restored in place
    state = receiver.model.state_dict()
    assert torch.equal(state["native.AbHead.weights"], state["native.AbRep.aa_embed_layer.weight"])


def refusal_cases():
    early = "native.AbRep.encoder_blocks.0.ff.weight"

    def alias(state, receiver):
        state[early] = state[early] + 1.0
        state["native.AbHead.weights"] = state["native.AbHead.weights"] + 1.0              # the embedding key keeps its own value

    def sparse(state, receiver):
        state[early] = state[early] + 1.0                                                     # an observably different VALID tensor, early
        state["pointer.weight"] = state["pointer.weight"].to_sparse()                          # a sparse tensor of the right shape and dtype, late

    def broken_tie(state, receiver):
        native = receiver.model.native
        native.AbHead.weights = nn.Parameter(native.AbHead.weights.detach().clone())

    return [pytest.param(SPEC, dict(release="9"), None, "was built over", id="wrong-base"),
            pytest.param(SPEC, dict(spec=ConditionSpec(assays=("tA", "tC"))), None, "Condition vocabulary mismatch", id="renamed-assay"),
            pytest.param(None, dict(spec=SPEC), None, "unconditioned model and this one is conditioned", id="unconditioned-into-conditioned"),
            pytest.param(SPEC, dict(spec=None), None, "conditioned model and this one is unconditioned", id="conditioned-into-unconditioned"),
            pytest.param(SPEC, {}, alias, "tied output projection differs", id="disagreeing-aliases"),
            pytest.param(SPEC, {}, broken_tie, "no longer the input embedding", id="broken-receiver-tie"),
            pytest.param(SPEC, {}, sparse, "dense strided", id="late-sparse-tensor")]


@pytest.mark.parametrize("source_spec,receiver_kwargs,mutate,match", refusal_cases())
def test_a_refused_load_leaves_every_receiver_tensor_untouched(source_spec, receiver_kwargs, mutate, match):
    source = policy(source_spec)
    state, meta = source.checkpoint_state()
    state = dict(state)
    receiver = policy(**{"spec": SPEC, "seed": 5, "tables": False, **receiver_kwargs})
    if mutate is not None:
        mutate(state, receiver)
    before, hash_before = snapshot(receiver.model), receiver.state_sha256()
    with pytest.raises(ValueError, match=match):
        receiver.load_checkpoint_state(state, meta)
    assert_unchanged(receiver.model, before)
    assert receiver.state_sha256() == hash_before


def test_the_refusal_cases_are_refusals_of_a_valid_load_and_not_of_the_fixture():
    """Positive controls. The late-sparse and disagreeing-alias states, repaired, DO load and DO move the early tensor: the refusals above
    are therefore about the one bad tensor, and a copy-then-check implementation would have changed the receiver before refusing."""
    early = "native.AbRep.encoder_blocks.0.ff.weight"
    source = policy()
    state, meta = source.checkpoint_state()
    consistent = dict(state)
    consistent[early] = state[early] + 1.0
    consistent["native.AbHead.weights"] = consistent["native.AbRep.aa_embed_layer.weight"] = state["native.AbHead.weights"] + 1.0
    receiver = policy(seed=5, tables=False)
    receiver.load_checkpoint_state(consistent, meta)
    assert torch.equal(receiver.model.state_dict()[early], consistent[early])
    assert not torch.equal(receiver.model.state_dict()[early], state[early])
    native = receiver.model.native
    assert native.AbHead.weights is native.AbRep.aa_embed_layer.weight and torch.equal(native.AbHead.weights, consistent["native.AbHead.weights"])
    dense = dict(state)
    dense[early] = state[early] + 1.0
    other = policy(seed=5, tables=False)
    other.load_checkpoint_state(dense, meta)
    assert torch.equal(other.model.state_dict()[early], dense[early])


@pytest.mark.parametrize("kind", ["meta", "quantized", "nested"])
def test_meta_quantized_and_nested_tensors_are_refused_before_their_contents_are_inspected(kind):
    source = policy()
    state, meta = source.checkpoint_state()
    state = dict(state)
    original = state["pointer.weight"]
    if kind == "meta":
        state["pointer.weight"] = torch.empty(original.shape, device="meta")
    elif kind == "quantized":
        state["pointer.weight"] = torch.quantize_per_tensor(original, scale=0.1, zero_point=0, dtype=torch.qint8)
    else:
        state["pointer.weight"] = torch.nested.nested_tensor([original[:8].clone(), original[8:].clone()])
    receiver = policy(seed=5, tables=False)
    before = snapshot(receiver.model)
    with pytest.raises(ValueError, match="dense strided"):
        receiver.load_checkpoint_state(state, meta)
    assert_unchanged(receiver.model, before)


def test_a_commit_that_fails_after_the_copy_is_rolled_back_to_the_exact_prior_state():
    """A load-state-dict post hook runs AFTER every tensor has been copied: the realistic unexpected commit-time failure. The receiver
    must come back to its previous values (every unique destination tensor, the tied one once), with its parameter objects and its tie."""
    source = policy()
    state, meta = source.checkpoint_state()
    receiver = policy(seed=5, tables=False)
    parameters = {name: id(p) for name, p in receiver.model.named_parameters()}
    before = snapshot(receiver.model)

    def explode(_module, _incompatible):
        raise RuntimeError("forced commit failure")

    handle = receiver.model.register_load_state_dict_post_hook(explode)
    with pytest.raises(RuntimeError, match="forced commit failure"):
        receiver.load_checkpoint_state(state, meta)
    assert_unchanged(receiver.model, before)
    native = receiver.model.native
    assert native.AbHead.weights is native.AbRep.aa_embed_layer.weight and {n: id(p) for n, p in receiver.model.named_parameters()} == parameters
    handle.remove()
    receiver.load_checkpoint_state(state, meta)                                                           # control: without the fault it commits
    assert receiver.state_sha256() == source.state_sha256()


def test_an_interrupted_save_leaves_an_existing_valid_checkpoint_byte_identical(tmp_path, monkeypatch):
    source = policy()
    path = tmp_path / "policy.pt"
    source.save_checkpoint(path)
    original = path.read_bytes()

    def interrupted(_payload, stream):
        stream.write(b"partial file")
        raise OSError("disk full")

    monkeypatch.setattr(torch, "save", interrupted)
    with pytest.raises(OSError, match="disk full"):
        source.save_checkpoint(path)
    assert path.read_bytes() == original and list(tmp_path.iterdir()) == [path]
    monkeypatch.undo()
    receiver = policy(seed=5, tables=False)
    receiver.load_checkpoint(path)                                                                        # the surviving file still loads
    assert receiver.state_sha256() == source.state_sha256()


def test_the_checkpoint_file_loads_tensors_only(tmp_path):
    path = tmp_path / "policy.pt"
    path.write_bytes(b"not a checkpoint")
    with pytest.raises(ValueError, match="not a readable checkpoint"):
        policy().load_checkpoint(path)


# -- the release loader: the incoming alias is checked BEFORE ``load_state_dict`` ------------------------------------------------------------------

FAKE_NATIVE = """
import torch


class AbLang(torch.nn.Module):
    def __init__(self, vocab_size, hidden_embed_size, n_attn_heads, n_encoder_blocks, padding_tkn, mask_tkn, layer_norm_eps=1e-12,
                 a_fn="gelu", dropout=0.0):
        super().__init__()
        self.AbRep = torch.nn.Module()
        self.AbRep.aa_embed_layer = torch.nn.Embedding(vocab_size, hidden_embed_size, padding_idx=padding_tkn)
        self.AbHead = torch.nn.Module()
        self.AbHead.weights = self.AbRep.aa_embed_layer.weight
"""


def fake_release(tmp_path, *, disagree):
    package = tmp_path / "package"
    directory = package / "ablang2" / "models" / "ablang2"
    directory.mkdir(parents=True)
    (package / "ablang2" / "__init__.py").write_text("")
    for name, text in (("ablang.py", FAKE_NATIVE), ("encoderblock.py", ""), ("tokenizers.py", ""), ("vocab.py", "")):
        (directory / name).write_text(text)
    root = tmp_path / "weights"
    root.mkdir()
    (root / "hparams.json").write_text(json.dumps({
        "name": "fake", "vocab_size": 26, "hidden_embed_size": 4, "n_attn_heads": 2, "n_encoder_blocks": 1, "pad_tkn": 21, "mask_tkn": 23,
        "start_tkn": 0, "end_tkn": 22, "sep_tkn": 25, "layer_norm_eps": 1e-12, "a_fn": "gelu", "dropout": 0.0}))
    torch.manual_seed(3)
    table = torch.randn(26, 4)
    torch.save({"AbRep.aa_embed_layer.weight": table.clone(), "AbHead.weights": table + (1.0 if disagree else 0.0)}, root / "model.pt")
    return package, root


@pytest.fixture
def private_modules():
    before = {key for key in sys.modules if key.startswith("_smallantibodygen_ablang2_")}
    yield
    for key in tuple(sys.modules):
        if key.startswith("_smallantibodygen_ablang2_") and key not in before:
            del sys.modules[key]


def test_the_release_loader_refuses_disagreeing_aliases_before_it_loads_anything(tmp_path, monkeypatch, private_modules):
    """The old post-load check read the SAME destination parameter twice (the tie makes both names one tensor) and so could never see
    two conflicting SOURCE values: this checkpoint used to load, silently keeping whichever alias was written last. The incoming
    aliases are now compared before ``load_state_dict`` runs, and ``load_state_dict`` is never reached."""
    package, root = fake_release(tmp_path, disagree=True)
    loads = []
    real = nn.Module.load_state_dict
    monkeypatch.setattr(nn.Module, "load_state_dict", lambda self, *a, **k: loads.append(1) or real(self, *a, **k))
    with pytest.raises(ValueError, match="tied output projection differs"):
        ab.load_pinned_ablang2(root, package_root=package, expect_parameters=False)
    assert loads == []
    agreeing, agreeing_root = fake_release(tmp_path / "ok", disagree=False)
    loaded = ab.load_pinned_ablang2(agreeing_root, package_root=agreeing, expect_parameters=False)         # control: the same release, agreeing
    assert loads == [1] and loaded.model.AbHead.weights is loaded.model.AbRep.aa_embed_layer.weight


def test_the_release_loader_refuses_a_checkpoint_that_lacks_one_alias(tmp_path, private_modules):
    package, root = fake_release(tmp_path, disagree=False)
    state = torch.load(root / "model.pt", weights_only=True)
    del state["AbHead.weights"]
    torch.save(state, root / "model.pt")
    with pytest.raises(ValueError, match="partial tie"):
        ab.load_pinned_ablang2(root, package_root=package, expect_parameters=False)


# =====================================================================================================================================
# 5. Identity and reference
# =====================================================================================================================================

def test_identity_does_not_drift_when_the_rotary_cache_warms_and_a_naive_hash_would():
    pol = policy()
    assert all(r.cached_freqs is None and int(r.cached_freqs_seq_len) == 0 for r in rotaries(pol))             # cold
    naive_cold = ab.hashlib.sha256(b"".join(buf.numpy().tobytes() for _, buf in pol.model.named_buffers())).hexdigest()
    cold = pol.identity()
    pol.score_sequences(BATCH)
    pol.representation([PAIRED, AntibodySequence("MCYWVLK", "DEFGH")])
    assert all(r.cached_freqs is not None and int(r.cached_freqs_seq_len) > 0 for r in rotaries(pol))          # warm: the cache really was written
    naive_warm = ab.hashlib.sha256(b"".join(buf.numpy().tobytes() for _, buf in pol.model.named_buffers())).hexdigest()
    assert naive_warm != naive_cold                                                                           # hashing every buffer WOULD drift
    assert pol.identity() == cold and json.dumps(cold, allow_nan=False)                                       # and ours does not


def test_a_stale_rotary_cache_cannot_decide_a_policy_result():
    """Poison the warmed cache (garbage frequencies, a counter that still claims to cover every length). A direct model forward trusts
    it and is wrong; the policy invalidates the lengths before each operation and is not."""
    pol = policy()
    clean = pol.score_sequences(BATCH).values
    clean_pooled = pol.representation([PAIRED, HEAVY_ONLY])
    tokens, slots = torch.tensor([PAIRED_VIEWS[0][0]]), [[2]]
    with torch.no_grad():
        pol.model.eval()
        direct_clean = pol.model.canonical_log_probs(tokens, slots)
        for rotary in rotaries(pol):
            rotary.cached_freqs = torch.full_like(rotary.cached_freqs, 7.0)
            rotary.cached_freqs_seq_len = torch.tensor(1000)
        assert not torch.allclose(pol.model.canonical_log_probs(tokens, slots), direct_clean, atol=1e-3)          # the poison matters
    assert pol.score_sequences(BATCH).values == clean
    for rotary in rotaries(pol):
        rotary.cached_freqs, rotary.cached_freqs_seq_len = torch.full_like(rotary.cached_freqs, 7.0), torch.tensor(1000)
    torch.testing.assert_close(pol.representation([PAIRED, HEAVY_ONLY]), clean_pooled, atol=1e-6, rtol=1e-6)


def test_a_weight_restore_invalidates_the_cached_lengths_so_a_direct_forward_is_not_stale():
    source = policy()
    with torch.no_grad():
        for rotary in rotaries(source):
            rotary.freqs.mul_(1.5)                                    # a persistent rotary frequency table: part of the state
    receiver = policy(seed=5, tables=False)
    receiver.score_sequences([PAIRED])                                # warm the receiver's cache under ITS OWN frequencies
    assert all(int(r.cached_freqs_seq_len) > 0 for r in rotaries(receiver))
    state, meta = source.checkpoint_state()
    receiver.load_checkpoint_state(state, meta)
    assert all(int(r.cached_freqs_seq_len) == 0 for r in rotaries(receiver))
    tokens = torch.tensor([SHORT_ROW])
    with torch.no_grad():
        torch.testing.assert_close(receiver.model.eval().forward(tokens), source.model.eval().forward(tokens), atol=1e-5, rtol=1e-5)


def test_a_failed_restore_also_invalidates_the_cached_lengths():
    receiver = policy(seed=5, tables=False)
    receiver.score_sequences([PAIRED])
    state, meta = policy().checkpoint_state()
    with pytest.raises(ValueError, match="was built over"):
        receiver.load_checkpoint_state(state, {**meta, "base_identity": {**meta["base_identity"], "weights_sha256": "x"}})
    assert all(int(r.cached_freqs_seq_len) == 0 for r in rotaries(receiver))


def test_every_weight_change_moves_both_fingerprints_and_every_live_setting_moves_the_config_digest_alone():
    pol = policy()
    base = pol.identity()
    assert pol.weight_fingerprint() == pol.state_sha256() == base["state_sha256"] and base["policy"] == "ablang2"
    assert {"policy", "capabilities", "lineage", "state_sha256", "condition_vocabulary_sha256", "effective_config",
            "effective_config_sha256"} <= set(base) and base["effective_config_sha256"] == digest(base["effective_config"])
    with torch.no_grad():
        pol.model.condition_assay.weight[0, 0] += 1.0                                      # a persistent weight
    edited = pol.identity()
    assert edited["state_sha256"] != base["state_sha256"] and pol.weight_fingerprint() == edited["state_sha256"]

    def digest_change(edit):
        subject = policy()
        reference = subject.identity()
        edit(subject)
        moved = subject.identity()
        assert moved["state_sha256"] == reference["state_sha256"] == subject.weight_fingerprint()                 # equal weight fingerprints
        return moved["effective_config_sha256"] != reference["effective_config_sha256"]

    attention = lambda p: p.model.native.AbRep.encoder_blocks[0].multihead_attention                                # noqa: E731
    assert digest_change(lambda p: setattr(attention(p), "scaling", attention(p).scaling * 2))                    # a live query scale
    assert digest_change(lambda p: setattr(p.model.native.AbRep.layer_norm_after_encoder_blocks, "eps", 1e-3))   # a live norm epsilon
    assert digest_change(lambda p: setattr(attention(p).rotary, "theta", 20.0))                                    # a rotary setting
    assert digest_change(lambda p: attention(p).rotary.dummy.add_(1))                                              # a non-persistent SEMANTIC buffer
    assert digest_change(lambda p: setattr(p, "max_positions", 99))
    assert digest_change(lambda p: p.model.disable_conditioning())                                                 # the injection hook
    assert digest_change(lambda p: setattr(p.model, "use_pointer", True))
    assert not digest_change(lambda p: setattr(p, "score_batch_size", 1))                                          # a chunk size is not identity
    assert not digest_change(lambda p: setattr(p, "name", "ablang2"))
    assert policy(score_batch_size=2).identity() == base_identity_of_default() and policy(name="renamed").identity()["policy"] == "renamed"


def base_identity_of_default():
    return policy().identity()


def test_a_trunk_that_contradicts_its_declaration_is_refused_not_described():
    pol = policy()
    pol.model.native.AbRep.padding_tkn = 7                                                  # the live pad id is not the serialisation's
    with pytest.raises(ValueError, match="pad id"):
        pol.identity()
    pol = policy()
    pol.model.native.AbRep.encoder_blocks[0].multihead_attention.head_dim = 3                # 2 heads of width 3 are not hidden size 8
    with pytest.raises(ValueError, match="head_dim"):
        pol.identity()
    pol = policy()
    native = pol.model.native
    native.AbHead.weights = nn.Parameter(native.AbHead.weights.detach().clone())            # a broken tie
    with pytest.raises(ValueError, match="no longer the input embedding"):
        pol.identity()


def test_the_frozen_reference_is_an_independent_policy_that_keeps_the_tie_its_own_hook_and_its_own_tables():
    source = policy(name="ablang2-mid", lineage=ModelLineage(stage="midtrained", adapter_kind="full"), max_positions=64, score_batch_size=1)
    named, absent = [with_request(PAIRED, A), with_request(HEAVY_ONLY, B)], [PAIRED, HEAVY_ONLY]
    reference = source.frozen_reference()
    assert isinstance(reference, AbLang2Policy) and reference is not source and reference.model is not source.model
    assert (reference.name, reference.lineage, reference.max_positions, reference.score_batch_size) == (
        "ablang2-mid", ModelLineage(stage="midtrained", adapter_kind="full"), 64, 1)
    assert reference.model.training is False and not any(p.requires_grad for p in reference.model.parameters())
    assert reference.identity() == source.identity() and reference.weight_fingerprint() == source.weight_fingerprint()
    native = reference.model.native
    assert native.AbHead.weights is native.AbRep.aa_embed_layer.weight and native.AbHead.weights is not source.model.native.AbHead.weights
    assert native.AbHead.weights.data_ptr() != source.model.native.AbHead.weights.data_ptr()
    tokens = torch.tensor([SHORT_ROW])
    parity = source.model.reference_parity(reference.model, tokens, condition_indices=torch.tensor([A_TRIPLE]))
    assert parity["max_abs_difference"] == 0.0 and parity["meaningful"] is True                  # nonzero rows: the hooks really are compared
    before = source.score_sequences(named).values
    assert reference.score_sequences(named).values == before and reference.score_sequences(absent).values == source.score_sequences(absent).values
    with torch.no_grad():                                                                       # change the SOURCE tables
        for table in (source.model.condition_family, source.model.condition_bin, source.model.condition_assay):
            table.weight.add_(0.5)
    moved = source.score_sequences(named).values
    assert moved != before and reference.score_sequences(named).values == before                # the reference kept its own copy
    reference.model.disable_conditioning()                                                      # disable the CLONE's hook ...
    assert source.model._handle is not None and source.score_sequences(named).values == moved   # ... the source still conditions correctly
    with pytest.raises(ValueError, match="detached"):
        reference.score_sequences(named)
    assert reference.score_sequences(absent).values == source.score_sequences(absent).values


def test_lineage_is_preserved_for_none_and_full_and_refused_for_adapter_states_this_wrapper_cannot_verify():
    kept = ModelLineage(stage="posttrained", adapter_kind="full", parent_checkpoint_sha256="a" * 64, midtraining_spec_sha256="b" * 64)
    pol = policy(lineage=kept)
    assert pol.lineage == kept and pol.identity()["lineage"] == kept.document() and policy().lineage == ModelLineage()
    for bad in (ModelLineage(adapter_kind="lora"), ModelLineage(adapter_kind="reft"), ModelLineage(merged_from_lora=True)):
        with pytest.raises(ValueError, match="no adapter state to verify"):
            policy(lineage=bad)
    with pytest.raises(ValueError, match="ModelLineage"):
        policy(lineage="midtrained")
    assert policy(SPEC).identity()["lineage"]["adapter_kind"] == "none"                          # condition tables alone establish no provenance


@pytest.mark.parametrize("bad", [True, False, 0, -1, 1.5, "3", b"3", float("nan")])
@pytest.mark.parametrize("field", ["max_positions", "score_batch_size"])
def test_the_budgets_are_none_or_a_strictly_positive_integer(field, bad):
    with pytest.raises(ValueError, match=field):
        AbLang2Policy(make_model(SPEC), **{field: bad})
    for good in (None, 1, 512):
        assert getattr(AbLang2Policy(make_model(SPEC), **{field: good}), field) == good


def test_the_policy_declares_what_it_does_and_does_not_do():
    pol, bare = policy(), policy(None)
    for subject, conditioned_flag in ((pol, True), (bare, False)):
        caps = subject.capabilities
        assert (caps.family, caps.default_scoring_mode, caps.supports_exact_logprob, caps.supports_bf16, caps.supports_conditions,
                caps.supports_paired, caps.supports_variable_length, caps.supports_sampling, caps.supports_representation) == (
            "masked_lm", ScoringMode.MASKED_PLL, False, False, conditioned_flag, True, True, False, True)
    with pytest.raises(UnsupportedCapability):
        pol.sample(["x"])
    assert pol.max_positions is None                                                               # the release declares no position limit
    with pytest.raises(ValueError, match="ConditionedAbLang2"):
        AbLang2Policy(object())


def test_the_factory_wraps_the_models_own_factory_and_refuses_bad_arguments_before_reading_weights(tmp_path, monkeypatch):
    calls = []

    def fake_loader(weights_root, *, package_root, device="cpu", expect_parameters=True):
        calls.append((Path(weights_root), Path(package_root), device))
        record = {"weights_sha256": "1" * 64, "hparams_sha256": "2" * 64, "parameters": 1}
        return ab.NativeAbLang2(make_native(0), dict(HPARAMS), record)

    monkeypatch.setattr(ab, "load_pinned_ablang2", fake_loader)
    pol = AbLang2Policy.from_release(tmp_path / "weights", package_root=tmp_path / "package", name="release", max_positions=600,
                                     score_batch_size=3, lineage=ModelLineage(stage="base"))
    assert calls == [(tmp_path / "weights", tmp_path / "package", "cpu")]
    assert (pol.name, pol.max_positions, pol.score_batch_size, pol.model.use_conditions, pol.capabilities.supports_conditions) == (
        "release", 600, 3, False, False)
    assert pol.condition_vocabulary() == {"conditioned": False, "families": [], "bins": [], "assays": []}
    named = AbLang2Policy.from_release(tmp_path / "weights", SPEC, package_root=tmp_path / "package")
    assert named.model.use_conditions and named.condition_vocabulary() == SPEC.checkpoint_vocabulary()
    calls.clear()
    for kwargs in ({"max_positions": True}, {"score_batch_size": 0}, {"lineage": ModelLineage(adapter_kind="lora")}):
        with pytest.raises(ValueError):
            AbLang2Policy.from_release(tmp_path / "weights", package_root=tmp_path / "package", **kwargs)
    assert calls == []                                                                                # nothing was read
    defaults = {name: p.default for name, p in inspect.signature(AbLang2Policy.from_release).parameters.items()}
    assert defaults["condition_spec"] is None and defaults["pointer_positions"] == 512 and defaults["name"] == "ablang2"
    assert inspect.signature(ab.ConditionedAbLang2.__init__).parameters["condition_spec"].default is None


# =====================================================================================================================================
# 6. The unconditioned build, and the O10 audit
# =====================================================================================================================================

def test_an_unconditioned_build_has_zero_row_tables_a_distinct_vocabulary_and_refuses_a_named_request():
    pol = policy(None)
    model = pol.model
    for table in (model.condition_family, model.condition_bin, model.condition_assay):
        assert tuple(table.weight.shape) == (0, HIDDEN)
    assert model.condition_vocabulary() == {"conditioned": False, "families": [], "bins": [], "assays": []} == pol.condition_vocabulary()
    assert model.condition_dropout() is None and model.use_conditions is False and pol.capabilities.supports_conditions is False
    assert model.condition_vector(None) is None
    tap = Tap(pol)
    with pytest.raises(ValueError, match="unconditioned"):
        model.condition_vector(torch.zeros((1, 3), dtype=torch.long))                                 # refused before any lookup
    with pytest.raises(ValueError, match="unconditioned"):
        model.forward(torch.tensor([SHORT_ROW]), condition_indices=torch.zeros((1, 3), dtype=torch.long))
    assert tap.batches == []
    tokens = torch.tensor([SHORT_ROW])
    with torch.no_grad():
        torch.testing.assert_close(model.eval().forward(tokens)[0], run_native(model, SHORT_ROW, None)[1], atol=1e-6, rtol=1e-6)
    assert model.condition_vocabulary() != policy(SPEC).condition_vocabulary()
    assert "condition_dropout" in model.checkpoint_state()[1] and model.checkpoint_state()[1]["condition_dropout"] is None


def test_an_absent_request_supplies_no_injection_even_on_a_conditioned_model_with_nonzero_rows():
    model = policy().model
    tokens = torch.tensor([SHORT_ROW])
    assert model.condition_vector(None) is None
    with torch.no_grad():
        model.eval()
        absent = model.forward(tokens)
        zero_triple = model.forward(tokens, condition_indices=torch.zeros((1, 3), dtype=torch.long))
        native = model.native(tokens)
    torch.testing.assert_close(absent, native, atol=0, rtol=0)                    # absence IS the native forward
    assert not torch.allclose(zero_triple, absent, atol=1e-4)                     # an all-zero index triple selects real rows: not absence
    with pytest.raises(ValueError, match=r"\(B, 3\)"):
        model.forward(tokens, condition_indices=torch.zeros((1, 2), dtype=torch.long))
    with pytest.raises(ValueError, match="row"):                                  # one triple per row: a lone triple must not broadcast
        model.forward(torch.tensor([SHORT_ROW, SHORT_ROW]), condition_indices=torch.tensor([A_TRIPLE]))


O10_SEQS = {"z": AntibodySequence("MCYWVLK", "DEFGH", edit_sites=((H, 3), (L, 2))),
            "b": AntibodySequence("MCYWVLKAR", "DEF", edit_sites=((H, 5),)),
            "a": AntibodySequence("MCYWVLKA", None, edit_sites=((H, 4), (H, 6)))}
O10_DRAWS = (0.1, 0.3, None, 0.9)
O10_SELECTOR_SPEC = {"name": "descending-rank-floor", "version": "1", "params": {}}
O10_TABLES = {"colX": {"z": (True, False), "b": (True, True), "a": (False, False)},
              "colY": {"z": (False, False), "b": (False, True), "a": (True, False)}}
SINGLE, NULL = ua.UnconditionedAuditMode.SINGLE_REQUEST, ua.UnconditionedAuditMode.REQUEST_BLIND_NULL_CONTROL
O10_TARGETS = {SINGLE: [ua.AuditTarget("T1", "colX")], NULL: [ua.AuditTarget("T1", "colX"), ua.AuditTarget("T2", "colY")]}


def ranked(scores, draws):
    order = sorted(scores, key=lambda key: -scores[key])
    return tuple(None if draw is None else order[math.floor(draw * len(order))] for draw in draws)


def loader(column):
    return column, O10_TABLES[column], {}


class Spy(AbLang2Policy):
    """The REAL policy, recording the request of every sequence of every scoring pass."""

    def __init__(self, model, **kwargs):
        super().__init__(model, **kwargs)
        self.seen = []

    def score_sequences(self, seqs, *, mode=None):
        seqs = list(seqs)
        self.seen.append([seq.condition for seq in seqs])
        return super().score_sequences(seqs, mode=mode)


@pytest.fixture
def fixed_revision(monkeypatch):
    """``code_revision()`` forks git; the audit's own tests pin its wiring."""
    monkeypatch.setattr(ua, "code_revision", lambda: {"git_commit": "0" * 40, "git_dirty": False})


def audit(pol, mode, directory, **overrides):
    return ua.run_unconditioned_audit(
        pol, EligibleFrame.lock(O10_SEQS), O10_TARGETS[mode], mode=mode, scorer_call_budget=3, slot_budget=4, draws=O10_DRAWS,
        selector=ranked, selector_spec=O10_SELECTOR_SPEC, assay_loader=loader, directory=directory, **overrides)


def test_unconditioned_scores_are_identical_through_a_save_and_a_reload_and_the_identity_is_stable(tmp_path):
    source, receiver = policy(None), policy(None, seed=5)
    batch = list(O10_SEQS.values())
    first = source.score_sequences(batch).values
    identity = source.identity()
    assert source.score_sequences(batch).values == first and source.identity() == identity
    assert identity["effective_config"]["conditions"] == {"enabled": False, "injection_hook_attached": True}
    path = tmp_path / "unconditioned.pt"
    source.save_checkpoint(path)
    assert receiver.score_sequences(batch).values != first
    receiver.load_checkpoint(path)
    assert receiver.score_sequences(batch).values == first == receiver.score_sequences(batch).values
    assert receiver.identity() == identity
    assert first == pytest.approx([hand_pll(source.model, hand_views(seq), None) for seq in batch], abs=1e-5)


@pytest.mark.parametrize("mode", [SINGLE, NULL], ids=["single_request", "request_blind_null_control"])
def test_the_real_o10_audit_runs_end_to_end_on_an_unconditioned_ablang2_policy(mode, tmp_path, fixed_revision):
    """The real ``run_unconditioned_audit``: the policy is scored with NO request, once per target pass; its identity must not move while
    the rotary cache warms (the runner compares it before and after every pass); the persisted scores are the hand PLL of each
    candidate; and in the null control the two passes are one record and the diagonal advantage is exactly zero."""
    pol = Spy(make_model(None))
    directory = tmp_path / "audit"
    result = audit(pol, mode, directory)
    passes = len(O10_TARGETS[mode])
    assert pol.seen == [[None, None, None]] * passes                                                # one pass per target, every request None
    assert result["policy_conditioned"] is False and result["scoring_mode"] == "masked_pll" and result["benchmark_grade"] is True
    assert result["condition"] is None and result["mode"] == mode.value
    frozen = [json.loads((directory / f"frozen_{i}.json").read_text()) for i in range(passes)]
    expected = {key: hand_pll(pol.model, hand_views(seq), None) for key, seq in O10_SEQS.items()}
    for artifact in frozen:
        provenance = artifact["provenance"]
        assert provenance["scorer_calls"] == 3 and provenance["policy_conditioned"] is False and provenance["request_condition"] is None
        assert [row[0] for row in provenance["score_rows"]] == ["z", "b", "a"]
        assert [row[1] for row in provenance["score_rows"]] == pytest.approx([expected[key] for key in "zba"], abs=1e-5)
        assert provenance["model"]["capabilities"]["supports_conditions"] is False
        assert provenance["model"]["effective_config"]["output_projection_tied"] is True
        assert artifact["bookings"] == list(ranked(expected, O10_DRAWS))
    if mode is NULL:
        assert frozen[0]["provenance"]["score_rows"] == frozen[1]["provenance"]["score_rows"] and frozen[0]["bookings"] == frozen[1]["bookings"]
        assert result["diagonal_minus_off_diagonal"] == {"requested_hits": 0, "joint_hits": 0, "distinct_joint_hits": 0}
    else:
        assert result["diagonal_minus_off_diagonal"] is None
    assert result == ua.verify_unconditioned_audit(directory, expected_protocol_sha256=result["protocol_sha256"],
                                                   expected_manifest_sha256=result["manifest_sha256"], expected_audit_sha256=result["sha256"])


def test_the_real_o10_audit_loads_a_checkpoint_into_the_receiver_and_binds_its_digest(tmp_path, fixed_revision):
    source = policy(None)
    path = tmp_path / "unconditioned.pt"
    source.save_checkpoint(path)
    receiver = Spy(make_model(None, seed=5))
    result = audit(receiver, SINGLE, tmp_path / "audit", checkpoint=path)
    assert result["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rows = json.loads((tmp_path / "audit" / "frozen_0.json").read_text())["provenance"]["score_rows"]
    assert [row[1] for row in rows] == pytest.approx([hand_pll(source.model, hand_views(O10_SEQS[key]), None) for key in "zba"], abs=1e-5)


def test_a_conditioned_policy_is_still_scored_with_no_request_by_the_real_audit(tmp_path, fixed_revision):
    pol = Spy(make_model(SPEC))
    set_tables(pol.model)
    result = audit(pol, SINGLE, tmp_path / "audit")
    assert result["policy_conditioned"] is True and pol.seen == [[None, None, None]]
    rows = json.loads((tmp_path / "audit" / "frozen_0.json").read_text())["provenance"]["score_rows"]
    assert [row[1] for row in rows] == pytest.approx([hand_pll(pol.model, hand_views(O10_SEQS[key]), None) for key in "zba"], abs=1e-5)


# =====================================================================================================================================
# 7. Astra R1 regression checks (assign=True metadata, external hook removal, model-level rotary restore, module swap, release dtype)
# =====================================================================================================================================

def test_checkpoint_load_strips_assign_metadata_and_keeps_live_parameters_and_tie(tmp_path):
    """A state dict tainted by ``load_state_dict(..., assign=True)`` metadata must NEVER rebind receiver parameter objects or break ties."""
    source, other, receiver = policy(SPEC, seed=0), policy(SPEC, seed=3), policy(SPEC, seed=5)
    state, meta = source.checkpoint_state()
    other.model.load_state_dict(state, assign=True)             # attaches PyTorch assign_to_params_buffers metadata onto state
    before_ids = {name: id(param) for name, param in receiver.model.named_parameters()}
    receiver.load_checkpoint_state(state, meta)
    assert {name: id(param) for name, param in receiver.model.named_parameters()} == before_ids
    assert receiver.model.native.AbHead.weights is receiver.model.native.AbRep.aa_embed_layer.weight
    assert receiver.state_sha256() == source.state_sha256()


def test_removing_the_conditioning_hook_handle_moves_identity_and_refuses_mixed_batches_before_any_forward():
    """Calling ``model.enable_conditioning().remove()`` must flip ``injection_hook_attached`` in identity and refuse ``[absent, named]``
    in preflight with ZERO native forwards (both scoring and representation)."""
    pol = policy(SPEC)
    set_tables(pol.model)
    id_before = pol.identity()
    assert id_before["effective_config"]["conditions"]["injection_hook_attached"] is True
    pol.model.enable_conditioning().remove()
    assert pol.model.conditioning_hook_attached() is False
    id_after = pol.identity()
    assert id_after["effective_config"]["conditions"]["injection_hook_attached"] is False
    assert id_after["effective_config_sha256"] != id_before["effective_config_sha256"]

    calls = [0]
    real_fwd = pol.model.native.forward

    def counting_fwd(*args, **kwargs):
        calls[0] += 1
        return real_fwd(*args, **kwargs)

    pol.model.native.forward = counting_fwd
    mixed = [PAIRED, with_request(PAIRED, A)]
    with pytest.raises(ValueError, match="detached"):
        pol.score_sequences(mixed)
    with pytest.raises(ValueError, match="detached"):
        pol.representation(mixed)
    assert calls[0] == 0


def test_model_level_load_checkpoint_state_invalidates_stale_rotary_caches():
    """Restoring modified rotary frequency tensors directly through ``ConditionedAbLang2.load_checkpoint_state`` must invalidate
    cached rotary lengths so the very next forward uses the restored frequencies."""
    model = make_model(None, seed=0)
    tokens = torch.tensor([SHORT_ROW], dtype=torch.long)
    with torch.no_grad():
        model.eval()
        _ = model.forward(tokens)                               # warms cached_freqs / cached_freqs_seq_len
    state, meta = model.checkpoint_state()
    scaled = {k: (v * 1.5 if k.endswith(".freqs") else v.clone()) for k, v in state.items()}
    model.load_checkpoint_state(scaled, meta, for_inference=True)
    with torch.no_grad():
        after_restore = model.forward(tokens)
    ab._invalidate_rotary_caches(model)
    with torch.no_grad():
        fresh = model.forward(tokens)
    torch.testing.assert_close(after_restore, fresh, atol=0.0, rtol=0.0)


def test_swapping_a_live_activation_module_changes_effective_config_and_identity():
    """Replacing a live block activation with a parameter-free module (e.g. ``MaxPool1d`` or a custom module) must move
    ``effective_config_sha256``."""
    pol = policy(None)
    before = pol.identity()
    pol.model.native.AbRep.encoder_blocks[0].act = nn.MaxPool1d(2)
    after = pol.identity()
    assert after["effective_config_sha256"] != before["effective_config_sha256"]
    assert after["effective_config"]["trunk"]["modules"]["AbRep.encoder_blocks.0.act"]["type"].endswith(".MaxPool1d")


def test_load_pinned_ablang2_refuses_silent_dtype_rounding_under_float16_default(tmp_path, monkeypatch):
    """If PyTorch's default dtype is ``float16``, loading a ``float32`` release must fail loudly rather than silently rounding weights."""
    tiny_native = Native()
    weights_dir = tmp_path / "weights"
    weights_dir.mkdir()
    (weights_dir / "hparams.json").write_text(json.dumps({
        "vocab_size": VOCAB, "hidden_embed_size": HIDDEN, "n_attn_heads": HEADS, "n_encoder_blocks": BLOCKS,
        "pad_tkn": PAD, "mask_tkn": MASK, "start_tkn": serial.ABLANG_START_ID, "end_tkn": serial.ABLANG_END_ID,
        "sep_tkn": serial.ABLANG_SEP_ID, "layer_norm_eps": EPS, "a_fn": "gelu", "dropout": 0.0,
    }), encoding="utf-8")
    torch.save(tiny_native.state_dict(), weights_dir / "model.pt")
    monkeypatch.setattr(ab, "load_native_modules", lambda _root: {"AbLang": lambda **_kw: Native()})
    monkeypatch.setattr(ab, "native_source_digests", lambda _root: {"stub": "0" * 64})
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.float16)
    try:
        with pytest.raises(ValueError, match="mismatched default dtype"):
            ab.load_pinned_ablang2(weights_dir, package_root=tmp_path, expect_parameters=False)
    finally:
        torch.set_default_dtype(prev_dtype)


def test_shared_module_instances_across_blocks_are_fingerprinted_per_executed_slot():
    """Sharing a module instance across two encoder blocks must still distinguish which activation occupies each slot."""
    pol = policy(None)
    shared_gelu = pol.model.native.AbRep.encoder_blocks[0].act
    shared_pool = nn.MaxPool1d(2)
    pol.model.native.AbRep.encoder_blocks[1].act = shared_pool
    id_with_pool = pol.identity()
    pol.model.native.AbRep.encoder_blocks[1].act = shared_gelu   # reused instance: named_modules() alone would drop slot 1
    id_with_gelu = pol.identity()
    assert id_with_pool["effective_config_sha256"] != id_with_gelu["effective_config_sha256"]
    assert "AbRep.encoder_blocks.1.act" in id_with_gelu["effective_config"]["trunk"]["modules"]


def test_model_restore_clears_rotary_counter_warmed_under_inference_mode():
    """A rotary tensor counter populated inside ``torch.inference_mode()`` must be cleared safely on restore outside inference mode."""
    model, other = make_model(None, seed=0), make_model(None, seed=4)
    tokens = torch.tensor([SHORT_ROW], dtype=torch.long)
    with torch.inference_mode():
        model.eval()
        _ = model.forward(tokens)
    assert model.native.AbRep.encoder_blocks[0].multihead_attention.rotary.cached_freqs_seq_len.is_inference()
    state, meta = other.checkpoint_state()
    model.load_checkpoint_state(state, meta, for_inference=True)
    counter = model.native.AbRep.encoder_blocks[0].multihead_attention.rotary.cached_freqs_seq_len
    assert int(counter) == 0 and not counter.is_inference()
    assert AbLang2Policy(model).state_sha256() == AbLang2Policy(other).state_sha256()


def test_native_parity_does_not_reattach_an_externally_removed_conditioning_hook():
    """Calling ``native_parity`` after ``model.enable_conditioning().remove()`` must keep ``conditioning_hook_attached()`` False."""
    model = make_model(SPEC)
    model.enable_conditioning().remove()
    assert model.conditioning_hook_attached() is False
    report = model.native_parity(torch.tensor([SHORT_ROW], dtype=torch.long))
    assert report["bit_identical"] is True
    assert model.conditioning_hook_attached() is False


def test_effective_config_digest_is_independent_of_install_path(tmp_path, private_modules):
    """Loading identical native release code from two distinct paths must produce the exact same ``effective_config_sha256``."""
    pkg_a, weights_a = fake_release(tmp_path / "mount_a", disagree=False)
    pkg_b, weights_b = fake_release(tmp_path / "mount_b", disagree=False)
    # Match weights_a bytes onto weights_b so both loads have identical weights & source bytes at different paths
    (weights_b / "model.pt").write_bytes((weights_a / "model.pt").read_bytes())
    (weights_b / "hparams.json").write_bytes((weights_a / "hparams.json").read_bytes())
    nat_a = ab.load_pinned_ablang2(weights_a, package_root=pkg_a, expect_parameters=False)
    nat_b = ab.load_pinned_ablang2(weights_b, package_root=pkg_b, expect_parameters=False)
    assert type(nat_a.model).__module__ != type(nat_b.model).__module__   # distinct path-hashed synthetic namespaces
    nat_a.model.AbRep.encoder_blocks = nn.ModuleList([nn.Identity()])
    nat_b.model.AbRep.encoder_blocks = nn.ModuleList([nn.Identity()])
    pol_a = AbLang2Policy(ab.ConditionedAbLang2(nat_a, None))
    pol_b = AbLang2Policy(ab.ConditionedAbLang2(nat_b, None))
    assert pol_a.identity()["effective_config_sha256"] == pol_b.identity()["effective_config_sha256"]
    assert "_smallantibodygen_ablang2_" not in json.dumps(pol_a.effective_config())
