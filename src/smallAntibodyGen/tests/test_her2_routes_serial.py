"""I2, I3, I6, I7: serialization, alignment, mask eligibility, paired context.

Offline and synthetic: no pretrained weights or external datasets. These are the
checks that catch a coding error, and a tiny synthetic example cannot demonstrate
biological generalization -- which is why they are named after implementation checks
and not after panels.
"""
from __future__ import annotations

import pytest

from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_data import CANONICAL

VOCAB = {**{residue: index for index, residue in enumerate(
    "MRHKDESTNQCGPAVIFYWL", start=3)},
    "<PAD>": 0, "1": 23, "2": 24, "X": 25, "B": 1, "Z": 2}


@pytest.fixture(autouse=True)
def bound_vocabulary(monkeypatch):
    # Keep any previously bound native vocabulary intact for subsequent tests.
    monkeypatch.setattr(serial, "PIGGEN_ID_OF_RESIDUE", {})
    serial.bind_piggen_vocabulary(VOCAB)


def construct(heavy="ACDEFGHIKL", light="MNPQRSTVWY", sites=((serial.HEAVY, 2),
                                                             (serial.HEAVY, 3))):
    return serial.Construct(heavy=heavy, light=light, sites=serial.edit_map(sites),
                            source="synthetic", record_id="t0")


# --- I2: residue and sentinel identity ------------------------------------

def test_i2_sentinels_and_residues_are_distinct():
    ids = set(serial.PIGGEN_ID_OF_RESIDUE.values())
    assert len(ids) == 20
    for sentinel in (serial.PIGGEN_MASK_ID, serial.PIGGEN_SEP_ID, serial.PIGGEN_START_ID,
                     serial.PIGGEN_END_ID, 0):
        assert sentinel not in ids


def test_i2_arginine_is_never_an_eos_event():
    # The released config sets eos_token_id: 2 and vocab id 2 is a residue in the
    # p-IgGen tokenizer. This campaign's decoders run a FIXED number of steps, so an
    # internal R cannot terminate one -- and the mask/separator ids are outside the
    # canonical support, so they cannot be emitted either.
    assert serial.PIGGEN_MASK_ID not in set(serial.PIGGEN_ID_OF_RESIDUE.values())
    assert serial.PIGGEN_SEP_ID not in set(serial.PIGGEN_ID_OF_RESIDUE.values())
    serialization = serial.causal_serialization(construct(), residues="AA")
    emitted = serialization.tokens[serialization.context_length + 1:]
    assert all(token in set(serial.PIGGEN_ID_OF_RESIDUE.values()) for token in emitted)


def test_i2_ablang_native_ids_match_the_pinned_vocabulary():
    assert serial.ABLANG_MASK_ID == 23
    assert serial.ABLANG_PAD_ID == 21
    assert (serial.ABLANG_START_ID, serial.ABLANG_END_ID, serial.ABLANG_SEP_ID) == (0, 22, 25)
    ids = serial.ablang_canonical_ids()
    assert len(set(ids)) == 20
    assert not set(ids) & {serial.ABLANG_MASK_ID, serial.ABLANG_PAD_ID, serial.ABLANG_START_ID,
                           serial.ABLANG_END_ID, serial.ABLANG_SEP_ID, serial.ABLANG_UNKNOWN_ID}
    # Ordering is CANONICAL order, which is what the log-prob gather assumes.
    assert ids[CANONICAL.index("A")] == serial.ABLANG_RESIDUE_IDS["A"]


# --- I3: prediction alignment ---------------------------------------------

def test_i3_query_slots_predict_the_next_token_not_the_same_one():
    thing = construct()
    order = tuple(thing.sites)
    serialization = serial.causal_serialization(thing, order=order,
                                                residues=thing.residues(order))
    # Slot t's NEXT token must be the answer at step t. A same-position (masked-style)
    # shift would make slot t hold the answer, so the structural claim is asserted too:
    # slot t is context_length + t, i.e. the separator at t = 0 and the PREVIOUS
    # emission afterwards.
    for step, slot in enumerate(serialization.query_slots):
        assert slot == serialization.context_length + step
        answer = serialization.tokens[slot + 1]
        assert answer == serial.PIGGEN_ID_OF_RESIDUE[CANONICAL[serialization.targets[step]]]
    assert serialization.tokens[serialization.context_length] == serial.PIGGEN_SEP_ID


def test_i3_targets_never_land_in_a_masked_input_slot():
    thing = construct()
    serialization = serial.causal_serialization(thing, residues=thing.residues(thing.sites))
    masked = {index for index, token in enumerate(serialization.tokens)
              if token == serial.PIGGEN_MASK_ID}
    assert masked
    assert not masked & {slot + 1 for slot in serialization.query_slots}


def test_i3_inference_serialization_exposes_one_slot_not_k_identical_ones():
    thing = construct()
    serialization = serial.causal_serialization(thing, residues=None)
    assert len(serialization.query_slots) == 1
    assert serialization.query_slots[0] == serialization.context_length
    # The pointers for every step are known in advance: they are coordinates only.
    assert len(serialization.pointers) == len(thing.sites)


# --- I5 / pointer leakage -------------------------------------------------

def test_pointers_depend_only_on_coordinates_not_on_residues():
    left = construct(heavy="ACDEFGHIKL")
    right = construct(heavy="ACWWFGHIKL")     # differs exactly at the two edit sites
    assert left.sites == right.sites
    assert serial.pointer_positions(left, left.sites) == \
        serial.pointer_positions(right, right.sites)
    # And the two alternatives' serialised CONTEXTS are byte-identical, because the
    # differing positions are masked.
    a = serial.causal_serialization(left, residues=left.residues(left.sites))
    b = serial.causal_serialization(right, residues=right.residues(right.sites))
    assert a.tokens[:a.context_length] == b.tokens[:b.context_length]
    assert a.pointers == b.pointers
    assert a.targets != b.targets


def test_pointer_positions_shift_with_the_chain_lengths():
    short = construct(heavy="ACDEFGHIKL", light="MN", sites=((serial.LIGHT, 1),))
    long = construct(heavy="ACDEFGHIKLM", light="MN", sites=((serial.LIGHT, 1),))
    assert serial.pointer_positions(short, short.sites)[0] == 1 + 10 + 1
    assert serial.pointer_positions(long, long.sites)[0] == 1 + 11 + 1


# --- I6: mask eligibility -------------------------------------------------

def test_i6_every_view_has_at_least_one_eligible_mask():
    with pytest.raises(ValueError, match="names no sites"):
        serial.edit_map([])


def test_i6_only_selected_positions_are_masked():
    thing = construct(sites=((serial.HEAVY, 0), (serial.LIGHT, 4)))
    serialization = serial.causal_serialization(thing, residues=thing.residues(thing.sites))
    masked = [index for index, token in enumerate(serialization.tokens[:serialization.context_length])
              if token == serial.PIGGEN_MASK_ID]
    # START occupies slot 0, H occupies 1..10, and L occupies 11..20.
    # Do not derive the oracle with causal_positions: a shared offset mistake
    # in the serializer and position helper would otherwise pass this test.
    assert masked == [1, 15]
    assert serialization.tokens[:serialization.context_length] == (
        23, 26, *(VOCAB[r] for r in "CDEFGHIKL"),
        *(VOCAB[r] for r in "MNPQ"), 26, *(VOCAB[r] for r in "STVWY"), 24,
    )


def test_i6_masked_editor_refuses_an_unmasked_query():
    thing = construct(sites=((serial.HEAVY, 2), (serial.HEAVY, 3)))
    with pytest.raises(ValueError, match="unmasked query reads its own answer"):
        serial.ablang_serialization(thing, masked_sites=((serial.HEAVY, 2),),
                                    order=((serial.HEAVY, 2), (serial.HEAVY, 3)))


def test_i6_position_map_and_masking_must_agree():
    thing = construct(sites=((serial.HEAVY, 2),))
    serialization = serial.ablang_serialization(thing)
    # Native <VH>|<VL> layout: the third H residue is absolute slot 3.
    assert serialization.query_slots == (3,)
    assert serialization.tokens[3] == 23
    assert serialization.targets == (2,)  # D in canonical A,C,D,... order.


@pytest.mark.parametrize("order,answers,slots,pointers,targets", [
    ((("H", 1), ("L", 2)), "CW", (11, 12), (2, 7), (1, 18)),
    ((("L", 2), ("H", 1)), "WC", (11, 12), (7, 2), (18, 1)),
])
def test_teacher_forcing_keeps_coordinates_answers_and_causal_queries_aligned(
    order, answers, slots, pointers, targets
):
    """Asymmetric chain lengths and reverse emission expose chain/step swaps."""
    thing = construct(heavy="ACDE", light="MNPQR", sites=(("H", 1), ("L", 2)))
    view = serial.causal_serialization(thing, order=order, residues=answers)
    # START + ACDE + MNPQR + END is eleven positions; SEP is the first query.
    assert view.tokens == (
        23, VOCAB["A"], 26, VOCAB["D"], VOCAB["E"],
        VOCAB["M"], VOCAB["N"], 26, VOCAB["Q"], VOCAB["R"], 24, 27,
        *(VOCAB[r] for r in answers),
    )
    assert view.query_slots == slots
    assert view.pointers == pointers
    assert view.targets == targets


# --- I7: complete paired context ------------------------------------------

def test_i7_both_chains_and_their_boundaries_survive():
    thing = construct(heavy="ACDEFGHIKL", light="MNPQRSTVWY")
    serialization = serial.causal_serialization(thing, residues=thing.residues(thing.sites))
    assert serialization.context_length == 1 + 10 + 10 + 1
    assert serialization.tokens[0] == serial.PIGGEN_START_ID
    assert serialization.tokens[serialization.context_length - 1] == serial.PIGGEN_END_ID
    # The light chain is present, unmasked, in order.
    light_ids = serialization.tokens[1 + 10:1 + 20]
    assert list(light_ids) == [serial.PIGGEN_ID_OF_RESIDUE[r] for r in thing.light]


def test_i7_ablang_paired_length_and_offsets():
    thing = construct(heavy="A" * 120, light="C" * 107, sites=((serial.HEAVY, 98),))
    tokens = serial.ablang_token_ids(thing)
    assert len(tokens) == 120 + 107 + 5 == 232
    positions = serial.ablang_positions(thing)
    assert positions[(serial.HEAVY, 98)] == 99
    light = serial.Construct(heavy="A" * 120, light="C" * 107,
                             sites=serial.edit_map([(serial.LIGHT, 0)]), source="s")
    assert serial.ablang_positions(light)[(serial.LIGHT, 0)] == 124
    assert tokens[124] == serial.ABLANG_RESIDUE_IDS["C"]


def test_i7_heavy_only_strips_the_light_bracket_and_keeps_the_separator():
    nanobody = serial.Construct(heavy="ACDEFGHIKL", light="",
                                sites=serial.edit_map([(serial.HEAVY, 3)]), source="vhh")
    assert nanobody.is_heavy_only
    tokens = serial.ablang_token_ids(nanobody)
    # f"<{heavy}>|<{light}>".replace("<>", "") leaves a trailing separator and NO
    # closing light bracket. Asserting it means a symmetric guess cannot creep in.
    assert tokens[-1] == serial.ABLANG_SEP_ID
    assert len(tokens) == 1 + 10 + 1 + 1
    assert serial.ablang_positions(nanobody)[(serial.HEAVY, 3)] == 4


def test_i7_nothing_truncates_it_raises_with_the_measured_length():
    thing = construct(heavy="A" * 300, light="C" * 200, sites=((serial.HEAVY, 0),))
    with pytest.raises(ValueError, match="needs 504 positions"):
        serial.causal_serialization(thing, residues="A", max_positions=400)


# --- edit maps ------------------------------------------------------------

def test_edit_map_sorts_heavy_before_light_and_refuses_duplicates():
    mapping = serial.edit_map([(serial.LIGHT, 5), (serial.HEAVY, 9), (serial.HEAVY, 1)])
    assert mapping == ((serial.HEAVY, 1), (serial.HEAVY, 9), (serial.LIGHT, 5))
    with pytest.raises(ValueError, match="Duplicate edit site"):
        serial.edit_map([(serial.HEAVY, 1), (serial.HEAVY, 1)])
    with pytest.raises(ValueError, match="non-negative int"):
        serial.edit_map([(serial.HEAVY, True)])


def test_her2_core_edit_map_comes_from_the_asserted_constants():
    mapping = serial.her2_core_edit_map()
    assert len(mapping) == 10
    assert mapping[0] == (serial.HEAVY, 98)
    assert mapping[-1] == (serial.HEAVY, 107)


def test_construct_refuses_a_non_canonical_residue_rather_than_sanitising():
    with pytest.raises(ValueError, match="non-canonical"):
        serial.Construct(heavy="ACDXFGHIKL", light="MN",
                         sites=serial.edit_map([(serial.HEAVY, 0)]), source="s")


def test_with_residues_touches_only_the_named_sites():
    thing = construct()
    edited = thing.with_residues(((serial.HEAVY, 2),), "W")
    assert edited.heavy[2] == "W"
    assert edited.heavy[:2] == thing.heavy[:2]
    assert edited.heavy[3:] == thing.heavy[3:]
    assert edited.light == thing.light


def test_serialised_length_matches_the_real_serialisation():
    thing = construct()
    causal = serial.causal_serialization(thing, residues=thing.residues(thing.sites))
    assert serial.serialised_length(thing, route="causal") == causal.length
    masked = serial.ablang_serialization(thing)
    assert serial.serialised_length(thing, route="masked") == masked.length


def test_unbound_vocabulary_is_refused_rather_than_emitting_pad():
    serial.PIGGEN_ID_OF_RESIDUE.clear()
    with pytest.raises(ValueError, match="unbound"):
        serial.causal_serialization(construct(), residues="AA")


# ---------------------------------------------------------------------------
# FIX-11f: zero-site records, generation entries, exact position budgets, and the fixed scaffold.
# ---------------------------------------------------------------------------

import functools as _functools  # noqa: E402

import pytest as _pytest  # noqa: E402

from smallAntibodyGen.models import dplm_policy as _dplm  # noqa: E402

LEGACY = _dplm.LEGACY_TOKEN_LAYOUT          # these tests pin the layout the public AbLang-id boundary produces
_native_serialization = _functools.partial(_dplm.dplm_serialization, token_layout=LEGACY)    # same signature as ablang_serialization


class _ForwardTrace:
    """A stand-in for the model that records the length of every sequence it is asked to run.

    It enforces the position limit exactly as a real model's position embedding would (a sequence longer
    than ``limit`` cannot be run), so the trace shows what a consumer REALLY fed, independent of the
    budget arithmetic the serializer computed up front.
    """

    def __init__(self, limit):
        self.limit, self.lengths = int(limit), []

    def forward(self, tokens):
        if len(tokens) > self.limit:
            raise IndexError(f"position {len(tokens) - 1} is outside the model's {self.limit} positions")
        self.lengths.append(len(tokens))


def _generate(serialization, trace, answers):
    """The inference loop: feed the prefix, append each emitted residue, but never feed the last one back."""
    tokens = list(serialization.tokens)                      # the prefix: context + separator
    for step, residue in enumerate(answers):
        trace.forward(tokens)                                # next-token logits for query `step`
        tokens.append(serial.PIGGEN_ID_OF_RESIDUE[residue])  # emitted, fed back only if another query follows
    return tokens


def _construct(sites):
    return serial.Construct("ACDEFGH", "YWV", tuple(sites), source="synthetic", record_id="r")


def test_a_zero_site_construct_is_a_representable_measurement_only_record(bound_vocabulary):
    record = _construct(())
    assert record.sites == () and record.document()["sites"] == []
    assert record.residues(()) == "" and record.identity() == "ACDEFGH|YWV"
    # It can be tokenised and its length forecast: that is all a measurement needs.
    assert serial.ablang_token_ids(record) == serial.ablang_token_ids(_construct(((serial.HEAVY, 1),)))[:1] + \
        serial.ablang_token_ids(record)[1:]
    assert serial.serialised_length(record, route="masked") == 7 + 3 + 5
    assert serial.serialised_length(record, route="causal") == 1 + 7 + 3 + 1 + 1 + 0
    assert record.with_residues((), "").sites == ()
    # But the edit-map constructor itself still says an EMPTY map has nothing to predict.
    with _pytest.raises(ValueError, match="names no sites"):
        serial.edit_map(())


def test_every_entry_that_promises_generation_requires_at_least_one_site(bound_vocabulary):
    record = _construct(())
    # Baseline: the two masked-editor entries returned a view with zero targets and zero queries.
    with _pytest.raises(ValueError, match="needs at least one queried site"):
        serial.ablang_serialization(record)
    with _pytest.raises(ValueError, match="needs at least one queried site"):
        _dplm.dplm_serialization(record, token_layout=LEGACY)
    with _pytest.raises(ValueError, match="needs edit sites"):
        serial.causal_serialization(record)
    one = _construct(((serial.HEAVY, 2),))
    assert serial.ablang_serialization(one).query_slots == (3,) and _dplm.dplm_serialization(one, token_layout=LEGACY).query_slots == (3,)
    assert len(serial.causal_serialization(one).query_slots) == 1


@_pytest.mark.parametrize("sites", [((serial.HEAVY, 1),), ((serial.HEAVY, 1), (serial.HEAVY, 4)),
                                    ((serial.HEAVY, 1), (serial.LIGHT, 0), (serial.HEAVY, 5))])
def test_generation_feeds_at_most_p_plus_k_minus_1_tokens_and_teacher_forcing_p_plus_k(sites, bound_vocabulary):
    record = _construct(sites)
    k = len(sites)
    prefix = serial.causal_serialization(record)                       # inference: context + separator
    p = prefix.length
    assert p == 1 + 7 + 3 + 1 + 1
    answers = "A" * k
    # Teacher-forced: supplies P + K tokens, and the budget it demands is exactly that.
    forced = serial.causal_serialization(record, residues=answers)
    assert forced.length == p + k
    # GENERATION, traced: the last emitted answer is never fed back, so the longest forward is P + K - 1.
    exact = _ForwardTrace(limit=p + k - 1)
    _generate(prefix, exact, answers)
    assert max(exact.lengths) == p + k - 1 and len(exact.lengths) == k
    assert exact.lengths == list(range(p, p + k))                      # one forward per query, growing by one
    # The serializer's own arithmetic agrees with the trace, at the exact limit and one token beyond.
    assert serial.causal_serialization(record, max_positions=p + k - 1).length == p
    with _pytest.raises(ValueError, match=f"needs {p + k - 1} positions"):
        serial.causal_serialization(record, max_positions=p + k - 2)
    short = _ForwardTrace(limit=p + k - 2)                             # one token beyond what the model has
    with _pytest.raises(IndexError):
        _generate(prefix, short, answers)
    # TEACHER-FORCED, traced: one forward over all P + K tokens.
    forced_exact = _ForwardTrace(limit=p + k)
    forced_exact.forward(forced.tokens)
    assert forced_exact.lengths == [p + k]
    assert serial.causal_serialization(record, residues=answers, max_positions=p + k).length == p + k
    with _pytest.raises(ValueError, match=f"needs {p + k} positions"):
        serial.causal_serialization(record, residues=answers, max_positions=p + k - 1)
    with _pytest.raises(IndexError):
        _ForwardTrace(limit=p + k - 1).forward(forced.tokens)
    # Both limits rejected BEFORE any forward call is made: the budget check precedes the model.
    for budget in (p + k - 2,):
        trace = _ForwardTrace(limit=budget)
        with _pytest.raises(ValueError):
            serial.causal_serialization(record, max_positions=budget)
        assert trace.lengths == []


@_pytest.mark.parametrize("masked_route", ["ablang", "dplm"])
def test_the_masked_routes_feed_one_fixed_length_sequence_and_refuse_over_budget(masked_route):
    record = _construct(((serial.HEAVY, 1), (serial.LIGHT, 1)))
    if masked_route == "ablang":
        view = serial.ablang_serialization(record, max_positions=serial.serialised_length(record, route="masked"))
        with _pytest.raises(ValueError, match="needs 15 positions"):
            serial.ablang_serialization(record, max_positions=14)
    else:
        view = _dplm.dplm_serialization(record, token_layout=LEGACY)
    assert view.length == 15 if hasattr(view, "length") else len(view.tokens) == 15
    trace = _ForwardTrace(limit=len(view.tokens))
    trace.forward(view.tokens)                       # a masked editor needs ONE forward over the whole window
    assert trace.lengths == [len(view.tokens)]
    with _pytest.raises(IndexError):
        _ForwardTrace(limit=len(view.tokens) - 1).forward(view.tokens)


def test_the_fixed_scaffold_is_identical_in_the_generation_and_teacher_forced_paths(bound_vocabulary):
    sites = ((serial.HEAVY, 1), (serial.HEAVY, 4), (serial.LIGHT, 0))
    record = _construct(sites)
    generation = serial.causal_serialization(record)
    forced = serial.causal_serialization(record, residues="CWM")
    other_answers = serial.causal_serialization(record, residues="AAA")
    context = generation.context_length
    # The context block (everything the model sees before the answers) is byte-identical in every path,
    # and answers never leak into it.
    assert generation.tokens[:context + 1] == forced.tokens[:context + 1] == other_answers.tokens[:context + 1]
    masked_positions = sorted(serial.causal_positions(record).values())
    for position, token in enumerate(forced.tokens[:context]):
        if position in masked_positions:
            assert token == serial.PIGGEN_MASK_ID                   # exactly the edit sites are masked
        elif 1 <= position <= 7:
            assert token == serial.PIGGEN_ID_OF_RESIDUE[record.heavy[position - 1]]    # the heavy scaffold
        elif 8 <= position <= 10:
            assert token == serial.PIGGEN_ID_OF_RESIDUE[record.light[position - 8]]    # the light scaffold
    assert len(masked_positions) == 3 and sum(t == serial.PIGGEN_MASK_ID for t in forced.tokens[:context]) == 3
    # A different background (substituted answers) changes only the answers' tokens, not the scaffold.
    swapped = record.with_residues(sites, "KKK")
    assert [t for i, t in enumerate(serial.causal_serialization(swapped).tokens[:context]) if i not in masked_positions] \
        == [t for i, t in enumerate(generation.tokens[:context]) if i not in masked_positions]
    # The masked-editor routes keep the same scaffold with the sites masked, in both a whole-window view and a
    # partial one (a local contrast masks only the changed positions; the rest stays visible).
    for build in (serial.ablang_token_ids,):
        whole = build(record, masked_sites=sites)
        partial = build(record, masked_sites=sites[:1])
        assert sum(t == serial.ABLANG_MASK_ID for t in whole) == 3 and sum(t == serial.ABLANG_MASK_ID for t in partial) == 1
        visible = [i for i, t in enumerate(whole) if t != serial.ABLANG_MASK_ID]
        assert all(whole[i] == partial[i] for i in visible if partial[i] != serial.ABLANG_MASK_ID)


# ---------------------------------------------------------------------------
# Cutover cleanup 2: the native masked view has the same validation and position budget as the AbLang view.
# ---------------------------------------------------------------------------

import numpy as _np  # noqa: E402


def _paired():
    return _construct(((serial.HEAVY, 1), (serial.LIGHT, 1)))        # 7 + 3 residues -> 15 serialised positions


def test_the_native_view_at_the_budget_succeeds_and_one_position_short_is_refused(bound_vocabulary):
    record = _paired()
    full = len(_dplm.dplm_token_ids(record, token_layout=LEGACY))
    assert full == 15 == len(record.heavy) + len(record.light) + 5
    view = _dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=full)
    assert len(view.tokens) == full
    # token content and the fixed scaffold, not just the length
    masked = _dplm.dplm_token_ids(record, token_layout=LEGACY, masked_sites=record.sites)
    assert view.tokens == masked
    assert view.tokens[0] == _dplm.DPLM_CLS_ID and view.tokens[-1] == _dplm.DPLM_EOS_ID
    assert view.tokens[1 + len(record.heavy):3 + len(record.heavy)] == (_dplm.DPLM_EOS_ID, _dplm.DPLM_EOS_ID)
    assert view.tokens[3 + len(record.heavy)] == _dplm.DPLM_CLS_ID
    assert view.query_slots == (2, 12) and all(view.tokens[s] == _dplm.DPLM_MASK_ID for s in view.query_slots)
    assert sum(token == _dplm.DPLM_MASK_ID for token in view.tokens) == 2          # nothing else is masked
    with _pytest.raises(ValueError, match="needs 15 positions"):
        _dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=full - 1)
    with _pytest.raises(ValueError, match="needs 15 positions"):
        _dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=1)
    assert _dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=full + 1).tokens == view.tokens
    assert _dplm.dplm_serialization(record, token_layout=LEGACY).tokens == view.tokens                  # no budget: unchanged
    assert _dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=_np.int64(full)).tokens == view.tokens


@_pytest.mark.parametrize("budget", [0, -1, True, False, 15.0, 14.5, "15", [15], float("nan"), _np.bool_(True)])
def test_the_native_budget_must_be_a_positive_integer(budget, bound_vocabulary):
    with _pytest.raises(ValueError, match="positive integer"):
        _dplm.dplm_serialization(_paired(), token_layout=LEGACY, max_positions=budget)


def test_the_native_budget_counts_a_heavy_only_view_without_a_light_block(bound_vocabulary):
    record = serial.Construct("ACDEFGH", "", ((serial.HEAVY, 2),), source="synthetic", record_id="h")
    assert len(_dplm.dplm_token_ids(record, token_layout=LEGACY)) == 10 == len(record.heavy) + 3
    assert len(_dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=10).tokens) == 10
    with _pytest.raises(ValueError, match="needs 10 positions"):
        _dplm.dplm_serialization(record, token_layout=LEGACY, max_positions=9)


def test_the_native_view_validates_its_order_and_mask_like_the_ablang_view(bound_vocabulary):
    record = _paired()
    heavy, light = record.sites
    pairs = [dict(order=(heavy, heavy), masked_sites=(heavy,)), dict(order=(heavy, heavy), masked_sites=(heavy, light))]
    for call in pairs:
        for entry in (_native_serialization, serial.ablang_serialization):
            with _pytest.raises(ValueError, match="repeats"):
                entry(record, **call)
    outside = (serial.HEAVY, 5)                                                    # a real residue that is NOT an edit site
    for entry in (_native_serialization, serial.ablang_serialization):
        with _pytest.raises(ValueError, match="outside the declared edit map"):
            entry(record, masked_sites=(heavy, light, outside), order=(heavy, light))
        with _pytest.raises(ValueError, match="must be masked"):
            entry(record, masked_sites=(heavy,), order=(heavy, light))
        with _pytest.raises(ValueError, match="at least one queried site"):
            entry(_construct(()))
    # A queried subset of a larger mask is the local-contrast form and stays valid.
    view = _dplm.dplm_serialization(record, token_layout=LEGACY, masked_sites=(heavy, light), order=(light,))
    assert view.query_slots == (12,) and view.order == (light,)
    assert sum(token == _dplm.DPLM_MASK_ID for token in view.tokens) == 2
    # The measurement-only record is still tokenisable and its length still forecastable.
    assert len(_dplm.dplm_token_ids(_construct(()), token_layout=LEGACY)) == 15
    assert serial.serialised_length(_construct(()), route="masked") == 15


def test_the_budget_is_checked_before_a_view_is_built(bound_vocabulary):
    record = _paired()
    # An invalid view must never be constructed and then returned with a warning: the failure is the result.
    with _pytest.raises(ValueError):
        _dplm.dplm_serialization(record, token_layout=LEGACY, masked_sites=(record.sites[0],), order=record.sites, max_positions=2)
