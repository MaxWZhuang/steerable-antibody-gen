"""CUT-04 / CUT-06 / CUT-07, in-memory half: what the audit refuses BEFORE it scores, selects or writes anything.

Every refusal here is asserted together with its consequence: no list was frozen (no ``frozen_*`` file exists) and, for input and
vocabulary refusals, the policy was never asked for a score. A refusal that still wrote half an audit would not be a refusal.

The runner fixture (policy, frame, requests, selector) is the five-slot synthetic one in ``test_two_request_reporting``.
"""
from __future__ import annotations

import random
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from types import MappingProxyType, SimpleNamespace

import numpy as np
import pytest
import torch

from smallAntibodyGen.eval_harness import EligibleFrame, freeze_requests
from smallAntibodyGen.policies import AntibodySequence, ScoreDirection, ScoredSequences, ScoringMode
from test_two_request_reporting import (  # noqa: F401  (saved_policy is a fixture, used by name)
    DRAWS as SHARED, FEATURE_OF, REQUESTS, SELECTOR_SPEC, SEQS, RowPolicy, audit, fresh_receiver, make_frame, saved_policy,
    stand_in_selector,
)

HEAVY, LIGHT = "QVQLVESGGG", "DIQMTQSPSS"


def run_freeze(directory, checkpoint, *, receiver=None, selector=stand_in_selector, frame=None, **overrides):
    receiver = receiver or fresh_receiver()
    arguments = dict(scorer_call_budget=5, slot_budget=5, draws=SHARED, selector=selector, selector_spec=SELECTOR_SPEC,
                     directory=directory, checkpoint=checkpoint)
    arguments.update(overrides)
    return freeze_requests(receiver, frame or make_frame(), REQUESTS, **arguments), receiver


def frozen_files(directory):
    return sorted(path.name for path in Path(directory).glob("frozen_*.json"))


# -- EligibleFrame ---------------------------------------------------------------------------------------------------------

def test_a_frame_needs_a_sequence_of_ids_and_a_string_is_not_one():
    with pytest.raises(ValueError, match="ids"):
        EligibleFrame("abc", {"a": SEQS["a"], "b": SEQS["b"], "c": SEQS["c"]})
    with pytest.raises(ValueError, match="ids"):
        EligibleFrame(("a", "b", 5), {"a": SEQS["a"], "b": SEQS["b"]})
    with pytest.raises(ValueError, match="ids"):
        EligibleFrame((), {})
    assert EligibleFrame(["a", "b"], {"a": SEQS["a"], "b": SEQS["b"]}).ids == ("a", "b")            # control: a list is a sequence


@pytest.mark.parametrize("value", ["QVQLVESGGG|DIQMTQSPSS", None, 5, {"heavy": "QVQ"}, SimpleNamespace(condition=None)],
                         ids=["string", "none", "int", "dict", "duck_typed"])
def test_every_frame_value_must_be_an_antibody_sequence_checked_before_anything_reads_its_condition(value):
    with pytest.raises(ValueError, match="AntibodySequence"):
        EligibleFrame.lock({"a": SEQS["a"], "z": value})


def test_a_frame_owns_a_read_only_copy_so_a_locked_digest_cannot_move():
    sequences = {"a": SEQS["a"], "b": SEQS["b"]}
    frame = EligibleFrame.lock(sequences)
    digest = frame.digest()
    sequences["c"] = SEQS["c"]                                                    # the caller keeps editing its own dict
    sequences["a"] = SEQS["u"]
    assert set(frame.sequences) == {"a", "b"} and frame.digest() == digest
    with pytest.raises(TypeError):
        frame.sequences["z"] = SEQS["c"]                                          # and nobody can edit the frame's
    with pytest.raises(TypeError):
        del frame.sequences["a"]
    assert isinstance(frame.sequences, MappingProxyType)


def test_one_sequence_under_two_ids_is_refused_whichever_way_its_light_chain_is_spelled():
    """``identity()`` is ``VH|VL``. Two candidate ids for it would be scored, booked and counted as two different antibodies."""
    twin = AntibodySequence(SEQS["a"].heavy, SEQS["a"].light, edit_sites=((serial_heavy(), 5),))   # same chains, different edit sites
    with pytest.raises(ValueError, match="same VH.VL|duplicate"):
        EligibleFrame.lock({"a": SEQS["a"], "a_again": twin})
    with pytest.raises(ValueError, match="same VH.VL|duplicate"):                  # "" and None are one spelling of "no light chain"
        EligibleFrame.lock({"x": AntibodySequence(HEAVY, ""), "y": AntibodySequence(HEAVY, None)})
    assert len(EligibleFrame.lock({"a": SEQS["a"], "b": SEQS["b"]}).ids) == 2      # control: distinct sequences


def serial_heavy():
    from smallAntibodyGen.experiments import her2_routes_serial as serial
    return serial.HEAVY


# -- the selector's return value -------------------------------------------------------------------------------------------

@pytest.mark.parametrize("returned", ["aabsu", b"aabsu", {"a", "b", "c", "s", "u"}, {"a": 1, "b": 1, "c": 1, "s": 1, "u": 1},
                                      iter(["a", "b", "c", "s", "u"]), 5],
                         ids=["str", "bytes", "set", "dict", "iterator", "int"])
def test_a_selector_must_return_an_ordered_list_or_tuple_and_nothing_else_is_iterated_into_slots(returned, tmp_path, saved_policy):
    receiver = fresh_receiver()
    with pytest.raises(ValueError, match="selector"):
        run_freeze(tmp_path, saved_policy, receiver=receiver, selector=lambda scores, draws: returned)
    assert frozen_files(tmp_path) == []


@pytest.mark.parametrize("item", [5, ["a"], ("a",), {"a"}, b"a", "not-an-eligible-id", True],
                         ids=["int", "list", "tuple", "set", "bytes", "unknown_id", "bool"])
def test_every_booked_item_is_none_or_an_eligible_id_and_an_unhashable_one_is_not_a_type_error(item, tmp_path, saved_policy):
    with pytest.raises(ValueError, match="eligible"):
        run_freeze(tmp_path, saved_policy, selector=lambda scores, draws: ["a", "a", item, "u", None])
    assert frozen_files(tmp_path) == []


def test_a_selector_that_returns_a_tuple_or_a_list_is_accepted(tmp_path, saved_policy):
    for shape in (list, tuple):
        directory = tmp_path / shape.__name__
        directory.mkdir()
        run_freeze(directory, saved_policy, selector=lambda scores, draws: shape(stand_in_selector(scores, draws)))
        assert len(frozen_files(directory)) == 2


# -- the policy's result and vocabulary ------------------------------------------------------------------------------------

class DuckScored(RowPolicy):
    """Returns something that looks like ScoredSequences (same attributes) but is not one, so none of its invariants were checked."""

    def score_sequences(self, seqs):
        real = super().score_sequences(seqs)
        return SimpleNamespace(values=real.values, mode=real.mode, direction=real.direction, calls=real.calls,
                               detail=real.detail, document=real.document)


class TruthyConditioned(RowPolicy):
    def condition_vocabulary(self):
        return {**super().condition_vocabulary(), "conditioned": 1}


def _receiver(cls):
    from smallAntibodyGen.experiments.her2_routes_conditions import ConditionSpec
    from test_dplm_policy import conditioned
    from test_two_request_reporting import TARGET_A, TARGET_B
    return cls(conditioned(ConditionSpec(assays=(TARGET_B, TARGET_A))))


def test_a_result_that_is_not_a_scored_sequences_is_refused_and_so_is_a_truthy_but_not_true_conditioned_flag(tmp_path, saved_policy):
    with pytest.raises(ValueError, match="ScoredSequences"):
        run_freeze(tmp_path, saved_policy, receiver=_receiver(DuckScored))
    assert frozen_files(tmp_path) == []
    receiver = _receiver(TruthyConditioned)
    with pytest.raises(ValueError, match="unconditioned|conditioned"):
        run_freeze(tmp_path, saved_policy, receiver=receiver)
    assert receiver.scoring_calls == 0 and frozen_files(tmp_path) == []             # refused before a single score


class LowerIsBetter(RowPolicy):
    def score_sequences(self, seqs):
        real = super().score_sequences(seqs)
        return ScoredSequences(real.values, real.mode, ScoreDirection.LOWER_IS_BETTER, calls=real.calls, detail=real.detail)


class ModeDrifts(RowPolicy):
    """Scores the first request in one mode and the second in another: the two lists would not be comparable."""

    def score_sequences(self, seqs):
        real = super().score_sequences(seqs)
        mode = ScoringMode.SYNTHETIC if seqs[0].condition.assay == "tA" else ScoringMode.MASKED_PLL
        return ScoredSequences(real.values, mode, real.direction, calls=real.calls, detail=real.detail)


def test_the_selector_books_the_highest_scores_so_a_lower_is_better_result_is_refused(tmp_path, saved_policy):
    with pytest.raises(ValueError, match="higher|lower"):
        run_freeze(tmp_path, saved_policy, receiver=_receiver(LowerIsBetter))
    assert frozen_files(tmp_path) == []


def test_both_requests_must_be_scored_in_one_mode_and_one_direction(tmp_path, saved_policy):
    with pytest.raises(ValueError, match="mode"):
        run_freeze(tmp_path, saved_policy, receiver=_receiver(ModeDrifts))
    assert frozen_files(tmp_path) == []


# -- what could make the two lists differ for a reason other than the request -------------------------------------------------

class Drifting(RowPolicy):
    """A model whose weights change while it is being scored (a training-mode running statistic, say)."""

    def score_sequences(self, seqs):
        with torch.no_grad():
            self.model.condition_assay.weight[0, 0] += 1e-3
        return super().score_sequences(seqs)


def test_a_policy_whose_identity_changes_while_it_scores_is_refused(tmp_path, saved_policy):
    with pytest.raises(ValueError, match="identity|changed"):
        run_freeze(tmp_path, saved_policy, receiver=_receiver(Drifting))
    assert frozen_files(tmp_path) == []


def test_a_selector_with_memory_or_its_own_randomness_is_refused_because_it_could_tell_the_requests_apart(tmp_path, saved_policy):
    calls = []

    def counting(scores, draws):
        calls.append(1)
        booked = list(stand_in_selector(scores, draws))
        if len(calls) > 2:                                                         # behaves differently on its third call
            booked[0] = "u"
        return booked

    with pytest.raises(ValueError, match="selector"):
        run_freeze(tmp_path, saved_policy, selector=counting)
    assert frozen_files(tmp_path) == []
    rng = random.Random()
    with pytest.raises(ValueError, match="selector"):
        run_freeze(tmp_path, saved_policy, selector=lambda scores, draws: [rng.choice(["a", "b", "c", "s", "u", None]) for _ in draws])
    assert frozen_files(tmp_path) == []
    run_freeze(tmp_path, saved_policy)                                             # control: the pure stand-in selector passes
    assert len(frozen_files(tmp_path)) == 2


def test_the_selector_sees_immutable_scores_and_draws_and_nothing_else(tmp_path, saved_policy):
    seen = []

    def spy(scores, draws):
        seen.append((type(scores), type(draws)))
        with pytest.raises(TypeError):
            scores["a"] = 9.9                                                      # a selector cannot edit the scores it was given
        return stand_in_selector(scores, draws)

    run_freeze(tmp_path, saved_policy, selector=spy)
    assert all(kinds == (MappingProxyType, tuple) for kinds in seen) and seen


# -- the draws: ONE shared sequence, read once ----------------------------------------------------------------------------

def test_per_request_draws_are_refused_with_a_message_that_says_why(tmp_path, saved_policy):
    receiver = fresh_receiver()
    with pytest.raises(ValueError, match="shared"):
        run_freeze(tmp_path, saved_policy, receiver=receiver, draws={"A": SHARED, "B": SHARED})
    with pytest.raises(ValueError, match="shared"):                               # even IDENTICAL rows: the shape is the contract
        run_freeze(tmp_path, saved_policy, receiver=receiver, draws={"A": SHARED, "B": (0.1, 0.2, 0.3, 0.4, None)})
    assert receiver.scoring_calls == 0 and frozen_files(tmp_path) == []


# Each case is chosen so that ONE guard, and only that guard, refuses it: ``False`` and a zero timedelta both convert to 0.0, which
# is in range, so only the type guards stand between them and a silently accepted draw; ``Fraction(1 - 1e-17)`` is below 1 as a
# Fraction and exactly 1.0 as the float that will actually be used, so only judging the CONVERTED number refuses it.
BAD_DRAWS = [True, False, np.bool_(True), np.bool_(False), np.timedelta64(0, "ns"), np.timedelta64(1, "ns"), "0.5", b"0.5",
             float("nan"), float("inf"), -float("inf"), 1.0, 1, -0.1, Fraction(99999999999999999, 100000000000000000), Decimal("0.5"),
             [0.5], (0.5,), object()]
BAD_DRAW_IDS = ["True", "False", "np_true", "np_false", "timedelta_zero", "timedelta_one", "str", "bytes", "nan", "inf", "neg_inf", "one",
                "int_one", "negative", "fraction_that_rounds_to_one", "decimal", "list", "tuple", "object"]


@pytest.mark.parametrize("bad", BAD_DRAWS, ids=BAD_DRAW_IDS)
def test_every_draw_is_none_or_a_real_number_in_zero_inclusive_one_exclusive(bad, tmp_path, saved_policy):
    receiver = fresh_receiver()
    with pytest.raises(ValueError, match="draw is None or"):
        run_freeze(tmp_path, saved_policy, receiver=receiver, draws=(0.1, 0.2, bad, 0.3, None))
    assert receiver.scoring_calls == 0 and frozen_files(tmp_path) == []


@pytest.mark.parametrize("bad", ["01234", b"01234", {0.1, 0.2, 0.3, 0.4, 0.5}, 5, None],
                         ids=["str", "bytes", "set", "int", "none"])
def test_draws_are_an_ordered_sequence_not_a_string_a_set_or_a_number(bad, tmp_path, saved_policy):
    with pytest.raises(ValueError, match="draws"):
        run_freeze(tmp_path, saved_policy, draws=bad)
    assert frozen_files(tmp_path) == []


def test_the_length_must_equal_the_slot_budget_even_for_a_selector_that_ignores_its_draws(tmp_path, saved_policy):
    """A selector that returns one slot per draw would be caught by its own length check; one that ignores the draws would not,
    and the digest would then describe a draw vector that never decided anything."""
    ignores_draws = lambda scores, draws: ["a", "b", "c", "s", "u"]
    for draws in (SHARED[:4], SHARED + (0.5,), ()):
        with pytest.raises(ValueError, match=r"\d+ draws for a slot budget"):
            run_freeze(tmp_path, saved_policy, draws=draws, selector=ignores_draws)
    assert frozen_files(tmp_path) == []


def _provenance(directory):
    from smallAntibodyGen.evaluation import portfolio
    return {name: portfolio.load_frozen_bookings(Path(directory) / f"frozen_{index}.json")["provenance"] for index, name in enumerate("AB")}


def test_a_one_shot_generator_with_numpy_floats_is_read_once_and_both_requests_get_the_same_draws(tmp_path, saved_policy):
    (tmp_path / "gen").mkdir()
    (tmp_path / "tuple").mkdir()
    seen = []

    def spy(scores, draws):
        seen.append(draws)
        return stand_in_selector(scores, draws)

    run_freeze(tmp_path / "gen", saved_policy, draws=(value for value in (np.float32(0.10), np.float64(0.35), 0.65, np.float32(0.90), None)),
               selector=spy)
    run_freeze(tmp_path / "tuple", saved_policy, draws=SHARED)
    assert len(seen) == 4 and all(row == seen[0] for row in seen) and all(type(v) is float for v in seen[0] if v is not None)
    generated, plain = _provenance(tmp_path / "gen"), _provenance(tmp_path / "tuple")
    assert generated["A"]["draws_sha256"] == generated["B"]["draws_sha256"]          # one vector, one digest, for both requests
    assert generated["A"]["draws_shared"] is True and plain["A"]["draws_shared"] is True
    assert generated["A"]["draws_sha256"] != plain["A"]["draws_sha256"]              # np.float32(0.1) is not the float 0.1: the DIGEST says what was used


def test_negative_zero_and_zero_are_one_draw_and_one_digest(tmp_path, saved_policy):
    (tmp_path / "pos").mkdir()
    (tmp_path / "neg").mkdir()
    run_freeze(tmp_path / "pos", saved_policy, draws=(0.0, 0.35, 0.65, 0.90, None))
    run_freeze(tmp_path / "neg", saved_policy, draws=(-0.0, 0.35, 0.65, 0.90, None))
    assert _provenance(tmp_path / "pos")["A"]["draws_sha256"] == _provenance(tmp_path / "neg")["A"]["draws_sha256"]


# -- the selector is NAMED, not inferred ---------------------------------------------------------------------------------------

@pytest.mark.parametrize("spec", [None, {}, {"name": "m"}, {"version": "1"}, {"name": "", "version": "1"}, {"name": "m", "version": " "},
                                  {"name": 5, "version": "1"}, {"name": "m", "version": "1", "extra": 1},
                                  {"name": "m", "version": "1", "params": [1]}, {"name": "m", "version": "1", "params": []},
                                  {"name": "m", "version": "1", "params": [("t", 1)]},
                                  {"name": "m", "version": "1", "params": {"t": float("nan")}},
                                  {"name": "m", "version": "1", "params": {"t": object()}}, "m@1"],
                         ids=["none", "empty", "no_version", "no_name", "blank_name", "blank_version", "int_name", "extra_key",
                              "list_params", "empty_list_params", "pair_list_params", "nan_params", "object_params", "string"])
def test_the_selector_must_be_named_by_a_spec_with_a_name_a_version_and_finite_json_params(spec, tmp_path, saved_policy):
    receiver = fresh_receiver()
    with pytest.raises(ValueError, match="selector_spec"):
        run_freeze(tmp_path, saved_policy, receiver=receiver, selector_spec=spec)
    assert receiver.scoring_calls == 0 and frozen_files(tmp_path) == []


def test_the_spec_is_recorded_normalised_in_both_freezes(tmp_path, saved_policy):
    run_freeze(tmp_path, saved_policy, selector_spec={"name": "temperature-sampler", "version": "2", "params": {"t": 0.5, "k": [1, 2]}})
    for provenance in _provenance(tmp_path).values():
        assert provenance["selector"] == {"name": "temperature-sampler", "version": "2", "params": {"t": 0.5, "k": [1, 2]}}


# -- the null controls, through the ORDINARY selector -----------------------------------------------------------------------------

class FlatScores(RowPolicy):
    """Every candidate scores 1.0 under both requests: there is no request information in the scores at all."""

    def score_sequences(self, seqs):
        values = tuple(1.0 for _ in seqs)
        return ScoredSequences(values, ScoringMode.SYNTHETIC, ScoreDirection.HIGHER_IS_BETTER, calls=len(values), detail="flat")


class ConditionBlind(RowPolicy):
    """A NON-flat score vector (candidate feature column 0) that ignores the request entirely."""

    def score_sequences(self, seqs):
        values = tuple(float(FEATURE_OF[seq.identity()][0]) for seq in seqs)
        return ScoredSequences(values, ScoringMode.SYNTHETIC, ScoreDirection.HIGHER_IS_BETTER, calls=len(values), detail="blind")


def _lists(result):
    return {name: tuple(row["booked"] for row in result["reports"][name][f"kd_t{name}"]["slots"]) for name in "AB"}


def _diagonal_advantage(result):
    hits = result["requested_hits"]
    return (hits["A"]["kd_tA"] - hits["B"]["kd_tA"]) + (hits["B"]["kd_tB"] - hits["A"]["kd_tB"])


@pytest.mark.parametrize("policy_class,expected", [(FlatScores, ("a", "b", "s", "u", None)), (ConditionBlind, ("a", "a", "s", "u", None))],
                         ids=["flat_scores", "non_flat_condition_blind"])
def test_a_policy_with_no_request_information_books_identical_lists_and_has_zero_diagonal_advantage(
        policy_class, expected, tmp_path, saved_policy):
    """The old per-request draws gave hit matrix [[3,1],[2,3]] (advantage +3) for flat scores: the request was in the DRAWS."""
    result, *_ = audit(tmp_path, saved_policy, receiver=_receiver(policy_class))
    lists = _lists(result)
    assert lists["A"] == lists["B"] == expected
    assert _diagonal_advantage(result) == 0
    hits = result["requested_hits"]
    assert hits["A"] == hits["B"]                                                  # the two rows of the table are the same row
