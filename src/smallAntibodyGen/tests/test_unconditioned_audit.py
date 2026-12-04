"""O10, the unconditioned audit: a policy scored with NO request, frozen, then reported against held-back assay columns.

Contract under test (``eval_harness/unconditioned_audit.py``): the scorer is never given a target, a column or a condition (in BOTH
modes, for conditioned and unconditioned policies alike); ``single_request`` is one pass, one booking list, one cell;
``request_blind_null_control`` is two independent passes whose recorded evidence must be one record, so every hit matrix's
``(M00 - M10) + (M11 - M01)`` is zero and so is each within-column difference; every record is an exact field set compared
type-sensitively; the assay loader names the column its DATA SOURCE holds; and a chain that is merely self-consistent is told apart
from the intended publication only by an external pin.

Oracles. The end-to-end numbers are worked by hand from the fixture (frame ``z, b, a``; scores 2, 3, 1; draws ``0.1, 0.3, None, 0.9``;
the selector books the descending ranking ``[b, z, a]`` at ``floor(draw * 3)``, so ``[b, b, None, a]``). The real-DPLM score is
re-derived from a hand-built single-EOS token row and the model's own native logits, sharing no code with the policy's serialiser.
Every refusal starts from a positive control (the same call without the fault succeeds) and is checked to fire BEFORE any assay is
read, with a loader that records a call as its first statement.

Boundary, stated so it is not mistaken for coverage:
* Offline verification cannot re-derive a booking from a score (it cannot replay a selector) or bind a booked identity to a frame it
  does not have, so a single-mode edit that keeps every structural rule intact is caught only by an external pin. The tests below pin
  what IS detectable; the pins test shows the rest is the pins' job.
* A saved report cannot tell a table that LACKS an identity from one that carries it with nothing measured: ``portfolio`` writes no list of
  absent identities. Offline, a bare ``(null, null)`` is therefore accepted, and an identity is known to exist only through ``joins`` or a
  measured outcome (section 8 pins both sides). Only the reporting process, which holds the tables, compares every identity.
* Still not checkable offline (no assay table is read by the verifier): the VALUES of off-panel predictions and of ``raw`` measurements
  (only their types, units and one-record-per-candidate rule are), and whether two columns with DIFFERENT table digests should have
  listed the same joins (distinct tables legitimately differ). Joins are compared only between reports that claim one table digest and
  one booked list, in canonical order. The file-name case check relies on the directory listing; it cannot see how another volume will
  spell a name that was never listed.
* The fixtures are implementation checks. Nothing here is evidence about a model, an assay or an antibody.
* No fault-injection (mutant) run is recorded by this file; the README's selected-fault evidence belongs in a review run folder.
"""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from smallAntibodyGen.eval_harness import (
    AuditTarget, EligibleFrame, FrozenUnconditionedAudit, UnconditionedAuditMode, UnconditionedAuditProtocol,
    build_unconditioned_protocol, freeze_unconditioned_requests, load_frozen_audit, load_frozen_unconditioned_audit, report_requests,
    report_unconditioned_requests, run_unconditioned_audit, verify_audit, verify_unconditioned_audit,
)
from smallAntibodyGen.eval_harness import base_audit
from smallAntibodyGen.eval_harness import unconditioned_audit as ua
from smallAntibodyGen.evaluation import portfolio
from smallAntibodyGen.experiments import her2_routes_serial as serial
from smallAntibodyGen.experiments.her2_routes_conditions import ConditionSpec
from smallAntibodyGen.models import dplm_policy as dplm
from smallAntibodyGen.policies import AntibodySequence, PolicyCapabilities, ScoreDirection, ScoredSequences, ScoringMode
from smallAntibodyGen.policies.base import AntibodyPolicy, ModelLineage, digest
from smallAntibodyGen.policies.dplm import DPLMPolicy
from test_base_audit_envelope import Loader as BaseLoader
from test_base_audit_envelope import freeze as base_freeze
from test_base_audit_envelope import read, rewrite_protocol, sealed, write
from test_dplm_policy import conditioned as real_model
from test_dplm_policy import randomise_tables
from test_two_request_reporting import saved_policy  # noqa: F401  (a fixture, used by name)

H, L = serial.HEAVY, serial.LIGHT
SINGLE, NULL = UnconditionedAuditMode.SINGLE_REQUEST, UnconditionedAuditMode.REQUEST_BLIND_NULL_CONTROL
T1, T2 = AuditTarget("T1", "colX"), AuditTarget("T2", "colY")
TARGETS = {SINGLE: [T1], NULL: [T1, T2]}

#: Frame order is z, b, a ON PURPOSE: neither alphabetical nor score order, so an implementation that sorts the frame is caught.
SEQS = {
    "z": AntibodySequence("QVQLVESGGG", "DIQMTQSPSS", edit_sites=((H, 3), (L, 2))),
    "b": AntibodySequence("QVQLQESGPGLVKPSE", "EIVLTQSPG", edit_sites=((H, 5),)),
    "a": AntibodySequence("EVQLVESGGGLVQ", "DIVMTQSPDSLAV", edit_sites=((H, 4), (H, 6))),
}
IDENTITY = {key: seq.identity() for key, seq in SEQS.items()}
SCORES = {"z": 2.0, "b": 3.0, "a": 1.0}
BY_IDENTITY = {IDENTITY[key]: value for key, value in SCORES.items()}
DRAWS = (0.1, 0.3, None, 0.9)
SELECTOR_SPEC = {"name": "descending-rank-floor", "version": "1", "params": {}}
BOOKED = ["b", "b", None, "a"]
A_LIST, B_LIST = ("b", "b", None, "a"), ("z", "z", None, "a")           # two different, individually valid lists for the same inputs
TABLES = {"colX": {"b": (True, True), "a": (False, False)}, "colY": {"b": (False, True), "a": (True, False)}}
SPEC_DOC = {"requested": {"column": "kd", "threshold_nM": 10.0}, "downstream": {"endpoint": "expression", "min": 0.5}}
FOREIGN = b"somebody else's bytes"


def make_frame():
    return EligibleFrame.lock(SEQS)


def _inventory(mode):
    count = len(TARGETS[mode])
    frozen = ["evaluation_protocol.json", "freeze_manifest.json", *(f"frozen_{i}.json" for i in range(count))]
    reports = [f"report_{i}_{j}.json" for i in range(count) for j in range(count)]
    return sorted(frozen), sorted([*frozen, *reports, "audit.json"])


FREEZE_ONLY, COMPLETE = {mode: _inventory(mode)[0] for mode in TARGETS}, {mode: _inventory(mode)[1] for mode in TARGETS}

EXPECTED = {
    SINGLE: dict(score_calls=1, selector_calls=2, columns=["colX"], delta=None,
                 requested={"T1": {"colX": 2}}, joint={"T1": {"colX": 2}}, distinct={"T1": {"colX": 1}}),
    NULL: dict(score_calls=2, selector_calls=4, columns=["colX", "colY"],
               requested={t: {"colX": 2, "colY": 1} for t in ("T1", "T2")}, joint={t: {"colX": 2, "colY": 0} for t in ("T1", "T2")},
               distinct={t: {"colX": 1, "colY": 0} for t in ("T1", "T2")},
               delta={"requested_hits": 0, "joint_hits": 0, "distinct_joint_hits": 0}),
}


@pytest.fixture(autouse=True)
def _fixed_code_revision(monkeypatch):
    """``code_revision()`` forks git; the wiring of the real function is pinned by its own test below."""
    monkeypatch.setattr(ua, "code_revision", lambda: {"git_commit": "0" * 40, "git_dirty": False})


# -- fixtures: a policy, a selector, an assay loader, each recording what it was asked ------------------------------------------------------

class FixturePolicy(AntibodyPolicy):
    """A deterministic policy with the REAL ``AntibodyPolicy`` identity and checkpoint plumbing. A score is the fixture's table value plus
    ``bias``; ``bias`` and ``epoch`` are the state a checkpoint and the identity bind. ``script(call, policy, values)`` injects faults."""

    name = "fixture-policy"

    def __init__(self, *, conditioned=False, supports=None, vocabulary=None, mode=ScoringMode.MASKED_PLL, modes=None, bias=0.0,
                 script=None):
        self.conditioned, self.vocabulary, self.mode, self.modes = conditioned, vocabulary, mode, dict(modes or {})
        self.supports = conditioned if supports is None else supports
        self.bias, self.epoch, self.script, self.batches = bias, 0, script, []

    @property
    def capabilities(self):
        return PolicyCapabilities(family="masked_lm", default_scoring_mode=self.mode, supports_exact_logprob=False, supports_bf16=False,
                                  supports_conditions=self.supports)

    @property
    def lineage(self):
        return ModelLineage()

    def condition_vocabulary(self):
        if self.vocabulary is not None:
            return self.vocabulary
        return {"conditioned": self.conditioned, "assays": ["colX"] if self.conditioned else []}

    def score_sequences(self, seqs):
        call = len(self.batches)
        self.batches.append([(seq.identity(), seq.condition) for seq in seqs])
        values = [BY_IDENTITY[seq.identity()] + self.bias for seq in seqs]
        if self.script is not None:
            values = self.script(call, self, values)
        return ScoredSequences(tuple(float(v) for v in values), self.modes.get(call, self.mode), ScoreDirection.HIGHER_IS_BETTER,
                               calls=len(values), detail="fixture table value plus bias")

    def checkpoint_state(self):
        return {"bias": torch.tensor([self.bias], dtype=torch.float32)}, {"fixture": "v1"}

    def load_checkpoint_state(self, state, meta):
        self.bias = float(state["bias"][0])
        return {}

    def state_sha256(self):
        return digest({"bias": self.bias, "epoch": self.epoch})


def ranked(scores, draws):
    """Books ``ranking[floor(draw * n)]`` over the descending ranking; an empty slot for a ``None`` draw."""
    order = sorted(scores, key=lambda key: -scores[key])
    return tuple(None if draw is None else order[math.floor(draw * len(order))] for draw in draws)


class SelectorSpy:
    """The selector, recording what it was handed. ``script(call, scores, draws)`` replaces the default behaviour."""

    def __init__(self, script=None):
        self.calls, self.script = [], script

    def __call__(self, scores, draws):
        number = len(self.calls)
        self.calls.append((dict(scores), tuple(draws)))
        return ranked(scores, draws) if self.script is None else self.script(number, scores, draws)


class ColumnLoader:
    """``assay_loader(expected_column) -> (source_column, table, options)``. The call is recorded as the FIRST statement."""

    def __init__(self, tables=None, directory=None, on_call=None):
        self.tables, self.directory, self.on_call = TABLES if tables is None else tables, directory, on_call
        self.columns, self.seen = [], []

    def __call__(self, column):
        self.columns.append(column)
        if self.directory is not None:
            self.seen.append(files(self.directory))
        if self.on_call is not None:
            self.on_call(column, len(self.columns))
        return column, self.tables[column], {}


def files(directory):
    directory = Path(directory)
    return sorted(path.name for path in directory.iterdir()) if directory.is_dir() else []


def blobs(directory):
    return {path.name: path.read_bytes() for path in sorted(Path(directory).iterdir())}


def arguments(mode, directory):
    return dict(mode=mode, scorer_call_budget=3, slot_budget=4, draws=DRAWS, selector=ranked, selector_spec=SELECTOR_SPEC, directory=directory)


def freeze(mode, directory, policy=None, **overrides):
    given = {**arguments(mode, directory), **overrides}
    targets = given.pop("targets", TARGETS[mode])
    return freeze_unconditioned_requests(FixturePolicy() if policy is None else policy, make_frame(), targets, **given)


def complete(mode, tmp_path, name="audit", policy=None, loader=None, **overrides):
    """Freeze, then report. Returns ``(frozen, audit)``."""
    frozen = freeze(mode, tmp_path / name, policy, **overrides)
    audit = report_unconditioned_requests(frozen, ColumnLoader() if loader is None else loader, aliases=overrides.get("aliases"),
                                          evaluation_spec=overrides.get("evaluation_spec"))
    return frozen, audit


def build(**overrides):
    given = dict(mode=SINGLE, scorer_call_budget=3, slot_budget=4, draws=DRAWS, selector_spec=SELECTOR_SPEC)
    given.update(overrides)
    targets = given.pop("targets", TARGETS[given["mode"]] if isinstance(given["mode"], UnconditionedAuditMode) else [T1])
    return build_unconditioned_protocol(make_frame(), targets, **given)


def rewrite_manifest(directory, mutate):
    path = Path(directory) / "freeze_manifest.json"
    manifest = read(path)
    mutate(manifest)
    write(path, sealed(manifest))


def rewrite_freeze(directory, index, mutate):
    """Edit one booking list, reseal it, and point the (resealed) manifest at it: the chain is consistent apart from the edit."""
    path = Path(directory) / f"frozen_{index}.json"
    artifact = read(path)
    mutate(artifact)
    artifact = sealed(artifact)
    write(path, artifact)
    rewrite_manifest(directory, lambda manifest: manifest["freezes"][index].update(sha256=artifact["sha256"]))


def repair_summary(directory):
    """Make ``audit.json`` agree with the report files' actual bytes, as a careful forger would."""
    directory = Path(directory)
    summary = read(directory / "audit.json")
    for entry in summary["reports"]:
        entry["file_sha256"] = hashlib.sha256((directory / entry["path"]).read_bytes()).hexdigest()
    write(directory / "audit.json", sealed(summary))


def pins(frozen, audit):
    return dict(expected_protocol_sha256=frozen.protocol_sha256, expected_manifest_sha256=frozen.manifest_sha256,
                expected_audit_sha256=audit["sha256"])


# -- 1. single and null, end to end ---------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("mode", [SINGLE, NULL], ids=["single", "null"])
def test_a_request_free_audit_books_the_ranked_candidates_and_reports_each_assay_column(mode, tmp_path):
    """Hand-worked: bookings [b, b, None, a]. Column X: b=(T,T) twice, a=(F,F) -> requested 2, joint 2, distinct 1. Column Y: b=(F,T),
    a=(T,F) -> requested 1, joint 0, distinct 0. A loader that routed Y's table to X would give [1, 0, 0] in column X instead."""
    want, directory = EXPECTED[mode], tmp_path / "audit"
    registered = build(mode=mode)
    at_score = []

    def watch(call, policy, values):
        at_score.append((files(directory), read(directory / "evaluation_protocol.json")["sha256"]))
        return values

    policy, selector = FixturePolicy(script=watch), SelectorSpy()
    frozen = freeze(mode, directory, policy, selector=selector, expected_protocol_sha256=registered.sha256)

    assert at_score == [(["evaluation_protocol.json"], registered.sha256)] * want["score_calls"]     # the rules are on disk before every score
    assert isinstance(frozen, FrozenUnconditionedAudit) and frozen.mode is mode and frozen.directory == directory
    assert frozen.targets == tuple(t.name for t in TARGETS[mode]) and frozen.columns == tuple(want["columns"])
    assert frozen.protocol_sha256 == registered.sha256 and files(directory) == FREEZE_ONLY[mode]
    assert policy.batches == [[(IDENTITY[key], None) for key in "zba"]] * want["score_calls"]          # frame order; no condition, ever
    assert [list(scores) for scores, _ in selector.calls] == [["z", "b", "a"]] * want["selector_calls"]
    assert all(scores == SCORES and draws == DRAWS for scores, draws in selector.calls)                # every replay sees the same inputs
    for index, target in enumerate(TARGETS[mode]):
        artifact = read(directory / f"frozen_{index}.json")
        provenance = artifact["provenance"]
        assert artifact["request"] == target.name and artifact["bookings"] == BOOKED
        assert provenance["score_rows"] == [["z", 2.0], ["b", 3.0], ["a", 1.0]]
        assert provenance["evaluation_column"] == target.column and provenance["request_condition"] is None
        assert provenance["booked_identities"] == {"a": IDENTITY["a"], "b": IDENTITY["b"]}
        assert provenance["scorer_calls"] == 3 and provenance["draws_shared"] is True

    def manifest_is_complete(column, number):
        load_frozen_unconditioned_audit(directory, expected_protocol_sha256=registered.sha256, expected_manifest_sha256=frozen.manifest_sha256)

    loader = ColumnLoader(directory=directory, on_call=manifest_is_complete)
    audit = report_unconditioned_requests(frozen, loader)
    assert loader.columns == want["columns"] and loader.seen == [FREEZE_ONLY[mode]] * len(want["columns"])   # frozen, no report yet, in order
    assert files(directory) == COMPLETE[mode]
    assert (audit["requested_hits"], audit["joint_hits"], audit["distinct_joint_hits"]) == (want["requested"], want["joint"], want["distinct"])
    assert audit["diagonal_minus_off_diagonal"] == want["delta"]
    assert audit["mode"] == mode.value and audit["condition"] is None and audit["assay_columns_read"] == want["columns"]
    assert audit["policy_conditioned"] is False and audit["benchmark_grade"] is True and audit["scoring_mode"] == "masked_pll"
    assert audit["checkpoint_sha256"] is None and all(row["counts"]["slots"] == 4 for row in audit["reports"])
    assert audit == verify_unconditioned_audit(directory, **pins(frozen, audit))


@pytest.mark.parametrize("mode", [SINGLE, NULL], ids=["single", "null"])
def test_a_policy_that_supports_conditions_is_still_scored_with_none_and_under_the_same_protocol(mode, tmp_path):
    conditioned_policy = FixturePolicy(conditioned=True)
    frozen, audit = complete(mode, tmp_path, policy=conditioned_policy)
    plain = freeze(mode, tmp_path / "plain")
    assert audit["policy_conditioned"] is True and frozen.manifest["condition_vocabulary"]["conditioned"] is True
    assert frozen.manifest["policy"]["capabilities"]["supports_conditions"] is True
    assert all(condition is None for batch in conditioned_policy.batches for _, condition in batch)
    assert audit["condition"] is None and read(frozen.directory / "frozen_0.json")["provenance"]["request_condition"] is None
    assert frozen.protocol_sha256 == plain.protocol_sha256 and plain.manifest["policy_conditioned"] is False   # the rules do not name the model


def test_the_mode_is_the_enum_or_exactly_its_wire_string_and_nothing_near_it():
    assert build(mode="single_request").sha256 == build(mode=SINGLE).sha256
    assert build(mode="request_blind_null_control", targets=[T1, T2]).sha256 == build(mode=NULL).sha256
    for bad in ("Single_Request", "single", "", None, True, 1, ["single_request"]):
        with pytest.raises(ValueError, match="mode is one of"):
            build(mode=bad)


def test_the_manifest_records_the_code_revision_the_freeze_saw(tmp_path, monkeypatch):
    sentinel = {"git_commit": "1" * 40, "git_dirty": True}
    monkeypatch.setattr(ua, "code_revision", lambda: dict(sentinel))
    frozen, audit = complete(SINGLE, tmp_path)
    assert frozen.manifest["code_revision"] == sentinel == audit["code_revision"]


# -- 2. a real DPLM on CPU --------------------------------------------------------------------------------------------------------------------

class SpyDPLM(DPLMPolicy):
    def __init__(self, model):
        super().__init__(model)
        self.seen = []

    def score_sequences(self, seqs):
        seqs = list(seqs)
        self.seen.append([seq.condition for seq in seqs])
        return super().score_sequences(seqs)


def real_policy(*, conditioned_flag, seed):
    spec = ConditionSpec(assays=("colX", "colY")) if conditioned_flag else None
    model = real_model(spec, seed=seed, token_layout="single_eos")
    if conditioned_flag:
        randomise_tables(model, std=0.4, seed=7)           # non-zero rows: a scorer that DID pass a request would now move the score
    return SpyDPLM(model)


def hand_log_pll(policy, seq, layout):
    """The oracle: the token row written out by hand, the model's own native logits with NO condition, a softmax over the twenty
    canonical residues at the masked site. ``legacy_double_eos`` adds the second <eos> the single-EOS layout lacks."""
    heavy, light = ([dplm.DPLM_RESIDUE_IDS[r] for r in chain] for chain in (seq.heavy, seq.light))
    extra = [dplm.DPLM_EOS_ID] if layout == "legacy_double_eos" else []
    row = [dplm.DPLM_CLS_ID, *heavy, dplm.DPLM_EOS_ID, *extra, dplm.DPLM_CLS_ID, *light, dplm.DPLM_EOS_ID]
    total, model = 0.0, policy.model.eval()
    for chain, index in seq.edit_sites:
        offset = 1 if chain == H else len(heavy) + 3 + len(extra)
        masked = list(row)
        masked[offset + index] = dplm.DPLM_MASK_ID
        with torch.no_grad():
            logits = model.logits_native_ids(torch.tensor([masked]), condition_indices=None)
        at_site = logits[0, offset + index][list(dplm.DPLM_CANONICAL_IDS)]
        residue = (seq.heavy if chain == H else seq.light)[index]
        total += float(torch.log_softmax(at_site.float(), dim=-1)[dplm.canonical_index(residue)])
    return total


@pytest.mark.parametrize("conditioned_flag", [False, True], ids=["unconditioned", "conditioned"])
def test_a_real_dplm_is_scored_on_the_hand_built_single_eos_rows_with_no_condition(conditioned_flag, tmp_path):
    """Both models are scored under one O10 protocol. The persisted score of every candidate (paired, with a LIGHT-chain edit site on
    ``z``) equals the hand oracle to float32 tolerance (the policy batches a candidate's sites in one forward; the oracle runs them one
    at a time, so the summation order differs). The legacy double-<eos> row scores ``z`` differently, so the layout is really exercised."""
    policy = real_policy(conditioned_flag=conditioned_flag, seed=3)
    directory = tmp_path / "dplm"
    audit = run_unconditioned_audit(policy, make_frame(), TARGETS[SINGLE], assay_loader=ColumnLoader(), **arguments(SINGLE, directory))
    provenance = read(directory / "frozen_0.json")["provenance"]
    rows = dict(provenance["score_rows"])
    assert list(rows) == ["z", "b", "a"]
    for key, seq in SEQS.items():
        assert rows[key] == pytest.approx(hand_log_pll(policy, seq, "single_eos"), abs=1e-5)
    assert abs(rows["z"] - hand_log_pll(policy, SEQS["z"], "legacy_double_eos")) > 1e-6
    assert policy.seen == [[None, None, None]]                                       # one pass, every condition None, conditioned or not
    assert audit["scoring_mode"] == "masked_pll" and audit["benchmark_grade"] is True and audit["condition"] is None
    assert audit["policy_conditioned"] is conditioned_flag
    assert provenance["model"]["capabilities"]["supports_conditions"] is conditioned_flag
    assert provenance["model"]["token_layout"] == provenance["model"]["effective_config"]["token_layout"] == "single_eos"
    assert provenance["benchmark_grade"] is True and provenance["policy_conditioned"] is conditioned_flag


# -- 3. independent passes and selector replay ------------------------------------------------------------------------------------------------

def refused_freeze(tmp_path, match, *, mode=NULL, policy=None, selector=None, **overrides):
    """The control (no fault) freezes; the faulted freeze is refused and leaves nothing behind. Returns its policy and selector."""
    freeze(mode, tmp_path / "control")
    policy = FixturePolicy() if policy is None else policy
    selector = SelectorSpy() if selector is None else selector
    with pytest.raises(ValueError, match=match):
        freeze(mode, tmp_path / "fault", policy, selector=selector, **overrides)
    assert files(tmp_path / "fault") == []
    return policy, selector


def test_a_rank_preserving_drift_of_one_unbooked_score_on_the_second_pass_is_refused_before_selection(tmp_path):
    """z moves 2.0 -> 2.5 on pass 1: the ranking [b, z, a] and every booking are unchanged, so only the persisted rows can show it."""
    drift = lambda call, policy, values: [values[0] + 0.5, *values[1:]] if call == 1 else values        # noqa: E731
    assert ranked({"z": 2.5, "b": 3.0, "a": 1.0}, DRAWS) == ranked(SCORES, DRAWS)
    policy, selector = refused_freeze(tmp_path, "differs from pass 0", policy=FixturePolicy(script=drift))
    assert len(policy.batches) == 2 and selector.calls == []                    # pass 1 was REALLY scored, and nothing was booked from it


def test_a_scoring_mode_that_changes_between_the_passes_is_refused(tmp_path):
    policy, selector = refused_freeze(tmp_path, "different scoring modes", policy=FixturePolicy(modes={1: ScoringMode.SYNTHETIC}))
    assert len(policy.batches) == 2 and selector.calls == []


@pytest.mark.parametrize("mode", [SINGLE, NULL], ids=["single", "null"])
def test_a_policy_whose_identity_moves_while_it_scores_is_refused(mode, tmp_path):
    bump = lambda call, policy, values: (setattr(policy, "epoch", policy.epoch + 1), values)[1]         # noqa: E731
    policy, selector = refused_freeze(tmp_path, "identity changed", mode=mode, policy=FixturePolicy(script=bump))
    assert selector.calls == []


SELECTOR_FAULTS = [
    ("alternates-single", SINGLE, lambda n, s, d: A_LIST if n % 2 == 0 else B_LIST, "not a pure function", 2),
    ("alternates-null", NULL, lambda n, s, d: A_LIST if n % 2 == 0 else B_LIST, "not a pure function", 3),
    ("changes-only-on-replay", NULL, lambda n, s, d: A_LIST if n < 2 else B_LIST, "not a pure function", 3),
    # [A, B, B, A]: the replay (pass 1 first, then pass 0) agrees, so only the final cross-pass comparison can object. A replay in FORWARD
    # order would see B where pass 0 booked A and fail with "pure function" instead: the match pins the reverse order.
    ("different-lists-per-pass", NULL, lambda n, s, d: (A_LIST, B_LIST, B_LIST, A_LIST)[n], "booked different lists", 4),
]


@pytest.mark.parametrize("name,mode,script,match,calls", SELECTOR_FAULTS, ids=[case[0] for case in SELECTOR_FAULTS])
def test_a_selector_that_is_not_a_function_of_scores_and_draws_is_refused(name, mode, script, match, calls, tmp_path):
    policy, selector = refused_freeze(tmp_path, match, mode=mode, selector=SelectorSpy(script))
    assert len(selector.calls) == calls                                         # it failed where the replay says it must, not earlier or later
    assert len(policy.batches) == len(TARGETS[mode])                           # and replaying never re-scored


# -- 4. protocol, identity and schema refusals ------------------------------------------------------------------------------------------------

PROTOCOL_REFUSALS = [
    ("two-request-mode", dict(mode="two_request"), "mode is one of"),
    ("single-with-two-targets", dict(mode=SINGLE, targets=[T1, T2]), "takes exactly 1"),
    ("null-with-one-target", dict(mode=NULL, targets=[T1]), "takes exactly 2"),
    ("null-with-three-targets", dict(mode=NULL, targets=[T1, T2, AuditTarget("T3", "colZ")]), "takes exactly 2"),
    ("targets-not-audit-targets", dict(targets=[("T1", "colX")]), "takes exactly 1"),
    ("one-bare-target", dict(targets=T1), "ordered sequence"),
    ("names-collide-under-casefold", dict(mode=NULL, targets=[AuditTarget("T1", "colX"), AuditTarget("t1", "colY")]), "distinct names"),
    ("columns-collide-under-casefold", dict(mode=NULL, targets=[AuditTarget("T1", "colX"), AuditTarget("T2", "COLx")]), "distinct names"),
    ("budget-short-of-the-candidates", dict(scorer_call_budget=2), "cannot score"),
    ("budget-is-a-bool", dict(scorer_call_budget=True), "positive integer"),
    ("slot-budget-is-a-float", dict(slot_budget=4.0), "positive integer"),
    ("draws-per-target", dict(mode=NULL, draws={"T1": DRAWS, "T2": DRAWS}), "ONE shared sequence"),
    ("draws-do-not-fill-the-slots", dict(draws=DRAWS[:3]), "draws for a slot budget"),
    ("draw-out-of-range", dict(draws=(0.1, 0.3, None, 1.0)), "None or a number in"),
    ("aliases-merge-two-candidates", dict(aliases={"z": "b"}), "would merge"),
    ("empty-evaluation-spec", dict(evaluation_spec={}), "nonempty mapping"),
    ("unknown-aggregation", dict(aggregation="median"), "aggregation is one of"),
]


@pytest.mark.parametrize("name,overrides,match", PROTOCOL_REFUSALS, ids=[case[0] for case in PROTOCOL_REFUSALS])
def test_a_protocol_that_breaks_a_rule_is_refused_before_a_model_or_an_assay_exists(name, overrides, match, tmp_path):
    assert isinstance(build(), UnconditionedAuditProtocol)                      # the positive control
    with pytest.raises(ValueError, match=match):
        build(**overrides)
    # the same refusal comes from freeze, before the first score and without creating a directory
    policy = FixturePolicy()
    mode = overrides.get("mode", SINGLE)
    if isinstance(mode, UnconditionedAuditMode):
        with pytest.raises(ValueError, match=match):
            freeze(mode, tmp_path / "audit", policy, **{k: v for k, v in overrides.items() if k != "mode"})
        assert policy.batches == [] and files(tmp_path / "audit") == []


def test_a_target_is_a_name_and_a_column_and_carries_no_condition():
    assert AuditTarget("T1", "colX") == AuditTarget("T1", "colX")
    with pytest.raises(TypeError):
        AuditTarget("T1", "colX", None)
    for name, column in (("bad name", "col"), ("T1", "-col"), ("", "col"), ("T1", "a/b"), (1, "col")):
        with pytest.raises(ValueError, match="simple identifier"):
            AuditTarget(name, column)


def test_aliases_that_name_one_candidate_externally_are_accepted_and_one_physical_antibody_is_never_two_candidates():
    assert build(aliases={"z": "z_external"}).document()["aliases_sha256"] == digest({"z": "z_external"})
    with pytest.raises(ValueError, match=r"same VH\|VL sequence"):
        EligibleFrame.lock({"p": SEQS["z"], "q": SEQS["z"]})


def test_the_protocol_is_model_independent_pure_data_that_owns_what_it_was_given():
    draws, aliases, spec = list(DRAWS), {"z": "z_external"}, {"name": "s", "version": "1", "params": {"k": [1, 2]}}
    protocol = build(draws=draws, aliases=aliases, selector_spec=spec, evaluation_spec=dict(SPEC_DOC), aggregation="any_pass")
    pinned = protocol.sha256
    draws[0], aliases["z"] = 0.99, "elsewhere"
    spec["params"]["k"].append(3)
    edited = protocol.document()
    edited["draws"]["values"][0] = 0.5
    edited["targets"].clear()
    protocol.body()["selector"]["params"]["k"].append(4)
    document = protocol.document()
    assert protocol.sha256 == pinned == document["sha256"] == digest({k: v for k, v in document.items() if k != "sha256"})
    assert document == {
        "schema": "unconditioned-audit-protocol/1", "mode": "single_request", "condition": None,
        "targets": [{"name": "T1", "column": "colX"}], "eligible_frame_sha256": make_frame().digest(),
        "candidate_ids_sha256": digest(["z", "b", "a"]), "candidates": 3, "aggregation": "any_pass",
        "aliases_sha256": digest({"z": "z_external"}), "evaluation_spec_sha256": digest(SPEC_DOC), "slot_budget": 4,
        "scorer_call_budget_per_pass": 3, "draws": {"shared": True, "values": [0.1, 0.3, None, 0.9], "sha256": digest([0.1, 0.3, None, 0.9])},
        "selector": {"name": "s", "version": "1", "params": {"k": [1, 2]}}, "sha256": pinned}


@pytest.mark.parametrize("policy_kwargs,match", [
    (dict(vocabulary={"assays": []}), "real boolean"),
    (dict(vocabulary={"conditioned": 1, "assays": []}), "real boolean"),
    (dict(vocabulary={"conditioned": "false"}), "real boolean"),
    (dict(conditioned=False, supports=True), "disagree"),
    (dict(conditioned=True, supports=False), "disagree"),
], ids=["flag-missing", "flag-integer", "flag-text", "vocabulary-false-capabilities-true", "vocabulary-true-capabilities-false"])
def test_a_policy_whose_conditioned_flag_is_not_a_real_boolean_or_disagrees_with_its_capabilities_is_refused(policy_kwargs, match, tmp_path):
    freeze(SINGLE, tmp_path / "control", FixturePolicy(conditioned=True))       # a conditioned policy is valid: both flags are valid in this mode
    policy = FixturePolicy(**policy_kwargs)
    with pytest.raises(ValueError, match=match):
        freeze(SINGLE, tmp_path / "fault", policy)
    assert policy.batches == [] and files(tmp_path / "fault") == []


def test_pre_registration_refuses_a_different_frame_or_rules_before_the_first_score(tmp_path):
    registered = build(mode=NULL)
    freeze(NULL, tmp_path / "control", expected_protocol_sha256=registered.sha256, expected_frame_sha256=make_frame().digest())
    for overrides, match in ((dict(expected_frame_sha256="0" * 64), "not the locked one"),
                             (dict(expected_protocol_sha256="0" * 64), "not the pre-registered one"),
                             (dict(draws=(0.1, 0.3, None, 0.95), expected_protocol_sha256=registered.sha256), "not the pre-registered one")):
        policy = FixturePolicy()
        with pytest.raises(ValueError, match=match):
            freeze(NULL, tmp_path / "fault", policy, **overrides)
        assert policy.batches == [] and files(tmp_path / "fault") == []


def test_the_two_audit_families_refuse_each_others_directories_before_any_assay_access(tmp_path, saved_policy):
    """A REAL conditioned base-audit directory (two named requests) and an O10 directory: neither family's loader, verifier or reporter
    accepts the other's, and the assay loader is never called."""
    base_dir, ours = tmp_path / "base", tmp_path / "ours"
    report_requests(base_freeze(base_dir, saved_policy), BaseLoader())
    freeze(NULL, ours)
    load_frozen_unconditioned_audit(ours)                                       # the positive controls: each family reads its own
    load_frozen_audit(base_dir)
    mine, theirs = ColumnLoader(), BaseLoader()
    for call in (lambda: load_frozen_unconditioned_audit(base_dir), lambda: verify_unconditioned_audit(base_dir),
                 lambda: report_unconditioned_requests(base_dir, mine)):
        with pytest.raises(ValueError, match="unconditioned-audit-manifest/1"):
            call()
    for call in (lambda: load_frozen_audit(ours), lambda: verify_audit(ours), lambda: report_requests(ours, theirs)):
        with pytest.raises(ValueError, match="base-audit-manifest/1"):
            call()
    assert mine.columns == [] and theirs.columns == [] and files(ours) == FREEZE_ONLY[NULL]


# -- 5. resealed artifacts ---------------------------------------------------------------------------------------------------------------------

def _prov(edit):
    return lambda artifact: edit(artifact["provenance"])


def _reorder_scores(p):
    p["score_rows"][0], p["score_rows"][1] = p["score_rows"][1], p["score_rows"][0]
    p["scores_sha256"] = digest(p["score_rows"])


def _integer_score(p):
    p["score_rows"][0][1] = 2
    p["scores_sha256"] = digest(p["score_rows"])


def _stale_score(p):
    p["score_rows"][1][1] = 3.5                                                 # edited, and the digest next to it NOT updated


def _undeclared_mode(p):
    p["scoring"]["mode"], p["benchmark_grade"] = "synthetic", False             # each freeze consistent in itself, the manifest says otherwise


def _forget_condition(p):
    del p["request_condition"]


def _manifest_synthetic(m):
    m["scoring_mode"], m["benchmark_grade"] = "synthetic", False


def _reseal_policy(m):
    m["policy"]["state_sha256"] = "0" * 64
    m["policy_identity_sha256"] = digest(m["policy"])


def _forget_protocol_condition(p):
    del p["condition"]


def _integer_draw(p):
    p["draws"]["values"][0] = 0                      # in range, but written as an integer: the writer produces 0.0
    p["draws"]["sha256"] = digest(p["draws"]["values"])


def _stale_draws(p):
    p["draws"]["values"][0] = 0.2


def _second_target(p):
    p["targets"].append({"name": "T9", "column": "colZ"})


def _draws_per_target(p):
    p["draws"] = {"T1": p["draws"]["values"]}


RESEALED = [
    # (id, which document, in-place edit, expected refusal)
    ("identity-is-not-a-sequence", "freeze", _prov(lambda p: p["booked_identities"].update(b="not-an-identity")), "no valid VH|VL identity".replace("|", r"\|")),
    ("two-ids-one-sequence", "freeze", _prov(lambda p: p["booked_identities"].update(a=p["booked_identities"]["b"])), r"same VH\|VL sequence"),
    ("identity-missing", "freeze", _prov(lambda p: p["booked_identities"].pop("a")), "exactly the distinct booked ids"),
    ("score-rows-reordered", "freeze", _prov(_reorder_scores), "original order"),
    ("score-is-an-integer", "freeze", _prov(_integer_score), r"not \[candidate id"),
    ("score-digest-stale", "freeze", _prov(_stale_score), "recorded digest"),
    ("column-reference", "freeze", _prov(lambda p: p.update(evaluation_column="colY")), "'evaluation_column'"),
    ("mode", "freeze", _prov(lambda p: p.update(mode="request_blind_null_control")), "'mode'"),
    ("policy-flag", "freeze", _prov(lambda p: p.update(policy_conditioned=True)), "'policy_conditioned'"),
    ("checkpoint-binding", "freeze", _prov(lambda p: p.update(checkpoint_sha256="ab" * 32)), "'checkpoint_sha256'"),
    ("benchmark-grade-flipped", "freeze", _prov(lambda p: p.update(benchmark_grade=False)), "benchmark grade"),
    ("benchmark-grade-as-integer", "freeze", _prov(lambda p: p.update(benchmark_grade=1)), "benchmark grade"),
    ("scoring-mode-the-manifest-did-not-declare", "freeze", _prov(_undeclared_mode), "one mode the manifest declares"),
    ("scorer-calls-as-bool", "freeze", _prov(lambda p: p.update(scorer_calls=True)), "not whole numbers"),
    ("request-condition-set", "freeze", _prov(lambda p: p.update(request_condition="high")), "'request_condition'"),
    ("request-condition-missing", "freeze", _prov(_forget_condition), "expected"),
    ("model-identity", "freeze", _prov(lambda p: p["model"].update(policy="someone-else")), "'model'"),
    ("draws-shared-as-one", "freeze", _prov(lambda p: p.update(draws_shared=1)), "'draws_shared'"),
    ("booking-index-as-bool", "freeze", _prov(lambda p: p.update(booking_index=False)), "'booking_index'"),
    ("manifest-mode", "manifest", lambda m: m.update(mode="request_blind_null_control"), "disagree about the audit mode"),
    ("manifest-policy-flag", "manifest", lambda m: m.update(policy_conditioned=True), "policy_conditioned flag disagrees"),
    ("vocabulary-flag-not-a-bool", "manifest", lambda m: m["condition_vocabulary"].update(conditioned=0), "real boolean"),
    ("vocabulary-says-conditioned", "manifest", lambda m: m.update(condition_vocabulary={"conditioned": True, "assays": []}), "disagree"),
    ("vocabulary-is-not-the-hashed-one", "manifest", lambda m: m["condition_vocabulary"].update(assays=["colZ"]), "policy identity hashed"),
    ("manifest-checkpoint-binding", "manifest", lambda m: m.update(checkpoint_sha256="ab" * 32), "'checkpoint_sha256'"),
    ("manifest-checkpoint-not-a-digest", "manifest", lambda m: m.update(checkpoint_sha256="xyz"), "sha256 or null"),
    ("manifest-benchmark-grade", "manifest", lambda m: m.update(benchmark_grade=False), "benchmark grade"),
    ("manifest-scoring-mode", "manifest", _manifest_synthetic, "one mode the manifest declares"),
    ("manifest-code-revision", "manifest", lambda m: m.update(code_revision={"git_commit": "xyz", "git_dirty": False}), "code revision"),
    ("manifest-index-as-bool", "manifest", lambda m: m["freezes"][0].update(index=False), "is not target"),
    ("manifest-column", "manifest", lambda m: m["freezes"][0].update(column="colY"), "is not target"),
    ("manifest-unknown-field", "manifest", lambda m: m.update(extra=1), "expected"),
    ("manifest-policy-resealed", "manifest", _reseal_policy, "'model'"),
    ("manifest-protocol-path", "manifest", lambda m: m["protocol"].update(path="evil.json"), r"evaluation_protocol\.json, not"),
    ("protocol-condition-missing", "protocol", _forget_protocol_condition, "expected"),
    ("protocol-condition-set", "protocol", lambda p: p.update(condition="high"), "carries no condition"),
    ("protocol-slots-as-bool", "protocol", lambda p: p.update(slot_budget=True), "positive integers"),
    ("protocol-candidates-as-float", "protocol", lambda p: p.update(candidates=3.0), "positive integers"),
    ("protocol-mode", "protocol", lambda p: p.update(mode="two_request"), "mode is one of"),
    ("protocol-extra-target", "protocol", _second_target, "takes exactly 1"),
    ("protocol-bad-column", "protocol", lambda p: p["targets"][0].update(column="bad column"), "simple identifier"),
    ("protocol-aggregation", "protocol", lambda p: p.update(aggregation="median"), "aggregation is one of"),
    ("protocol-frame-digest", "protocol", lambda p: p.update(eligible_frame_sha256="xyz"), "not a sha256"),
    ("protocol-aliases-digest", "protocol", lambda p: p.update(aliases_sha256="xyz"), "sha256 or null"),
    ("protocol-selector-field", "protocol", lambda p: p["selector"].update(extra=1), "expected"),
    ("protocol-draws-shared-as-one", "protocol", lambda p: p["draws"].update(shared=1), "one shared list"),
    ("protocol-draws-per-target", "protocol", _draws_per_target, "expected"),
    ("protocol-integer-draw", "protocol", _integer_draw, "canonical form"),
    ("protocol-stale-draws-digest", "protocol", _stale_draws, "match their digest"),
]


@pytest.mark.parametrize("name,target,edit,match", RESEALED, ids=[case[0] for case in RESEALED])
def test_a_resealed_edit_to_one_document_is_refused_by_the_loader_and_no_assay_is_read(name, target, edit, match, tmp_path):
    """Each edit recomputes the edited document's own digest and every reference to it, so only the intended semantic check can object."""
    directory = freeze(SINGLE, tmp_path / "audit").directory
    load_frozen_unconditioned_audit(directory)                                  # the positive control: the unedited chain loads
    {"freeze": lambda: rewrite_freeze(directory, 0, edit), "manifest": lambda: rewrite_manifest(directory, edit),
     "protocol": lambda: rewrite_protocol(directory, edit)}[target]()
    loader = ColumnLoader()
    with pytest.raises(ValueError, match=match):
        load_frozen_unconditioned_audit(directory)
    with pytest.raises(ValueError, match=match):
        report_unconditioned_requests(directory, loader)
    assert loader.columns == [] and files(directory) == FREEZE_ONLY[SINGLE]


def test_two_passes_that_disagree_in_one_resealed_score_are_refused_even_though_each_is_valid_alone(tmp_path):
    directory = freeze(NULL, tmp_path / "audit").directory
    rewrite_freeze(directory, 1, _prov(lambda p: (p["score_rows"][0].__setitem__(1, 2.5), p.update(scores_sha256=digest(p["score_rows"])))))
    with pytest.raises(ValueError, match="disagree on 'score_rows'"):
        load_frozen_unconditioned_audit(directory)


def test_one_id_cannot_name_two_sequences_across_the_two_freezes(tmp_path):
    directory = freeze(NULL, tmp_path / "audit").directory
    other = SEQS["z"].identity()
    rewrite_freeze(directory, 1, _prov(lambda p: p["booked_identities"].update(b=other)))
    with pytest.raises(ValueError, match="different VH.VL identities"):
        load_frozen_unconditioned_audit(directory)


@pytest.mark.parametrize("pair,match", [(((0, 0), (1, 0)), "the protocol says"), (((0, 0), (0, 1)), "evaluation_column = 'colY'")],
                         ids=["other-row-same-column", "same-row-other-column"])
def test_swapped_report_files_with_repaired_byte_hashes_are_refused(pair, match, tmp_path):
    frozen, audit = complete(NULL, tmp_path)
    directory = frozen.directory
    assert verify_unconditioned_audit(directory) == audit
    first, second = (directory / f"report_{i}_{j}.json" for i, j in pair)
    first_bytes, second_bytes = first.read_bytes(), second.read_bytes()
    first.write_bytes(second_bytes)
    second.write_bytes(first_bytes)
    repair_summary(directory)
    with pytest.raises(ValueError, match=match):
        verify_unconditioned_audit(directory)


@pytest.mark.parametrize("keep_digest,match", [(False, "one assay table"), (True, "disagree on column")],
                         ids=["different-table-digest", "same-digest-edited-observation"])
def test_a_report_observation_edited_with_coherent_counts_is_refused_by_the_cross_row_check(keep_digest, match, tmp_path):
    """Row 1's cell on column X is rebuilt from a forged table (b fails the requested property), so its slots, counts and denominators
    all recount. Only comparing it with row 0's cell on the SAME column can object; with the table digest copied over it is the
    observation itself that differs."""
    frozen, audit = complete(NULL, tmp_path)
    directory = frozen.directory
    original = read(directory / "report_1_0.json")
    forged = portfolio.report_frozen_bookings(directory / "frozen_1.json", {"b": (False, True), "a": (False, False)}, aggregation=None,
                                              evaluation_column="colX")
    assert portfolio.recount_report(forged)["matches"] and forged["counts"]["requested_hits"] == 0 != original["counts"]["requested_hits"]
    if keep_digest:
        forged["inputs"]["assay_table_sha256"] = original["inputs"]["assay_table_sha256"]
    write(directory / "report_1_0.json", forged)
    repair_summary(directory)
    with pytest.raises(ValueError, match=match):
        verify_unconditioned_audit(directory)


def _add_one_to_every_joint_cell(summary):
    for row in summary["joint_hits"].values():
        for column in row:
            row[column] += 1


FORGED_SUMMARIES = [
    ("delta", NULL, lambda s: s["diagonal_minus_off_diagonal"].update(requested_hits=1), r"differs in \['diagonal_minus_off_diagonal'\]"),
    ("matrix-with-the-contrast-still-zero", NULL, _add_one_to_every_joint_cell, r"differs in \['joint_hits'\]"),
    ("one-matrix-cell", NULL, lambda s: s["requested_hits"]["T2"].update(colY=5), r"differs in \['requested_hits'\]"),
    ("cell-counts", NULL, lambda s: s["reports"][0]["counts"].update(joint_hits=9), r"differs in \['reports'\]"),
    ("single-mode-grows-a-contrast", SINGLE, lambda s: s.update(diagonal_minus_off_diagonal={"requested_hits": 0, "joint_hits": 0, "distinct_joint_hits": 0}),
     r"differs in \['diagonal_minus_off_diagonal'\]"),
    ("policy-flag", NULL, lambda s: s.update(policy_conditioned=True), r"differs in \['policy_conditioned'\]"),
    ("benchmark-grade", NULL, lambda s: s.update(benchmark_grade=False), r"differs in \['benchmark_grade'\]"),
    ("scoring-mode", NULL, lambda s: s.update(scoring_mode="synthetic"), r"differs in \['scoring_mode'\]"),
    ("checkpoint", NULL, lambda s: s.update(checkpoint_sha256="ab" * 32), r"differs in \['checkpoint_sha256'\]"),
    ("condition", NULL, lambda s: s.update(condition="high"), r"differs in \['condition'\]"),
    ("manifest-pin", NULL, lambda s: s.update(manifest_sha256="0" * 64), r"differs in \['manifest_sha256'\]"),
    ("unknown-field", NULL, lambda s: s.update(extra=1), "expected"),
]


@pytest.mark.parametrize("name,mode,edit,match", FORGED_SUMMARIES, ids=[case[0] for case in FORGED_SUMMARIES])
def test_a_resealed_forged_summary_is_refused_because_the_verifier_derives_it_again(name, mode, edit, match, tmp_path):
    frozen, audit = complete(mode, tmp_path)
    summary = read(frozen.directory / "audit.json")
    edit(summary)
    write(frozen.directory / "audit.json", sealed(summary))
    with pytest.raises(ValueError, match=match):
        verify_unconditioned_audit(frozen.directory)


def test_two_within_column_errors_that_cancel_in_the_contrast_are_still_refused():
    """The public path cannot reach this (the cross-row check fires first), so the contrast helper is called directly: rows (2, 2) and
    (1, 1) give (2 - 1) + (1 - 2) = 0, so a check of the sum alone would accept both errors."""
    matrix = {"T1": {"colX": 2, "colY": 2}, "T2": {"colX": 1, "colY": 1}}
    matrices = {key: matrix for key in ua.HIT_KEYS}
    assert (matrix["T1"]["colX"] - matrix["T2"]["colX"]) + (matrix["T2"]["colY"] - matrix["T1"]["colY"]) == 0
    with pytest.raises(ValueError, match=r"differ on requested_hits in column 'colX'"):
        ua._null_contrast(matrices, ["T1", "T2"], ["colX", "colY"])
    equal = {key: {"T1": {"colX": 2, "colY": 1}, "T2": {"colX": 2, "colY": 1}} for key in ua.HIT_KEYS}
    assert ua._null_contrast(equal, ["T1", "T2"], ["colX", "colY"]) == dict.fromkeys(ua.HIT_KEYS, 0)


def test_a_valid_alternative_publication_is_told_apart_only_by_the_external_pins(tmp_path):
    """B is a complete, valid audit under A's exact protocol (a different model bias moves every score and the manifest), and C is valid
    under different rules. Self-consistency accepts both; each pin rejects the right one."""
    a_frozen, a_audit = complete(NULL, tmp_path, "a")
    b_frozen, b_audit = complete(NULL, tmp_path, "b", policy=FixturePolicy(bias=0.5))
    c_frozen, c_audit = complete(NULL, tmp_path, "c", draws=(0.1, 0.3, None, 0.95))
    assert (a_frozen.directory / "evaluation_protocol.json").read_bytes() == (b_frozen.directory / "evaluation_protocol.json").read_bytes()
    assert a_frozen.protocol_sha256 == b_frozen.protocol_sha256 != c_frozen.protocol_sha256
    assert a_frozen.manifest_sha256 != b_frozen.manifest_sha256 and a_audit["sha256"] != b_audit["sha256"]
    for frozen, audit in ((b_frozen, b_audit), (c_frozen, c_audit)):
        assert verify_unconditioned_audit(frozen.directory) == audit            # internally consistent: no pin, no objection
    assert verify_unconditioned_audit(b_frozen.directory, expected_protocol_sha256=a_frozen.protocol_sha256) == b_audit    # same rules: fine
    with pytest.raises(ValueError, match="pre-registered"):
        verify_unconditioned_audit(c_frozen.directory, expected_protocol_sha256=a_frozen.protocol_sha256)
    with pytest.raises(ValueError, match="not the expected one"):
        verify_unconditioned_audit(b_frozen.directory, expected_manifest_sha256=a_frozen.manifest_sha256)
    with pytest.raises(ValueError, match="not the expected one"):
        verify_unconditioned_audit(b_frozen.directory, expected_audit_sha256=a_audit["sha256"])
    with pytest.raises(ValueError, match="not the expected one"):
        load_frozen_unconditioned_audit(b_frozen.directory, expected_manifest_sha256=a_frozen.manifest_sha256)
    with pytest.raises(ValueError, match="pre-registered"):
        load_frozen_unconditioned_audit(c_frozen.directory, expected_protocol_sha256=a_frozen.protocol_sha256)
    # the reporter: a pinned freeze that is not the pinned one reads no assay and writes nothing
    d_frozen = freeze(NULL, tmp_path / "d", FixturePolicy(bias=0.5))
    loader = ColumnLoader()
    with pytest.raises(ValueError, match="not the expected one"):
        report_unconditioned_requests(d_frozen.directory, loader, expected_manifest_sha256=a_frozen.manifest_sha256)
    assert loader.columns == [] and files(d_frozen.directory) == FREEZE_ONLY[NULL]
    assert report_unconditioned_requests(d_frozen.directory, loader, expected_manifest_sha256=d_frozen.manifest_sha256)["sha256"] == b_audit["sha256"]


def test_a_frozen_object_pins_its_own_freeze_and_a_conflicting_pin_is_refused(tmp_path):
    frozen = freeze(NULL, tmp_path / "audit")
    loader = ColumnLoader()
    for pin, match in ((dict(expected_manifest_sha256="0" * 64), "pinned manifest digest"),
                       (dict(expected_protocol_sha256="0" * 64), "pinned protocol digest")):
        with pytest.raises(ValueError, match=match):
            report_unconditioned_requests(frozen, loader, **pin)
    assert loader.columns == [] and files(frozen.directory) == FREEZE_ONLY[NULL]
    original = (frozen.protocol_sha256, frozen.manifest_sha256)
    frozen.protocol["slot_budget"], frozen.manifest["sha256"] = 99, "0" * 64      # editing the in-memory views cannot move what it pins
    assert (frozen.protocol_sha256, frozen.manifest_sha256) == original
    audit = report_unconditioned_requests(frozen, loader, expected_protocol_sha256=original[0], expected_manifest_sha256=original[1])
    assert (audit["protocol_sha256"], audit["manifest_sha256"]) == original


def test_out_of_mode_indexed_files_are_refused_and_unrelated_files_are_left_alone(tmp_path):
    frozen, audit = complete(SINGLE, tmp_path)
    directory = frozen.directory
    (directory / "notes.txt").write_text("mine")
    assert verify_unconditioned_audit(directory) == audit                       # a file nobody indexed is nobody's business
    for stray, match in (("frozen_1.json", "indexed freeze files"), ("frozen_7.json", "indexed freeze files"),
                         ("report_0_1.json", "indexed files"), ("report_1_0.json", "indexed files")):
        (directory / stray).write_text("{}")
        with pytest.raises(ValueError, match=match):
            verify_unconditioned_audit(directory)
        (directory / stray).unlink()
    assert verify_unconditioned_audit(directory) == audit and (directory / "notes.txt").read_text() == "mine"
    # a freeze-only directory: the reporter refuses a stray report file before reading an assay; a freeze refuses a stray freeze file
    only = freeze(SINGLE, tmp_path / "only").directory
    (only / "report_0_1.json").write_text("{}")
    loader = ColumnLoader()
    with pytest.raises(ValueError, match="indexed files"):
        report_unconditioned_requests(only, loader)
    assert loader.columns == []
    policy = FixturePolicy()
    (tmp_path / "fresh").mkdir()
    (tmp_path / "fresh" / "frozen_1.json").write_bytes(FOREIGN)
    (tmp_path / "fresh" / "notes.txt").write_bytes(b"kept")
    with pytest.raises(ValueError, match="indexed freeze files"):
        freeze(SINGLE, tmp_path / "fresh", policy)
    assert policy.batches == [] and blobs(tmp_path / "fresh") == {"frozen_1.json": FOREIGN, "notes.txt": b"kept"}


# -- 6. assay custody --------------------------------------------------------------------------------------------------------------------------

def test_a_committed_evaluation_spec_must_be_handed_back_unchanged_and_none_forbids_one(tmp_path):
    frozen = freeze(NULL, tmp_path / "audit", evaluation_spec=SPEC_DOC)
    plain = freeze(SINGLE, tmp_path / "plain")
    assert frozen.protocol["evaluation_spec_sha256"] == digest(SPEC_DOC) and plain.protocol["evaluation_spec_sha256"] is None
    loader = ColumnLoader()
    changed = {**SPEC_DOC, "requested": {"column": "kd", "threshold_nM": 50.0}}
    for supplied, directory in ((None, frozen), (changed, frozen), ({"extra": 1}, frozen), (SPEC_DOC, plain)):   # missing, changed, other, unexpected
        with pytest.raises(ValueError, match="evaluation spec"):
            report_unconditioned_requests(directory, loader, evaluation_spec=supplied)
    with pytest.raises(ValueError, match="nonempty mapping"):
        report_unconditioned_requests(plain, loader, evaluation_spec={})
    assert loader.columns == [] and files(frozen.directory) == FREEZE_ONLY[NULL] and files(plain.directory) == FREEZE_ONLY[SINGLE]
    assert report_unconditioned_requests(frozen, loader, evaluation_spec=SPEC_DOC)["evaluation_spec_sha256"] == digest(SPEC_DOC)


def test_the_alias_map_is_a_committed_rule_and_a_wrong_or_missing_one_reads_no_assay(tmp_path):
    aliases = {"ext_b": "b"}
    frozen = freeze(SINGLE, tmp_path / "audit", aliases=aliases)
    assert frozen.protocol["aliases_sha256"] == digest(aliases)
    loader = ColumnLoader({"colX": {"ext_b": (True, True), "a": (False, False)}})
    for wrong in (None, {"ext_b": "a"}, {"ext_b": "b", "other": "z"}):
        with pytest.raises(ValueError, match="aliases are an evaluation rule"):
            report_unconditioned_requests(frozen, loader, aliases=wrong)
    assert loader.columns == [] and files(frozen.directory) == FREEZE_ONLY[SINGLE]
    audit = report_unconditioned_requests(frozen, loader, aliases=aliases)       # the assay row is the external name of booked candidate b
    assert (audit["requested_hits"], audit["joint_hits"], audit["distinct_joint_hits"]) == ({"T1": {"colX": 2}}, {"T1": {"colX": 2}}, {"T1": {"colX": 1}})


LOADER_FAULTS = [
    ("source-names-another-column", lambda column: ("colY", TABLES["colY"], {}), "data source says it holds"),
    ("source-is-not-text", lambda column: (b"colX", TABLES["colX"], {}), "data source says it holds"),
    ("bare-table", lambda column: TABLES[column], r"returns \(source_column, table, options\)"),
    ("base-audit-contract", lambda column: (TABLES[column], {}), r"returns \(source_column, table, options\)"),
    ("table-is-not-a-mapping", lambda column: (column, [("b", True)], {}), "must be a mapping"),
    ("unknown-option", lambda column: (column, TABLES[column], {"threshold": 3}), "per-column options"),
    ("malformed-row", lambda column: (column, {"b": ("yes", True)}, {}), "measured booleans"),
]


@pytest.mark.parametrize("name,fault,match", LOADER_FAULTS, ids=[case[0] for case in LOADER_FAULTS])
def test_a_loader_result_that_breaks_the_contract_fails_on_the_first_call_and_writes_nothing(name, fault, match, tmp_path):
    """The first case is the swapped column: Y's labelled table handed back for X. An echo of the argument could not tell."""
    frozen = freeze(NULL, tmp_path / "audit")
    calls = []

    def loader(column):
        calls.append(column)
        return fault(column)

    with pytest.raises(ValueError, match=match):
        report_unconditioned_requests(frozen, loader)
    assert calls == ["colX"] and files(frozen.directory) == FREEZE_ONLY[NULL]
    assert report_unconditioned_requests(frozen, ColumnLoader())["requested_hits"] == EXPECTED[NULL]["requested"]      # the positive control


def _conflict_tables(y_row):
    x = {"b": (True, True), "a": (False, False), "z_ext": [(True, True), (True, None)]}      # z (unbooked) after aliasing and any_pass: (T, T)
    y = {"b": (False, True), "a": (True, False)}
    if y_row is not None:
        y["z"] = y_row
    return {"colX": x, "colY": y}


@pytest.mark.parametrize("y_row,conflict", [((True, None), True), (None, False), ((True, True), False)],
                         ids=["downstream-true-against-none", "identity-absent-from-one-column", "downstream-agrees"])
def test_a_shared_downstream_conflict_on_an_unbooked_aliased_identity_fails_only_in_null_mode(y_row, conflict, tmp_path):
    """z is never booked. Under the committed alias z_ext -> z and any_pass, column X resolves z downstream to True (replicates True, None
    combine to True); column Y says None. Only comparing the WHOLE tables finds it; an identity one column does not carry is no conflict."""
    frozen = freeze(NULL, tmp_path / "audit", aggregation="any_pass", aliases={"z_ext": "z"})
    loader = ColumnLoader(_conflict_tables(y_row))
    run = lambda: report_unconditioned_requests(frozen, loader, aliases={"z_ext": "z"})          # noqa: E731
    if conflict:
        with pytest.raises(ValueError, match="downstream endpoint differs"):
            run()
        assert loader.columns == ["colX", "colY"] and files(frozen.directory) == FREEZE_ONLY[NULL]
    else:
        assert run()["requested_hits"] == EXPECTED[NULL]["requested"]


def test_a_loader_that_reuses_and_mutates_one_table_object_cannot_corrupt_the_owned_snapshots(tmp_path):
    shared = {}

    def reusing(column):
        shared.clear()
        shared.update(TABLES[column])
        return column, shared, {}

    _, reused = complete(NULL, tmp_path, "reused", loader=reusing)
    _, plain = complete(NULL, tmp_path, "plain")
    assert reused["assay_tables"] == plain["assay_tables"] and reused["requested_hits"] == EXPECTED[NULL]["requested"]
    assert reused["assay_tables"]["colX"]["sha256"] != reused["assay_tables"]["colY"]["sha256"]


# -- 7. checkpoint, rollback and separate-process verification --------------------------------------------------------------------------------

def _two_checkpoints(tmp_path):
    source, other = FixturePolicy(bias=0.25), FixturePolicy(bias=0.75)
    path, other_path = tmp_path / "model.pt", tmp_path / "other.pt"
    source.save_checkpoint(path)
    other.save_checkpoint(other_path)
    assert other_path.read_bytes() != path.read_bytes()
    return source, path, other_path


def test_the_recorded_checkpoint_digest_and_the_loaded_state_come_from_one_open_handle(tmp_path):
    """The receiver starts at bias 4.0 (compatible, observably different). While it loads, the PATH is replaced by different weights
    (bias 0.75). On POSIX the replacement succeeds, so the digest and the loaded state agree only if one handle fed both; on Windows
    the open handle blocks the replacement, and the load must have been given that handle rather than the path."""
    source, path, other_path = _two_checkpoints(tmp_path)
    original = path.read_bytes()
    receiver = FixturePolicy(bias=4.0)
    real_load = receiver.load_checkpoint

    def replace_then_load(handle):
        try:
            os.replace(other_path, path)
        except PermissionError:
            if os.name != "nt":
                raise
            assert hasattr(handle, "read") and not isinstance(handle, (str, os.PathLike))
        return real_load(handle)

    receiver.load_checkpoint = replace_then_load
    frozen = freeze(SINGLE, tmp_path / "audit", receiver, checkpoint=path)
    assert frozen.manifest["checkpoint_sha256"] == hashlib.sha256(original).hexdigest()
    assert receiver.bias == 0.25 and frozen.manifest["policy"]["state_sha256"] == source.state_sha256() == receiver.state_sha256()
    assert read(frozen.directory / "frozen_0.json")["provenance"]["score_rows"] == [["z", 2.25], ["b", 3.25], ["a", 1.25]]   # not 4.0, not 0.75
    assert read(frozen.directory / "frozen_0.json")["provenance"]["checkpoint_sha256"] == frozen.manifest["checkpoint_sha256"]


def test_the_checkpoint_path_is_opened_exactly_once(tmp_path, monkeypatch):
    _, path, _ = _two_checkpoints(tmp_path)
    opened, real_open = [], Path.open
    with monkeypatch.context() as patch:
        patch.setattr(Path, "open", lambda self, *a, **k: (opened.append(self.name), real_open(self, *a, **k))[1])
        frozen = freeze(SINGLE, tmp_path / "audit", FixturePolicy(bias=4.0), checkpoint=path)
    assert opened.count("model.pt") == 1
    assert frozen.manifest["checkpoint_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()


def _fail_when_writing(patch, name, *, collide=False):
    """Make the publisher fail at ``name``: before the create (disk full), or after somebody else created it (an exclusive-create collision)."""
    real = base_audit._Publisher.write

    def write_or_fail(self, path, document):
        if Path(path).name == name:
            if not collide:
                raise OSError("disk full")
            Path(path).write_bytes(FOREIGN)
        return real(self, path, document)

    patch.setattr(base_audit._Publisher, "write", write_or_fail)


@pytest.mark.parametrize("name", ["evaluation_protocol.json", "frozen_0.json", "frozen_1.json", "freeze_manifest.json"])
def test_a_failed_freeze_write_removes_what_this_call_made_keeps_what_was_there_and_a_retry_succeeds(name, tmp_path, monkeypatch):
    directory = tmp_path / "audit"
    directory.mkdir()
    (directory / "notes.txt").write_bytes(b"keep me")
    policy = FixturePolicy()
    with monkeypatch.context() as patch:
        _fail_when_writing(patch, name)
        with pytest.raises(OSError, match="disk full"):
            freeze(NULL, directory, policy)
    assert blobs(directory) == {"notes.txt": b"keep me"}
    assert (len(policy.batches) == 0) is (name == "evaluation_protocol.json")      # the protocol is written before the first score
    assert files(freeze(NULL, directory).directory) == sorted(["notes.txt", *FREEZE_ONLY[NULL]])


@pytest.mark.parametrize("name", ["report_0_0.json", "report_1_0.json", "report_1_1.json", "audit.json"])
def test_a_failed_report_write_keeps_the_freeze_byte_for_byte_and_a_retry_reports(name, tmp_path, monkeypatch):
    frozen = freeze(NULL, tmp_path / "audit")
    before = blobs(frozen.directory)
    with monkeypatch.context() as patch:
        _fail_when_writing(patch, name)
        with pytest.raises(OSError, match="disk full"):
            report_unconditioned_requests(frozen, ColumnLoader())
    assert blobs(frozen.directory) == before                                    # no partial cell, no audit.json, the freeze untouched
    assert files(frozen.directory) == FREEZE_ONLY[NULL]
    assert report_unconditioned_requests(frozen, ColumnLoader())["requested_hits"] == EXPECTED[NULL]["requested"]


def test_a_failed_final_verification_removes_the_reports_and_keeps_the_freeze_for_a_separate_attempt(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("final verification refused")

    frozen = freeze(NULL, tmp_path / "audit")
    before = blobs(frozen.directory)
    with monkeypatch.context() as patch:
        patch.setattr(ua, "verify_unconditioned_audit", refuse)
        with pytest.raises(ValueError, match="final verification refused"):
            report_unconditioned_requests(frozen, ColumnLoader())
    assert blobs(frozen.directory) == before
    # the same failure through the public runner leaves its committed freeze, and a separate report attempt succeeds
    directory = tmp_path / "run"
    with monkeypatch.context() as patch:
        patch.setattr(ua, "verify_unconditioned_audit", refuse)
        with pytest.raises(ValueError, match="final verification refused"):
            run_unconditioned_audit(FixturePolicy(), make_frame(), TARGETS[NULL], assay_loader=ColumnLoader(), **arguments(NULL, directory))
    assert files(directory) == FREEZE_ONLY[NULL]
    assert report_unconditioned_requests(directory, ColumnLoader())["requested_hits"] == EXPECTED[NULL]["requested"]


def test_a_freeze_whose_own_final_load_fails_leaves_no_manifest_and_nothing_else(tmp_path, monkeypatch):
    def refuse(*args, **kwargs):
        raise ValueError("final load refused")

    with monkeypatch.context() as patch:
        patch.setattr(ua, "load_frozen_unconditioned_audit", refuse)
        with pytest.raises(ValueError, match="final load refused"):
            freeze(NULL, tmp_path / "audit")
    assert files(tmp_path / "audit") == []


@pytest.mark.parametrize("phase,name", [("freeze", "frozen_1.json"), ("report", "report_0_1.json")])
def test_an_exclusive_create_collision_keeps_the_other_writers_file_and_removes_only_ours(phase, name, tmp_path, monkeypatch):
    directory = tmp_path / "audit"
    if phase == "report":
        freeze(NULL, directory)
    before = blobs(directory) if phase == "report" else {}
    with monkeypatch.context() as patch:
        _fail_when_writing(patch, name, collide=True)
        with pytest.raises(FileExistsError):
            report_unconditioned_requests(directory, ColumnLoader()) if phase == "report" else freeze(NULL, directory)
    assert blobs(directory) == {**before, name: FOREIGN}                       # ours are gone; the foreign bytes are exactly as it left them


@pytest.mark.parametrize("name", ["evaluation_protocol.json", "frozen_0.json", "frozen_1.json", "freeze_manifest.json"])
def test_an_existing_target_is_refused_before_anything_is_scored_and_its_bytes_survive(name, tmp_path):
    directory = tmp_path / "audit"
    directory.mkdir()
    (directory / name).write_bytes(FOREIGN)
    policy = FixturePolicy()
    with pytest.raises(FileExistsError):
        freeze(NULL, directory, policy)
    assert policy.batches == [] and blobs(directory) == {name: FOREIGN}
    frozen, audit = complete(NULL, tmp_path, "finished")
    with pytest.raises(FileExistsError):                                       # a finished audit is not frozen over, and not reported twice
        freeze(NULL, frozen.directory)
    loader = ColumnLoader()
    with pytest.raises(FileExistsError):
        report_unconditioned_requests(frozen, loader)
    assert loader.columns == [] and verify_unconditioned_audit(frozen.directory) == audit


_CHILD = """
import json, sys
sys.path.insert(0, sys.argv[1])
from smallAntibodyGen.eval_harness import verify_unconditioned_audit
directory, protocol, manifest, audit = sys.argv[2:6]
document = verify_unconditioned_audit(directory, expected_protocol_sha256=protocol, expected_manifest_sha256=manifest,
                                      expected_audit_sha256=audit)
refused = []
for pin in ("expected_protocol_sha256", "expected_manifest_sha256", "expected_audit_sha256"):
    try:
        verify_unconditioned_audit(directory, **{pin: "0" * 64})
    except ValueError:
        refused.append(pin)
print(json.dumps({"sha256": document["sha256"], "requested_hits": document["requested_hits"], "refused": refused}))
"""


def test_a_relocated_audit_verifies_in_a_fresh_interpreter_from_its_path_and_pins_alone(tmp_path):
    frozen, audit = complete(NULL, tmp_path)
    moved = tmp_path / "elsewhere" / "relocated"
    shutil.copytree(frozen.directory, moved)
    shutil.rmtree(frozen.directory)                                            # nothing may read the original location
    source_root = Path(ua.__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-I", "-c", _CHILD, str(source_root), str(moved), *pins(frozen, audit).values()],
                          capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    child = json.loads(done.stdout.strip().splitlines()[-1])
    assert child == {"sha256": audit["sha256"], "requested_hits": audit["requested_hits"],
                     "refused": ["expected_protocol_sha256", "expected_manifest_sha256", "expected_audit_sha256"]}


def test_resealed_booking_in_a_null_draw_slot_is_refused(tmp_path):
    """Draw index 2 is None, so slot 2 must remain empty even if the freeze and manifest are both resealed."""
    frozen = freeze(SINGLE, tmp_path / "audit")
    artifact = read(frozen.directory / "frozen_0.json")
    artifact["bookings"][2] = "a"
    write(frozen.directory / "frozen_0.json", sealed(artifact))
    manifest = read(frozen.directory / "freeze_manifest.json")
    manifest["freezes"][0]["sha256"] = read(frozen.directory / "frozen_0.json")["sha256"]
    write(frozen.directory / "freeze_manifest.json", sealed(manifest))
    with pytest.raises(ValueError, match="draw is null"):
        load_frozen_unconditioned_audit(frozen.directory)


@pytest.mark.parametrize("tamper", [
    lambda r: r["counts"].__setitem__("distinct_joint_hits", True),
    lambda r: r["counts"].__setitem__("unfilled", 1.0),
    lambda r: r["denominators"].__setitem__("distinct_joint_range", [True, True]),
], ids=["bool_count", "float_count", "bool_denominator_range"])
def test_non_integer_json_counts_in_a_cell_report_are_refused(tamper, tmp_path):
    """Python equates True == 1 and 1.0 == 1, so report verification must check exact JSON int types on counts/denominators."""
    frozen, _audit = complete(SINGLE, tmp_path)
    cell_path = frozen.directory / "report_0_0.json"
    report = read(cell_path)
    tamper(report)
    write(cell_path, report)
    # Recompute audit.json file_sha256 so only the count/denominator type check can catch it.
    audit_path = frozen.directory / "audit.json"
    summary = read(audit_path)
    summary["reports"][0]["file_sha256"] = hashlib.sha256(cell_path.read_bytes()).hexdigest()
    write(audit_path, sealed(summary))
    with pytest.raises(ValueError, match="JSON integer"):
        verify_unconditioned_audit(frozen.directory)


# -- 8. repairs from the first independent review ---------------------------------------------------------------------------------------------
#
# Every test starts from a positive control (the same directory without the fault verifies, or the same call succeeds) and edits only what
# the case names, re-sealing every digest that refers to the edit, so the one rule under test is the only thing left to object. Where a
# check is offline, ``reseal_audit`` rebuilds ``audit.json`` with the module's own derivation: the forger's last step.
#
# Boundary. The offline presence check can only use what a saved report shows. ``portfolio`` writes no list of the identities a table
# lacks (there is no ``unmatched_booked``), so a bare ``(null, null)`` is indistinguishable from an absent row and is accepted; only a
# ``joins`` entry (``merged_rows``/``ambiguous``) or a measured outcome shows that the row exists. The tests pin both sides of that line.

def reseal_audit(directory):
    """Rebuild ``audit.json`` from the report files on disk with the module's OWN derivation, so the summary agrees with every report and
    only a cross-report check can object."""
    directory = Path(directory)
    loaded = load_frozen_unconditioned_audit(directory)
    cells = [(i, j) for i in range(len(loaded.targets)) for j in range(len(loaded.targets))]
    reports = {(i, j): read(directory / f"report_{i}_{j}.json") for i, j in cells}
    shas = {(i, j): hashlib.sha256((directory / f"report_{i}_{j}.json").read_bytes()).hexdigest() for i, j in cells}
    write(directory / "audit.json", sealed(ua._summary_body(loaded, reports, shas)))


def rebuild_column(directory, column_index, table, *, aliases, aggregation):
    """Replace both reports of one column with what an honest builder writes for the SAME frozen lists from ``table`` (each recounts and the
    two rows agree), then re-derive the summary."""
    directory = Path(directory)
    for i in (0, 1):
        report = portfolio.report_frozen_bookings(directory / f"frozen_{i}.json", table, aliases=aliases, aggregation=aggregation,
                                                  evaluation_column=("colX", "colY")[column_index])
        write(directory / f"report_{i}_{column_index}.json", report)
    reseal_audit(directory)


class OptionLoader(ColumnLoader):
    """A loader whose options carry what a plain one leaves empty: raw values, their units and off-panel predictions."""

    def __call__(self, column):
        _, table, _ = super().__call__(column)
        return column, table, {"raw_values": {"b": {"kd_nM": 3.0}, "a": {"kd_nM": 40.0}}, "units": {"kd_nM": "nM"},
                               "off_panel_predictions": {"z": 0.25}}


# -- finding 1: a saved report is an exact field set, and its sections agree with its slots ----------------------------------------------------

CELL_FAULTS = [
    ("units-section-missing", lambda r: r.pop("units"), "has fields"),
    ("off-panel-section-missing", lambda r: r.pop("off_panel_predictions"), "has fields"),
    ("booked-slot-raw-missing", lambda r: r["slots"][0].pop("raw"), "has fields"),
    ("empty-slot-raw-missing", lambda r: r["slots"][2].pop("raw"), "has fields"),
    ("unknown-section", lambda r: r.update(raw_values={}), "has fields"),
    ("joins-list-missing", lambda r: r["joins"].pop("ambiguous"), "has fields"),
    ("joins-grows-a-list-portfolio-never-writes", lambda r: r["joins"].update(unmatched_booked=[]), "has fields"),
    ("off-panel-note-missing", lambda r: r["off_panel_predictions"].pop("note"), "has fields"),
    # Astra round 2: the writer defines the eleven counts, the six denominators and the literal note, so each is checkable offline.
    ("counts-grow-an-unsupported-measured-key", lambda r: r["counts"].update(measured_hits=100), "counts has fields"),
    ("denominators-grow-an-unsupported-key", lambda r: r["denominators"].update(measured_fraction="100/4"), "denominators has fields"),
    ("off-panel-note-calls-predictions-measured",
     lambda r: r["off_panel_predictions"].update(note="model predictions for unmeasured candidates; counted as experimental results"),
     "off-panel note"),
    ("unit-dropped-for-a-measured-field", lambda r: r.update(units={}), "no declared unit"),
    ("units-not-a-mapping", lambda r: r.update(units=[]), "units must map"),
    ("unit-is-a-number", lambda r: r["units"].update(kd_nM=5), "units must map"),
    ("off-panel-value-is-text", lambda r: r["off_panel_predictions"]["values"].update(z="high"), "off-panel predictions must be"),
    ("raw-is-a-list", lambda r: r["slots"][0].update(raw=[3.0]), "raw values must be an object"),
    ("raw-on-an-empty-slot", lambda r: r["slots"][2].update(raw={"kd_nM": 1.0}), "has no raw values"),
    ("one-candidate-two-raw-records", lambda r: r["slots"][1].update(raw={"kd_nM": 99.0}), "different raw values"),
    ("merged-row-no-alias-sends-there", lambda r: r["joins"].update(merged_rows=[{"identity": "b", "assay_keys": ["b", "b_ext"]}]),
     "merged row for 'b'"),
    ("ambiguous-row-that-is-not-merged",
     lambda r: r["joins"].update(ambiguous=[{"identity": "b", "assay_keys": ["b", "x"], "reason": "r"}]), "ambiguous join for 'b'"),
]


@pytest.mark.parametrize("name,edit,match", CELL_FAULTS, ids=[case[0] for case in CELL_FAULTS])
def test_a_report_with_a_missing_section_or_field_or_a_section_that_contradicts_its_slots_is_refused_offline(name, edit, match, tmp_path):
    """Reproduced by the review: a measured value whose ``units`` section was gone, a report without ``off_panel_predictions`` and a booked
    slot without ``raw`` all verified, because the recount checks counts and denominators and nothing else. ``repair_summary`` keeps the
    byte reference and the self-hash right, so only the cell's own rules can object."""
    frozen, audit = complete(SINGLE, tmp_path, loader=OptionLoader())
    directory = frozen.directory
    report = read(directory / "report_0_0.json")
    assert verify_unconditioned_audit(directory) == audit                                  # the positive control: the complete report verifies
    assert report["units"] == {"kd_nM": "nM"} and report["off_panel_predictions"]["values"] == {"z": 0.25}
    assert [slot["raw"] for slot in report["slots"]] == [{"kd_nM": 3.0}, {"kd_nM": 3.0}, None, {"kd_nM": 40.0}]
    assert set(report) == set(ua._REPORT_KEYS) and all(set(slot) == set(ua._SLOT_KEYS) for slot in report["slots"])
    edit(report)
    write(directory / "report_0_0.json", report)
    repair_summary(directory)
    with pytest.raises(ValueError, match=rf"report 0,0 .*{match}"):
        verify_unconditioned_audit(directory)


# -- finding 2: an alias may not merge ANY scored candidate, booked or not ----------------------------------------------------------------------

def reseal_aliases(directory, aliases):
    """Re-seal the protocol so it commits ``aliases`` (the writer's own build refuses such a map), and point every freeze at it."""
    protocol = rewrite_protocol(directory, lambda p: p.update(aliases_sha256=digest(aliases)))
    for index in range(len(read(Path(directory) / "freeze_manifest.json")["freezes"])):
        rewrite_freeze(directory, index, _prov(lambda p: p.update(evaluation_protocol_sha256=protocol["sha256"])))


def test_an_alias_that_merges_an_unbooked_scored_candidate_into_a_booked_one_is_refused_before_any_assay_and_on_verification(tmp_path, monkeypatch):
    """z is scored and NEVER booked (the list is [b, b, None, a]); ``z -> b`` would credit b with z's assay row. The booked ids alone
    (a, b) do not collide, so only the whole scored frame can see it."""
    merge = {"z": "b"}
    with pytest.raises(ValueError, match="would merge"):
        build(aliases=merge)                                                              # the writer refuses it: it holds the whole frame
    directory = freeze(SINGLE, tmp_path / "audit").directory
    reseal_aliases(directory, merge)
    load_frozen_unconditioned_audit(directory)                                            # the re-sealed chain is a valid chain
    loader = ColumnLoader()
    with pytest.raises(ValueError, match="would merge"):
        report_unconditioned_requests(directory, loader, aliases=merge)
    assert loader.columns == [] and files(directory) == FREEZE_ONLY[SINGLE]               # refused before any assay access, nothing written
    # What a reader that knew only the booked ids would have published (its check removed) is a complete, self-consistent audit...
    with monkeypatch.context() as patch:
        patch.setattr(ua, "_require_distinct_names", lambda ids, aliases: None)
        forged = report_unconditioned_requests(directory, ColumnLoader(), aliases=merge)
    assert files(directory) == COMPLETE[SINGLE] and forged["requested_hits"] == EXPECTED[SINGLE]["requested"]
    # ...and the real verifier refuses it from the files alone.
    with pytest.raises(ValueError, match="would merge"):
        verify_unconditioned_audit(directory)


# -- finding 3: observable contradictions between the saved reports ---------------------------------------------------------------------------

Y_TABLES = [
    # (id, the colY table the forged reports are built from, whether the offline verifier must accept it). X says b is (True, True).
    ("row-absent", {"a": (True, False)}, True),
    ("row-of-unknowns-the-report-does-not-show", {"b": (None, None), "a": (True, False)}, True),
    ("merged-rows-agree-with-x", {"b": (False, True), "b_ext": (False, True), "a": (True, False)}, True),
    ("merged-rows-all-unknown", {"b": (None, None), "b_ext": (None, None), "a": (True, False)}, False),
    ("merged-rows-disagree-and-aggregate-to-unknown", {"b": (None, None), "b_ext": (True, None), "a": (True, False)}, False),
]


@pytest.mark.parametrize("name,y_table,accepted", Y_TABLES, ids=[case[0] for case in Y_TABLES])
def test_an_unknown_downstream_verdict_for_a_row_the_saved_report_shows_exists_contradicts_a_measured_one_in_the_other_column(name, y_table, accepted, tmp_path):
    """Reproduced by the review: X has downstream True for b and Y has (null, null) with two assay rows merged into b. The writer refuses
    those tables (``downstream_conflicts``); the offline check accepted the saved reports. Column Y's two reports are rebuilt alike from
    ``y_table``, so every recount, every within-column comparison and the re-derived summary agree. The two accepted rows are the line the
    check cannot cross: an ABSENT row and a bare row of unknowns look the same in a saved report."""
    aliases = {"b_ext": "b"}
    frozen, audit = complete(NULL, tmp_path, aggregation="all_pass", aliases=aliases)
    directory = frozen.directory
    assert verify_unconditioned_audit(directory) == audit                                  # the positive control
    rebuild_column(directory, 1, y_table, aliases=aliases, aggregation="all_pass")
    if accepted:
        assert verify_unconditioned_audit(directory)["requested_hits"] == EXPECTED[NULL]["requested"]
    else:
        report = read(directory / "report_0_1.json")
        assert [(s["requested"], s["downstream"]) for s in report["slots"][:2]] == [(None, None)] * 2 and report["joins"]["merged_rows"]
        with pytest.raises(ValueError, match="shared downstream verdict"):
            verify_unconditioned_audit(directory)


def test_two_columns_that_claim_one_assay_table_digest_cannot_report_different_outcomes(tmp_path):
    """Reproduced by the review: two columns claim the SAME ``assay_table_sha256`` and book the same list, and report 2 versus 1 requested
    hits. Their downstream verdicts agree (b True, a False in both), so no downstream check can object; one table decides one outcome."""
    same = {"b": (True, True), "a": (False, False)}
    _, shared = complete(NULL, tmp_path, "shared", loader=ColumnLoader({"colX": same, "colY": same}))
    assert shared["assay_tables"]["colX"] == shared["assay_tables"]["colY"]               # control: one table under two columns is legitimate
    assert shared["requested_hits"]["T1"] == {"colX": 2, "colY": 2} == shared["requested_hits"]["T2"]
    assert verify_unconditioned_audit(tmp_path / "shared") == shared

    frozen, audit = complete(NULL, tmp_path, "claimed")
    directory = frozen.directory
    assert audit["requested_hits"]["T1"] == {"colX": 2, "colY": 1}
    assert audit["assay_tables"]["colX"] != audit["assay_tables"]["colY"] and verify_unconditioned_audit(directory) == audit
    x_digest = read(directory / "report_0_0.json")["inputs"]["assay_table_sha256"]
    for i in (0, 1):                                                                       # both Y rows alike, so ``_check_columns`` agrees
        report = read(directory / f"report_{i}_1.json")
        report["inputs"]["assay_table_sha256"] = x_digest
        write(directory / f"report_{i}_1.json", report)
    reseal_audit(directory)
    forged = read(directory / "audit.json")
    assert forged["assay_tables"]["colX"] == forged["assay_tables"]["colY"]               # the summary now agrees with the claim
    with pytest.raises(ValueError, match="claim one assay table"):
        verify_unconditioned_audit(directory)


# -- finding 4: the whole destination is checked before anything is scored; names are compared without regard to case ----------------------------

DIRTY_DESTINATIONS = [
    ("report-cell-this-audit-does-not-have", SINGLE, "report_0_1.json", ValueError, "indexed files"),
    ("same-in-another-case", SINGLE, "REPORT_0_1.JSON", ValueError, "indexed files"),
    ("audit-summary", SINGLE, "audit.json", FileExistsError, "already exists"),
    ("audit-summary-in-another-case", SINGLE, "AUDIT.JSON", FileExistsError, "already exists"),
    ("a-freeze-this-audit-does-not-have-in-another-case", SINGLE, "FROZEN_1.JSON", ValueError, "indexed files"),
    ("the-freeze-it-does-have-in-another-case", SINGLE, "FROZEN_0.JSON", FileExistsError, "already exists"),
    ("its-own-report-cell", NULL, "report_1_0.json", FileExistsError, "already exists"),
    ("its-own-report-cell-in-another-case", NULL, "REPORT_1_0.JSON", FileExistsError, "already exists"),
]


@pytest.mark.parametrize("name,mode,existing,error,match", DIRTY_DESTINATIONS, ids=[case[0] for case in DIRTY_DESTINATIONS])
def test_the_runner_refuses_a_dirty_destination_before_any_scorer_call_and_leaves_no_freeze_behind(name, mode, existing, error, match, tmp_path):
    """Reproduced by the review: with ``report_0_1.json`` already there, the runner spent a scorer call and committed a manifest, then
    refused. Now no model is touched, no loader is called, no protocol or manifest is written, and the foreign bytes are exactly as they were."""
    run_unconditioned_audit(FixturePolicy(), make_frame(), TARGETS[mode], assay_loader=ColumnLoader(), **arguments(mode, tmp_path / "clean"))
    directory = tmp_path / "audit"
    directory.mkdir()
    (directory / existing).write_bytes(FOREIGN)
    policy, loader = FixturePolicy(), ColumnLoader()
    with pytest.raises(error, match=match):
        run_unconditioned_audit(policy, make_frame(), TARGETS[mode], assay_loader=loader, **arguments(mode, directory))
    assert policy.batches == [] and loader.columns == []
    assert blobs(directory) == {existing: FOREIGN}                                          # no evaluation_protocol.json, no manifest, no freeze


@pytest.mark.parametrize("stray", ["FROZEN_1.JSON", "Frozen_7.Json"])
def test_an_indexed_freeze_file_in_another_case_is_refused_by_load_verify_and_freeze(stray, tmp_path):
    frozen, audit = complete(SINGLE, tmp_path)
    directory = frozen.directory
    (directory / stray).write_text("{}")
    for call in (lambda: load_frozen_unconditioned_audit(directory), lambda: verify_unconditioned_audit(directory)):
        with pytest.raises(ValueError, match="indexed freeze files"):
            call()
    (directory / stray).unlink()
    assert verify_unconditioned_audit(directory) == audit                                  # the control: without it the audit verifies
    fresh, policy = tmp_path / "fresh", FixturePolicy()
    fresh.mkdir()
    (fresh / stray).write_bytes(FOREIGN)
    with pytest.raises(ValueError, match="indexed freeze files"):
        freeze(SINGLE, fresh, policy)
    assert policy.batches == [] and blobs(fresh) == {stray: FOREIGN}


def test_an_indexed_report_file_in_another_case_is_refused_by_verify_and_by_the_reporter(tmp_path):
    frozen, audit = complete(SINGLE, tmp_path)
    directory = frozen.directory
    (directory / "REPORT_0_1.JSON").write_text("{}")
    with pytest.raises(ValueError, match="indexed files"):
        verify_unconditioned_audit(directory)
    (directory / "REPORT_0_1.JSON").unlink()
    assert verify_unconditioned_audit(directory) == audit
    only = freeze(SINGLE, tmp_path / "only").directory
    (only / "REPORT_0_1.JSON").write_text("{}")
    loader = ColumnLoader()
    with pytest.raises(ValueError, match="indexed files"):
        report_unconditioned_requests(only, loader)
    assert loader.columns == [] and blobs(only)["REPORT_0_1.JSON"] == b"{}"


def test_a_freeze_file_renamed_to_another_case_is_refused_on_load(tmp_path):
    """Only the exact canonical spelling is this audit's own: ``FROZEN_0.JSON`` is the same file as ``frozen_0.json`` on a case-insensitive
    volume, where a reader cannot tell which one it opened."""
    directory = freeze(SINGLE, tmp_path / "audit").directory
    load_frozen_unconditioned_audit(directory)                                            # the control
    (directory / "frozen_0.json").rename(directory / "FROZEN_0.JSON")
    assert "FROZEN_0.JSON" in files(directory)
    with pytest.raises(ValueError, match="indexed freeze files"):
        load_frozen_unconditioned_audit(directory)


# -- finding 5: the model-state digest is a digest ----------------------------------------------------------------------------------------------

class StatePolicy(FixturePolicy):
    """A fixture policy that reports whatever text it is given as its state digest."""

    def __init__(self, state, **kwargs):
        super().__init__(**kwargs)
        self.state = state

    def state_sha256(self):
        return self.state


BAD_STATES = ["bad", "A" * 64, "0" * 63, "0" * 65, "", 7, None]


def reseal_state(directory, state):
    """Write ``state`` as the model's state digest in the manifest AND in every freeze's provenance, re-sealing both: a chain that is
    consistent in every way except that its 'digest' may not be one."""
    for index in range(len(read(Path(directory) / "freeze_manifest.json")["freezes"])):
        rewrite_freeze(directory, index, _prov(lambda p: p["model"].update(state_sha256=state)))
    rewrite_manifest(directory, lambda m: (m["policy"].update(state_sha256=state), m.update(policy_identity_sha256=digest(m["policy"]))))


@pytest.mark.parametrize("state", BAD_STATES, ids=[repr(state) for state in BAD_STATES])
def test_a_state_digest_that_is_not_64_lowercase_hex_fails_freeze_load_and_verification(state, tmp_path):
    good = "1" * 64
    freeze(SINGLE, tmp_path / "control", StatePolicy(good))                               # a 64-hex state freezes
    policy = StatePolicy(state)
    with pytest.raises(ValueError, match="state_sha256"):
        freeze(SINGLE, tmp_path / "fault", policy)
    assert policy.batches == [] and files(tmp_path / "fault") == []                        # before any score, and nothing created
    # a resealed chain that carries the bad text everywhere the identity is bound
    freeze_only = freeze(SINGLE, tmp_path / "frozen").directory
    reseal_state(freeze_only, good)
    assert load_frozen_unconditioned_audit(freeze_only).manifest["policy"]["state_sha256"] == good      # the reseal itself is sound
    reseal_state(freeze_only, state)
    with pytest.raises(ValueError, match="state_sha256"):
        load_frozen_unconditioned_audit(freeze_only)
    loader = ColumnLoader()
    with pytest.raises(ValueError, match="state_sha256"):
        report_unconditioned_requests(freeze_only, loader)
    assert loader.columns == []
    complete_dir = complete(SINGLE, tmp_path, "complete")[0].directory
    reseal_state(complete_dir, state)
    with pytest.raises(ValueError, match="state_sha256"):
        verify_unconditioned_audit(complete_dir)


# -- finding 6: targets are any ordered sequence ------------------------------------------------------------------------------------------------

def test_targets_may_be_any_ordered_sequence_and_a_set_a_generator_a_mapping_or_text_may_not(tmp_path):
    for mode in (SINGLE, NULL):
        for wrapper in (list, tuple, collections.UserList):
            assert build(mode=mode, targets=wrapper(TARGETS[mode])).sha256 == build(mode=mode).sha256
    frozen = freeze(SINGLE, tmp_path / "audit", targets=collections.UserList([T1]))
    assert frozen.targets == ("T1",) and frozen.protocol_sha256 == build(mode=SINGLE).sha256
    assert report_unconditioned_requests(frozen, ColumnLoader())["requested_hits"] == EXPECTED[SINGLE]["requested"]
    for bad in ({T1}, (target for target in [T1]), "T1", b"T1", bytearray(b"T1"), {"T1": T1}, T1):
        with pytest.raises(ValueError, match="ordered sequence"):
            build(targets=bad)
    with pytest.raises(ValueError, match="takes exactly 1"):
        build(targets=collections.UserList([T1, T2]))                                     # an accepted kind of sequence is still counted


# -- the §4 integration gap: report AND verify a relocated freeze in a fresh interpreter ----------------------------------------------------------

_CHILD_REPORT = """
import json, os, sys
sys.path.insert(0, sys.argv[1])
from smallAntibodyGen.eval_harness import report_unconditioned_requests, verify_unconditioned_audit
directory, protocol, manifest, tables_path = sys.argv[2:6]
opens = []                                              # one entry per time the assay file is opened: it is opened ONLY inside the loader

def loader(column):
    opens.append(column)
    with open(tables_path, encoding="utf-8") as handle:
        return column, json.load(handle)[column], {}

try:                                                    # a wrong pin is refused before the loader is asked for any column
    report_unconditioned_requests(directory, loader, expected_protocol_sha256="0" * 64)
    refused = False
except ValueError:
    refused = True
opens_on_wrong_pin = list(opens)
audit = report_unconditioned_requests(directory, loader, expected_protocol_sha256=protocol, expected_manifest_sha256=manifest)
verified = verify_unconditioned_audit(directory, expected_protocol_sha256=protocol, expected_manifest_sha256=manifest,
                                      expected_audit_sha256=audit["sha256"])
print(json.dumps({"audit": audit["sha256"], "verified": verified["sha256"], "opens": opens, "requested_hits": audit["requested_hits"],
                  "refused_on_wrong_pin": refused, "opens_on_wrong_pin": opens_on_wrong_pin, "files": sorted(os.listdir(directory))}))
"""


def test_a_relocated_freeze_is_reported_and_verified_in_a_fresh_interpreter_from_its_path_pins_and_assay_inputs_alone(tmp_path):
    """The freeze is made here and moved (the original deleted); the child process, started with ``-I`` and given only the path, the two
    pins and the assay tables, REPORTS it (writing the cells and ``audit.json``) and then verifies it. The expected audit digest is
    independent of the child: the same audit made entirely in this process, in another directory. The child opens and parses the assay file
    only INSIDE its loader, so a refusal on a wrong pin is shown to have opened it zero times (``opens_on_wrong_pin == []``)."""
    reference = complete(NULL, tmp_path, "reference")[1]
    frozen = freeze(NULL, tmp_path / "frozen")
    moved = tmp_path / "elsewhere" / "relocated"
    shutil.copytree(frozen.directory, moved)
    shutil.rmtree(frozen.directory)                                                        # nothing may read the original location
    assert not frozen.directory.exists() and files(moved) == FREEZE_ONLY[NULL]
    tables_path = tmp_path / "tables.json"
    tables_path.write_text(json.dumps(TABLES), encoding="utf-8")
    source_root = Path(ua.__file__).resolve().parents[2]
    done = subprocess.run([sys.executable, "-I", "-c", _CHILD_REPORT, str(source_root), str(moved), frozen.protocol_sha256,
                           frozen.manifest_sha256, str(tables_path)], capture_output=True, text=True, timeout=600)
    assert done.returncode == 0, done.stderr
    child = json.loads(done.stdout.strip().splitlines()[-1])
    assert child == {"audit": reference["sha256"], "verified": reference["sha256"], "opens": ["colX", "colY"],
                     "requested_hits": EXPECTED[NULL]["requested"], "refused_on_wrong_pin": True, "opens_on_wrong_pin": [],
                     "files": COMPLETE[NULL]}
    assert verify_unconditioned_audit(moved, **pins(frozen, reference)) == reference         # and this process agrees with what the child wrote


# -- Astra round 2: replicate rule, shared-table joins, the writer's exact sections, and exact file-name case -----------------------------------
#
# Every case starts from a positive control (the same directory without the fault verifies) and reseals every digest that refers to the edit
# (``repair_summary`` / ``reseal_audit``), so the one rule under test is the only thing left to object. The refusals are offline: no assay
# table is read by ``verify_unconditioned_audit``.

def test_the_denominator_keys_and_the_off_panel_note_are_the_ones_the_real_writer_emits():
    """The module restates the writer's six denominators and literal note because ``portfolio`` is not edited here. The expected values are
    taken from the REAL ``portfolio_report`` (populated and empty), so a drifted constant fails here and not silently in production."""
    populated = portfolio.portfolio_report("r", ["b", None], {"b": (True, True)}, off_panel_predictions={"z": 0.5}, evaluation_column="c")
    empty = portfolio.portfolio_report("r", [None], {})
    for report in (populated, empty):
        assert set(report["denominators"]) == set(ua._DENOMINATOR_KEYS) and len(ua._DENOMINATOR_KEYS) == 6
        assert set(report["counts"]) == set(portfolio.COUNT_KEYS)
        assert set(report["off_panel_predictions"]) == {"values", "note"} == set(ua._OFF_PANEL_KEYS)
        assert report["off_panel_predictions"]["note"] == ua._OFF_PANEL_NOTE
    assert empty["off_panel_predictions"]["values"] == {} and populated["off_panel_predictions"]["values"] == {"z": 0.5}


@pytest.mark.parametrize("aggregation,accepted", [("all_pass", True), (None, False)], ids=["rule-committed", "no-rule-committed"])
def test_a_merged_row_is_refused_offline_when_the_protocol_commits_no_aggregation_rule(aggregation, accepted, tmp_path):
    """Reproduced by the review: a single-request report verified with two assay keys merged into ``b`` and ``aggregation = null``, yet
    ``portfolio`` refuses several measurements of one identity without a rule, so its writer cannot have produced it. The alias map the
    protocol commits DOES send both keys to ``b`` (so the structural merged-row rules are met) and the same resealed edit verifies when a
    rule is committed: the missing rule is the only thing that objects."""
    aliases, merged = {"b_ext": "b"}, [{"identity": "b", "assay_keys": ["b", "b_ext"]}]
    frozen, audit = complete(SINGLE, tmp_path, aggregation=aggregation, aliases=aliases)
    directory = frozen.directory
    assert verify_unconditioned_audit(directory) == audit                                  # the positive control: the honest report verifies
    report = read(directory / "report_0_0.json")
    assert report["aggregation"] == aggregation and report["joins"] == {"aliases_applied": aliases, "merged_rows": [], "ambiguous": []}
    report["joins"]["merged_rows"] = merged
    write(directory / "report_0_0.json", report)
    repair_summary(directory)
    if accepted:
        assert verify_unconditioned_audit(directory)["requested_hits"] == EXPECTED[SINGLE]["requested"]
    else:
        with pytest.raises(ValueError, match=r"report 0,0 .*no aggregation rule"):
            verify_unconditioned_audit(directory)


SHARED_JOIN_FAULTS = [
    # (id, the ONE table both columns claim, the join section the forger empties in column Y's two reports)
    ("merge-dropped", {"b": (True, True), "b_ext": (True, True), "a": (False, False)}, "merged_rows"),
    ("ambiguity-dropped", {"b": (True, True), "b_ext": (False, True), "a": (False, False)}, "ambiguous"),
]


@pytest.mark.parametrize("name,table,section", SHARED_JOIN_FAULTS, ids=[case[0] for case in SHARED_JOIN_FAULTS])
def test_two_columns_that_claim_one_assay_table_cannot_disagree_about_which_rows_merged_or_were_ambiguous(name, table, section, tmp_path):
    """Reproduced by the review: with one table digest, one booked list, one alias map and one rule, column X reported a merge and column Y
    none, and verification passed because only outcomes, counts and denominators were compared. Both of Y's reports are edited alike (so the
    within-column comparison agrees) and the summary is re-derived, so only the cross-column comparison of the joins can object."""
    aliases = {"b_ext": "b"}
    frozen, audit = complete(NULL, tmp_path, aggregation="all_pass", aliases=aliases, loader=ColumnLoader({"colX": table, "colY": table}))
    directory = frozen.directory
    assert audit["assay_tables"]["colX"] == audit["assay_tables"]["colY"]
    assert verify_unconditioned_audit(directory) == audit                                  # the positive control: both columns list the same joins
    for i in (0, 1):
        honest = read(directory / f"report_{i}_1.json")["joins"][section]
        assert honest and honest == read(directory / f"report_{i}_0.json")["joins"][section]       # present, and the same, in both columns
    for i in (0, 1):
        report = read(directory / f"report_{i}_1.json")
        report["joins"][section] = []
        write(directory / f"report_{i}_1.json", report)
    reseal_audit(directory)
    assert read(directory / "audit.json")["assay_tables"]["colX"] == read(directory / "audit.json")["assay_tables"]["colY"]
    with pytest.raises(ValueError, match="claim one assay table"):
        verify_unconditioned_audit(directory)


def test_the_same_joins_listed_in_another_order_are_one_set_of_joins_not_a_disagreement(tmp_path):
    """The positive control of the comparison above. Two honest loaders return ONE table in opposite iteration orders: the table digest is
    order-free, but each report lists its merged rows in its own loader's order (and each row's assay keys in that order too). Those are
    two spellings of the same joins, so a comparison of the raw lists would refuse a legitimate audit."""
    aliases = {"b_ext": "b", "a_ext": "a"}
    forward = {"b": (True, True), "b_ext": (True, True), "a": (False, False), "a_ext": (False, False)}
    backward = dict(reversed(list(forward.items())))
    assert backward == forward and list(backward) != list(forward)
    frozen, audit = complete(NULL, tmp_path, aggregation="all_pass", aliases=aliases,
                             loader=ColumnLoader({"colX": forward, "colY": backward}))
    x, y = (read(frozen.directory / f"report_0_{j}.json") for j in (0, 1))
    assert x["inputs"]["assay_table_sha256"] == y["inputs"]["assay_table_sha256"]
    assert len(x["joins"]["merged_rows"]) == 2 == len(y["joins"]["merged_rows"])
    assert x["joins"]["merged_rows"] != y["joins"]["merged_rows"]                          # as saved they differ in row order and in key order

    def one_set(rows):                                                                     # ...yet they are one set of joins
        return sorted(json.dumps({**row, "assay_keys": sorted(row["assay_keys"])}, sort_keys=True) for row in rows)

    assert one_set(x["joins"]["merged_rows"]) == one_set(y["joins"]["merged_rows"])
    assert verify_unconditioned_audit(frozen.directory) == audit


EXACT_NAME_CASES = [
    ("protocol", "evaluation_protocol.json", "EVALUATION_PROTOCOL.JSON", True),
    ("manifest", "freeze_manifest.json", "FREEZE_MANIFEST.JSON", True),
    ("audit-summary", "audit.json", "AUDIT.JSON", False),
]


@pytest.mark.parametrize("name,canonical,other,load_reads_it", EXACT_NAME_CASES, ids=[case[0] for case in EXACT_NAME_CASES])
def test_a_fixed_file_name_in_another_case_is_refused_even_where_the_file_system_would_open_it(name, canonical, other, load_reads_it, tmp_path):
    """Reproduced by the review: with case-insensitive lookup a completed audit verified under all three pins after its protocol, manifest
    and summary were renamed in upper case, yet those files are missing under their expected names on a case-sensitive volume. The listing,
    not ``is_file``, decides. The rename is checked to have taken effect (the premise), and renaming back restores the control."""
    frozen, audit = complete(SINGLE, tmp_path)
    directory, pin = frozen.directory, pins(frozen, audit)
    assert verify_unconditioned_audit(directory, **pin) == audit                          # the positive control
    (directory / canonical).rename(directory / other)
    assert other in files(directory) and canonical not in files(directory)
    calls = [lambda: verify_unconditioned_audit(directory, **pin)]
    if load_reads_it:                                                                      # the loader never reads ``audit.json``
        calls.append(lambda: load_frozen_unconditioned_audit(directory))
    for call in calls:
        with pytest.raises(ValueError, match="another spelling") as caught:
            call()
        assert canonical in str(caught.value) and other in str(caught.value)
    (directory / other).rename(directory / canonical)
    assert verify_unconditioned_audit(directory, **pin) == audit                          # renamed back: the same audit verifies again


@pytest.mark.parametrize("canonical,other", [("frozen_0.json", "FROZEN_0.JSON"), ("report_0_0.json", "REPORT_0_0.JSON")])
def test_an_indexed_file_in_another_case_is_also_refused_by_the_exact_name_check_alone(canonical, other, tmp_path, monkeypatch):
    """The indexed-file scan already refuses these names first (``test_a_freeze_file_renamed_to_another_case_is_refused_on_load``). With the
    scan removed, the exact-name check is what stands between a case-insensitive open and the file, so it is pinned on its own."""
    frozen, audit = complete(SINGLE, tmp_path)
    directory = frozen.directory
    (directory / canonical).rename(directory / other)
    with pytest.raises(ValueError, match="indexed"):                                       # the scan, as shipped, objects first
        verify_unconditioned_audit(directory)
    with monkeypatch.context() as patch:                                                   # scoped: the autouse code-revision patch stays
        patch.setattr(ua, "_stray_indexed", lambda *args, **kwargs: [])
        with pytest.raises(ValueError, match="another spelling") as caught:
            verify_unconditioned_audit(directory)
    assert canonical in str(caught.value) and other in str(caught.value)
    (directory / other).rename(directory / canonical)
    assert verify_unconditioned_audit(directory, **pins(frozen, audit)) == audit
