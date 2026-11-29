"""Tests for the order-averaged evidence estimator (ported from the mirror).

The two properties worth protecting are:

1. the batched ``K``-orders-at-once implementation equals the naive sequential
   loop bit-for-bit, and
2. the logits are read while the position is still masked -- a reveal-first bug
   would look like a spectacularly good model.
"""
from __future__ import annotations

import dataclasses
import json
import math
import types

import pytest
import torch

from smallAntibodyGen.data.MLMCollator import OASRecord
from smallAntibodyGen.infill import evidence as ev
from smallAntibodyGen.infill.hcdr3 import FixedLengthHCDR3Infiller, HCDR3Span
from smallAntibodyGen.models.mlm import AntibodyAntigenCrossAttention, MLMConfig

ANTIGEN = "MKTIIALSYIFCLVFADYKDDDDKAMDIGINSDPYQ"


def _record(tokenizer, heavy_seq: str, heavy_cdr3: str) -> OASRecord:
    start = heavy_seq.index(heavy_cdr3)
    return OASRecord(
        sequence=heavy_seq,
        token_ids=tokenizer.encode_sequence(heavy_seq, locus="IGH", max_length=192),
        locus="IGH",
        chain_group="heavy",
        split="val",
        length=len(heavy_seq),
        token_length=len(heavy_seq) + 3,
        cdr3_start_aa=start,
        cdr3_end_aa=start + len(heavy_cdr3),
        cdr3_aa=heavy_cdr3,
        sequence_heavy=heavy_seq,
        heavy_locus="IGH",
        sequence_antigen=ANTIGEN,
        record_id="r0",
        is_strong_binder=True,
    )


def _infiller(tokenizer) -> FixedLengthHCDR3Infiller:
    torch.manual_seed(17)
    model = AntibodyAntigenCrossAttention(
        MLMConfig(
            vocab_size=tokenizer.vocab_size,
            pad_token_id=tokenizer.pad_id,
            max_length=192,
            d_model=32,
            n_heads=4,
            n_layers=1,
            d_ff=64,
            dropout=0.0,
        )
    )
    model.eval()
    return FixedLengthHCDR3Infiller(model, tokenizer, max_length=192, device="cpu")


# --------------------------------------------------------------- pure stats


def test_summarize_orders_is_hand_verified():
    summary = ev.summarize_orders([1.0, 3.0, 5.0, 7.0])
    assert summary.mean == pytest.approx(4.0)
    # sample sd (ddof=1) of [1,3,5,7] is sqrt(20/3); se = sd/sqrt(4)
    assert summary.se == pytest.approx(math.sqrt(20.0 / 3.0) / 2.0)
    assert summary.half1_mean == pytest.approx(2.0)
    assert summary.half2_mean == pytest.approx(6.0)
    assert summary.half_delta == pytest.approx(4.0)


def test_single_order_reports_nan_not_zero():
    """A single order cannot self-check; reporting 0.0 would read as
    "measured, no error"."""
    summary = ev.summarize_orders([2.5])
    assert summary.mean == pytest.approx(2.5)
    assert math.isnan(summary.se)
    assert math.isnan(summary.half_delta)
    assert summary.half_within_2se is False


def test_summarize_orders_rejects_empty():
    with pytest.raises(ValueError):
        ev.summarize_orders([])


def test_sample_orders_is_deterministic_and_permutes():
    a = ev.sample_orders(6, 4, seed=11)
    b = ev.sample_orders(6, 4, seed=11)
    c = ev.sample_orders(6, 4, seed=12)
    assert a == b
    assert a != c
    for order in a:
        assert sorted(order) == list(range(6))
    assert ev.sample_orders(1, 3, seed=1) == [[0], [0], [0]]


def test_sample_orders_requires_a_seed_source():
    with pytest.raises(ValueError, match="deterministic"):
        ev.sample_orders(4, 2)


# ------------------------------------------------------------- the estimator


def test_batched_orders_equal_the_sequential_loop(tokenizer, heavy_seq, heavy_cdr3):
    """The whole speed argument is that K orders can advance as one batch. If the
    batched result ever differed from the sequential one, E-hat would be a
    different quantity from the one documented."""
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    candidate = heavy_cdr3
    orders = ev.sample_orders(len(candidate), 5, seed=3)

    batched = ev.path_step_logprobs(infiller, record, candidate, orders)
    sequential = torch.cat(
        [ev.path_step_logprobs(infiller, record, candidate, [order]) for order in orders]
    )
    assert torch.equal(batched, sequential)


def test_teacher_forcing_reads_logits_while_still_masked(
    tokenizer, heavy_seq, heavy_cdr3
):
    """Independent reconstruction of step 0 under left-to-right order: the model
    must be scored on the fully-masked state, not on a state where the position
    has already been revealed."""
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    candidate = heavy_cdr3
    order = list(range(len(candidate)))

    step = ev.path_step_logprobs(infiller, record, candidate, [order])

    span = HCDR3Span.from_record(record)
    base_ids, base_attn, mask_positions, _, _ = (
        infiller._encode_antibody_with_masked_hcdr3(
            record, span, proposed_length=len(candidate)
        )
    )
    antigen_ids, antigen_attn = infiller._encode_antigen(record)
    with torch.no_grad():
        logits, _ = infiller.model(
            antibody_input_ids=base_ids,
            antibody_attention_mask=base_attn,
            antigen_input_ids=antigen_ids,
            antigen_attention_mask=antigen_attn,
        )
    canonical = torch.tensor(infiller.canonical_token_ids)
    row = torch.log_softmax(logits[0, mask_positions[0]][canonical], dim=-1)
    residues = [infiller.tokenizer.id_to_token[t] for t in infiller.canonical_token_ids]
    expected = float(row[residues.index(candidate[0])])
    assert float(step[0, 0]) == pytest.approx(expected, abs=1e-6)


def test_evidence_is_order_invariant_in_expectation(tokenizer, heavy_seq, heavy_cdr3):
    """Two independent draws of many orders should agree within a few standard
    errors -- the property single-path scores lack."""
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    a = ev.estimate_evidence(infiller, record, heavy_cdr3, num_orders=16, seed=1)
    b = ev.estimate_evidence(infiller, record, heavy_cdr3, num_orders=16, seed=2)
    combined_se = math.hypot(a.evidence_se, b.evidence_se)
    assert abs(a.evidence - b.evidence) <= 4.0 * combined_se


def test_evidence_is_reproducible_from_a_seed(tokenizer, heavy_seq, heavy_cdr3):
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    a = ev.estimate_evidence(infiller, record, heavy_cdr3, num_orders=4, seed=9)
    b = ev.estimate_evidence(infiller, record, heavy_cdr3, num_orders=4, seed=9)
    assert a == b


def test_orders_must_be_permutations(tokenizer, heavy_seq, heavy_cdr3):
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    with pytest.raises(ValueError, match="permutation"):
        ev.path_step_logprobs(infiller, record, heavy_cdr3, [[0, 0, 1]])
    with pytest.raises(ValueError, match="non-empty"):
        ev.path_step_logprobs(infiller, record, heavy_cdr3, [])


def test_non_canonical_residue_fails_loud(tokenizer, heavy_seq, heavy_cdr3):
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    bad = "X" * len(heavy_cdr3)
    with pytest.raises(ValueError, match="not one of the canonical"):
        ev.estimate_evidence(infiller, record, bad, num_orders=2, seed=0)


def test_identical_candidates_get_identical_evidence(tokenizer, heavy_seq, heavy_cdr3):
    """Seeded by CONTENT, not by list position: two identical candidates must tie
    exactly, or Monte-Carlo noise leaks into the rankings a comparison reports."""
    infiller = _infiller(tokenizer)
    record = _record(tokenizer, heavy_seq, heavy_cdr3)
    a = ev.estimate_evidence(infiller, record, heavy_cdr3, num_orders=4, seed=5)
    b = ev.estimate_evidence(infiller, record, heavy_cdr3, num_orders=4, seed=5)
    assert a.evidence == b.evidence


# --------------------------------------------------------- ranking helpers


def test_rank_topk_is_stable_under_ties():
    scores = [1.0, 3.0, 3.0, 2.0]
    assert ev.rank_topk_stable(scores, 2) == [1, 2]
    assert ev.rank_topk_stable(scores, 10) == [1, 2, 3, 0]
    assert ev.rank_topk_stable(scores, 0) == []


def test_boundary_tie_count_counts_the_split_group():
    assert ev.boundary_tie_count([5.0, 3.0, 3.0, 1.0], 2) == 2
    assert ev.boundary_tie_count([5.0, 4.0, 3.0, 1.0], 2) == 1
    assert ev.boundary_tie_count([5.0, 4.0], 2) == 0
    assert ev.boundary_tie_count([5.0, 4.0], 0) == 0


def test_demotion_rate_is_hand_verified():
    judge = [10.0, 9.0, 8.0, 7.0]
    evidence = [7.0, 8.0, 9.0, 10.0]
    fraction, judge_ties, evidence_ties = ev.demotion_rate_for_record(judge, evidence, 2)
    # Judge top-2 = {0, 1}; evidence top-2 = {3, 2}: both demoted.
    assert fraction == pytest.approx(1.0)
    assert judge_ties == 1
    assert evidence_ties == 1
    # Perfect agreement demotes nothing.
    assert ev.demotion_rate_for_record(judge, judge, 2)[0] == pytest.approx(0.0)
    assert ev.demotion_rate_for_record([], [], 2)[0] == 0.0
    with pytest.raises(ValueError):
        ev.demotion_rate_for_record([1.0], [1.0, 2.0], 1)


def test_json_sanitizer_replaces_non_finite_only():
    payload = {
        "a": float("nan"),
        "b": float("inf"),
        "c": 1.5,
        "d": [float("-inf"), 2, True, "x"],
        "e": {"f": float("nan")},
    }
    assert ev.to_json_safe(payload) == {
        "a": None,
        "b": None,
        "c": 1.5,
        "d": [None, 2, True, "x"],
        "e": {"f": None},
    }


# ------------------------------------------------------- score_candidates.py


def _load_scorer(project_root):
    import importlib.util
    import sys
    from pathlib import Path

    scripts_dir = Path(project_root).parents[1] / "scripts"
    if str(scripts_dir) not in sys.path:
        sys.path.insert(0, str(scripts_dir))
    spec = importlib.util.spec_from_file_location(
        "score_candidates", scripts_dir / "score_candidates.py"
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def test_decision_score_is_hand_verified(project_root):
    scorer = _load_scorer(project_root)
    score, omitted = scorer.decision_score(
        compatibility=0.8,
        evidence_value=-12.0,
        length=4,
        w_match=2.0,
        w_evidence=0.5,
    )
    # 2.0 * 0.8 + 0.5 * (-12.0 / 4) = 1.6 - 1.5 = 0.1
    assert omitted == []
    assert score == pytest.approx(0.1)


def test_missing_compatibility_is_marked_not_silently_dropped(project_root):
    """A partially-computed score that looks complete is worse than no score."""
    scorer = _load_scorer(project_root)
    score, omitted = scorer.decision_score(
        compatibility=None,
        evidence_value=-12.0,
        length=4,
        w_match=1.0,
        w_evidence=1.0,
    )
    assert score is None
    assert omitted == ["compatibility"]


def test_content_seed_is_stable_and_content_dependent(project_root):
    scorer = _load_scorer(project_root)
    assert scorer.content_seed("r0", "ARDY") == scorer.content_seed("r0", "ARDY")
    assert scorer.content_seed("r0", "ARDY") != scorer.content_seed("r0", "ARDW")
    assert scorer.content_seed("r0", "ARDY") != scorer.content_seed("r1", "ARDY")


# ------------------------------------- score_candidates.py: output safety and demotion report

ROLE_FLAGS = ("--candidates", "--checkpoint", "--data-path")


@pytest.mark.parametrize("role", ROLE_FLAGS)
def test_scorer_refuses_an_output_that_is_one_of_its_inputs_before_loading(
    project_root, tmp_path, role
):
    """The files hold junk, so a run that got past the guard would die loading them instead."""
    scorer = _load_scorer(project_root)
    files = {flag: tmp_path / (flag.lstrip("-") + ".bin") for flag in ROLE_FLAGS}
    for flag, path in files.items():
        path.write_bytes(f"not a real {flag}".encode())
    before = {path: path.read_bytes() for path in files.values()}

    with pytest.raises(SystemExit) as excinfo:
        scorer.main([
            *(arg for flag in ROLE_FLAGS for arg in (flag, str(files[flag]))),
            "--w-match", "1.0", "--w-evidence", "1.0", "--output", str(files[role]),
        ])

    assert f"--output {files[role]}" in str(excinfo.value)
    assert f"same file as {role}" in str(excinfo.value)
    assert {path: path.read_bytes() for path in files.values()} == before


# (record_id, generated_hcdr3, compatibility_score); scored with k = 1
CANDIDATES = (
    ("rA", "AA", 0.2), ("rA", "AAAA", 0.9),
    ("rB", "  aaaa ", 0.9), ("rB", "AA", 0.2),     # rA reversed; the candidate text is unnormalized
    ("rC", "AA", 0.5), ("rC", "AAAA", None),       # one null compatibility: the whole record is unavailable
    ("rD", "AA", 0.5),                             # a single candidate: n <= k
)


def _real_scoring_setup(project_root, tmp_path, heavy_seq, heavy_cdr3):
    """A REAL checkpoint, corpus and candidate file; no loader is mocked.

    Zeroing the bias-free, tied lm_head makes every canonical residue equally likely at every
    step, so E-hat = -L ln 20 for any candidate under any unmasking order."""
    scorer = _load_scorer(project_root)
    import mlm_train  # importable once the scorer has put scripts/ on sys.path

    inputs = tmp_path / "inputs"
    inputs.mkdir()
    cfg = mlm_train.TrainConfig(
        data_path="unused", training_stage="antigen_hcdr3_infill_refine", init_checkpoint="parent.pt",
        max_length=192, d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0,
    )
    model = mlm_train.build_model(mlm_train.build_tokenizer(), cfg, torch.device("cpu"))
    with torch.no_grad():
        model.lm_head.weight.zero_()
    checkpoint = inputs / "checkpoint.pt"
    torch.save({"train_config": dataclasses.asdict(cfg), "model_state_dict": model.state_dict()}, checkpoint)

    start = heavy_seq.index(heavy_cdr3)
    shared = {
        "sequence": heavy_seq, "sequence_heavy": heavy_seq, "locus": "IGH", "heavy_locus": "IGH",
        "chain_group": "heavy", "split": "val", "length": len(heavy_seq), "cdr3_aa": heavy_cdr3,
        "cdr3_start_aa": start, "cdr3_end_aa": start + len(heavy_cdr3), "sequence_antigen": ANTIGEN,
        "is_strong_binder": True,
    }
    corpus = inputs / "corpus.jsonl"
    corpus.write_text(
        "".join(json.dumps({**shared, "record_id": rid}) + "\n" for rid in ("rA", "rB", "rC", "rD")),
        encoding="utf-8",
    )
    candidates = inputs / "candidates.jsonl"
    candidates.write_text(
        "".join(json.dumps({"record_id": rid, "generated_hcdr3": hcdr3, "compatibility_score": score}) + "\n"
                for rid, hcdr3, score in CANDIDATES),
        encoding="utf-8",
    )

    output = tmp_path / "out" / "scored.jsonl"
    output.parent.mkdir()
    output.write_bytes(b"previous unrelated output")
    legacy = output.with_name(output.name + ".tmp")
    legacy.write_bytes(b"legacy sentinel")
    argv = [
        "--candidates", str(candidates), "--checkpoint", str(checkpoint), "--data-path", str(corpus),
        "--split", "val", "--num-orders", "2", "--w-match", "1.0", "--w-evidence", "0.5",
        "--report-demotion", "1", "--device", "cpu", "--output", str(output),
    ]
    return types.SimpleNamespace(
        scorer=scorer, argv=argv, output=output, legacy=legacy, inputs=[candidates, checkpoint, corpus]
    )


def test_scorer_end_to_end_reports_demotion_per_ranking_on_a_real_checkpoint(
    project_root, tmp_path, heavy_seq, heavy_cdr3, capsys
):
    setup = _real_scoring_setup(project_root, tmp_path, heavy_seq, heavy_cdr3)
    before = {path: path.read_bytes() for path in setup.inputs}

    setup.scorer.main(setup.argv)

    rows = [json.loads(line) for line in setup.output.read_text(encoding="utf-8").splitlines()]
    assert [(r["record_id"], r["generated_hcdr3"]) for r in rows] == [(rid, h) for rid, h, _ in CANDIDATES]
    for row in rows:
        normalized = row["generated_hcdr3"].strip().upper()
        assert row["evidence_length"] == len(normalized)
        assert row["evidence"] == pytest.approx(-len(normalized) * math.log(20), abs=1e-4)
    # The null compatibility is preserved and marked, never replaced by a partial score.
    unscored = rows[5]
    assert unscored["compatibility_score"] is None and unscored["decision_score"] is None
    assert unscored["decision_score_omitted"] == ["compatibility"]
    assert rows[0]["decision_score"] == pytest.approx(0.2 + 0.5 * -math.log(20), abs=1e-4)

    out = capsys.readouterr().out
    lines = out.splitlines()

    def record_line(record_id):
        return next(line for line in lines if line.startswith(f"[demotion] {record_id}: "))

    def total_line(name):
        return next(line for line in lines if line.startswith(f"[demotion] {name}: top-1 equal-record"))

    assert "[score] wrote 7 rows" in out
    # Longer candidates have the lower raw total, so the judge's pick is always demoted by it;
    # per residue they TIE, and the stable rule keeps the earlier row, so file order decides.
    assert record_line("rA").startswith("[demotion] rA: n=2 effective_k=1 hcdr3_length=2-4 |")
    assert "raw_total_evidence: demotion=100.00% judge_cutoff_ties=1 cutoff_ties=1" in record_line("rA")
    assert "per_residue_evidence: demotion=100.00% judge_cutoff_ties=1 cutoff_ties=2" in record_line("rA")
    assert "decision_score: demotion=0.00% judge_cutoff_ties=1 cutoff_ties=1" in record_line("rA")
    assert "raw_total_evidence: demotion=100.00%" in record_line("rB")
    assert "per_residue_evidence: demotion=0.00% judge_cutoff_ties=1 cutoff_ties=2" in record_line("rB")
    assert record_line("rC").count("unavailable (compatibility_score_missing)") == 3
    assert "n=1 effective_k=1 hcdr3_length=2-2 | raw_total_evidence: demotion=0.00% " in record_line("rD")

    for name, mean in (("raw_total_evidence", "66.67%"), ("per_residue_evidence", "33.33%"),
                       ("decision_score", "0.00%")):
        line = total_line(name)
        assert f"mean demotion={mean}" in line
        assert "records total=4 compared=3 unavailable=1 [compatibility_score_missing=1]" in line
        assert "1 compared with n<=k count as 0%" in line
    assert "depend on file order" in out and "not measured affinity" in out

    assert {path: path.read_bytes() for path in setup.inputs} == before
    assert setup.output.read_bytes() != b"previous unrelated output"
    assert setup.legacy.read_bytes() == b"legacy sentinel"
    assert sorted(p.name for p in setup.output.parent.iterdir()) == sorted(
        [setup.output.name, setup.legacy.name])


@pytest.mark.parametrize("failure", ["serialization-after-one-row", "replace"])
def test_publication_failure_keeps_the_old_output_and_leaves_no_stage(
    project_root, tmp_path, monkeypatch, failure
):
    """A filesystem step fails, so write_scored_rows is exercised alone: no checkpoint, no inference."""
    scorer = _load_scorer(project_root)
    inputs = {flag: tmp_path / (flag.lstrip("-") + ".bin") for flag in ROLE_FLAGS}
    for flag, path in inputs.items():
        path.write_bytes(f"protected {flag}".encode())
    output = tmp_path / "out" / "scored.jsonl"
    output.parent.mkdir()
    output.write_bytes(b"previous unrelated output")
    legacy = output.with_name(output.name + ".tmp")
    legacy.write_bytes(b"legacy sentinel")
    watched = [*inputs.values(), output, legacy]
    before = {path: path.read_bytes() for path in watched}
    rows = [{"record_id": "r1", "evidence": -1.0}, {"record_id": "r2", "evidence": -2.0}]

    if failure == "replace":
        def refuse(src, dst):
            raise PermissionError("in use")

        monkeypatch.setattr(scorer.os, "replace", refuse)
        message = "in use"
    else:
        real, rows_seen = scorer.ev.to_json_safe, []

        def fail_on_the_second_row(value):
            if isinstance(value, dict) and "record_id" in value:
                rows_seen.append(value)
                if len(rows_seen) == 2:
                    raise ValueError("cannot serialize row 2")
            return real(value)

        monkeypatch.setattr(scorer.ev, "to_json_safe", fail_on_the_second_row)
        message = "cannot serialize row 2"

    with pytest.raises(Exception, match=message):
        scorer.write_scored_rows(rows, output, inputs)

    assert {path: path.read_bytes() for path in watched} == before
    assert sorted(p.name for p in output.parent.iterdir()) == sorted([output.name, legacy.name])


def test_demotion_report_compares_all_three_rankings_over_the_same_records(project_root):
    """One bad value in a record removes it from raw, E/L and decision_score alike.

    r1 demotes the judge's pick under all three rankings. r2 would demote it under none of
    raw/E/L, and has a non-finite decision score. Validated per ranking, raw and E/L would
    average 50% over 2 records and decision_score 100% over 1, so the three means would differ
    only because they covered different records."""
    scorer = _load_scorer(project_root)

    def record(record_id, evidence, length, decision):
        return [
            {"record_id": record_id, "compatibility_score": judge, "evidence": e,
             "evidence_length": length, "decision_score": d}
            for judge, e, d in zip((0.9, 0.1), evidence, decision)
        ]

    r1 = record("r1", (-10.0, -1.0), 2, (-2.0, 1.0))
    r2 = record("r2", (-1.0, -10.0), 2, (float("nan"), 0.0))
    lines = scorer.demotion_report(r1 + r2, 1)
    report = "\n".join(lines)

    totals = [line for line in lines if "equal-record mean" in line]
    assert len(totals) == 3
    for line in totals:
        assert ("mean demotion=100.00% (records total=2 compared=1 unavailable=1 "
                "[decision_score_nonfinite=1]; 0 compared with n<=k count as 0%)") in line
    assert report.count("unavailable (decision_score_nonfinite)") == 3
    assert "[demotion] r1: n=2 effective_k=1 hcdr3_length=2-2 | raw_total_evidence: demotion=100.00%" in report

    # Any other unusable required value gives every ranking the same unavailable record.
    for length, evidence, reason in (
        (None, (-1.0, -10.0), "evidence_length_missing"),
        (0, (-1.0, -10.0), "evidence_length_not_positive"),
        (2, (float("nan"), -10.0), "evidence_nonfinite"),
        (2, ("x", -10.0), "evidence_nonnumeric"),
    ):
        report = "\n".join(scorer.demotion_report(r1 + record("r2", evidence, length, (0.0, 1.0)), 1))
        assert report.count(f"unavailable ({reason})") == 3
        assert report.count(f"compared=1 unavailable=1 [{reason}=1]") == 3

    with pytest.raises(ValueError, match="k must be > 0"):
        scorer.demotion_report(r1, 0)
