"""Regression tests for HCDR3 span validation (B10, and its collator/infill follow-ups).

`HCDR3Span.from_record` accepted a NEGATIVE start (`-2..2` with a matching
four-character CDR3) and `encode_masked_hcdr3_ids` checked only the upper endpoint.
Python slicing then turned the negative start into a wrap-around: a 10-residue
scaffold became 20 residues while a declared four-residue span was replaced by four
masks. Other malformed shapes were accepted as well: a `bool` coordinate (an `int`
subclass, so `True` slices as 1) and a span whose slice of the heavy chain is not the
recorded CDR3. (`from_record` already refused float coordinates; only DIRECT
construction of an `HCDR3Span` accepted them.) A bad `proposed_length` only failed on
`<= 0`, and the public `infill` / `guided_infill` applied `int(length)` before the
encoder ever saw it, so `"4"` and `2.9` became design lengths 4 and 2.

The training collator's masks and metadata had their own, weaker copy of the check:
`MLMCollator._heavy_hcdr3_token_span` accepted a span whose coordinates merely landed
on residues, so a record annotated `[2:6]` with a CDR3 of `AAAA` on `ACDEFGHIKL`
(where the slice is `DEFG`) was reported as a VALID HCDR3 and, in `full_span` mode,
masked and scored as the infilling target. It now applies the same rules.

The producers write upper-case, whitespace-free sequences with
`sequence[start:end] == cdr3`, so the stricter contract below must never reject a
real record; the "valid shapes still encode" tests pin that side.
"""
from __future__ import annotations

import warnings
from collections import Counter
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from smallAntibodyGen.data.MLMCollator import (
    AntibodyAntigenCollator,
    MLMCollator,
    OASRecord,
)
from smallAntibodyGen.infill.hcdr3 import (
    EmpiricalHCDR3LengthPrior,
    FixedLengthHCDR3Infiller,
    HCDR3Span,
    encode_masked_hcdr3_ids,
)
from smallAntibodyGen.models.mlm import AntibodyAntigenCrossAttention, MLMConfig

SEQ = "ACDEFGHIKL"  # ten residues; "EFGH" is [3:7]
LIGHT = "DIQMTQSPSS"


def _record(**overrides):
    base = dict(
        sequence=SEQ,
        sequence_heavy=SEQ,
        sequence_light=None,
        heavy_locus="IGH",
        light_locus=None,
        locus="PAIRED_ANTIGEN",
        is_strong_binder=True,
        cdr3_start_aa_heavy=3,
        cdr3_end_aa_heavy=7,
        cdr3_aa_heavy="EFGH",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


# --------------------------------------------------------------------------- #
# from_record: every malformed shape is a ValueError, none is repaired
# --------------------------------------------------------------------------- #
BAD_RECORD_SPANS = {
    "negative start": dict(cdr3_start_aa_heavy=-2, cdr3_end_aa_heavy=2, cdr3_aa_heavy="ACDE"),
    "negative start and end": dict(cdr3_start_aa_heavy=-4, cdr3_end_aa_heavy=-1, cdr3_aa_heavy="XXX"),
    "reversed": dict(cdr3_start_aa_heavy=7, cdr3_end_aa_heavy=3, cdr3_aa_heavy="EFGH"),
    "empty": dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=3, cdr3_aa_heavy=""),
    "bool start": dict(cdr3_start_aa_heavy=True, cdr3_end_aa_heavy=3, cdr3_aa_heavy="CD"),
    "bool end": dict(cdr3_start_aa_heavy=0, cdr3_end_aa_heavy=True, cdr3_aa_heavy="A"),
    "float start": dict(cdr3_start_aa_heavy=3.0, cdr3_end_aa_heavy=7, cdr3_aa_heavy="EFGH"),
    "string end": dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy="7", cdr3_aa_heavy="EFGH"),
    "span past the sequence": dict(cdr3_start_aa_heavy=8, cdr3_end_aa_heavy=12, cdr3_aa_heavy="KLMN"),
    "wrong residues for the slice": dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=7, cdr3_aa_heavy="WWWW"),
    # The audited record: right width, slice is "DEFG", recorded CDR3 is "AAAA".
    "audited wrong substring": dict(cdr3_start_aa_heavy=2, cdr3_end_aa_heavy=6, cdr3_aa_heavy="AAAA"),
    "string shorter than the span": dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=7, cdr3_aa_heavy="EFG"),
    "missing string": dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=7, cdr3_aa_heavy=None),
}


@pytest.mark.parametrize("fields", BAD_RECORD_SPANS.values(), ids=BAD_RECORD_SPANS.keys())
def test_from_record_rejects_a_malformed_span(fields):
    with pytest.raises(ValueError):
        HCDR3Span.from_record(_record(**fields))


@pytest.mark.parametrize("fields", BAD_RECORD_SPANS.values(), ids=BAD_RECORD_SPANS.keys())
def test_from_record_rejects_the_same_shapes_on_the_generic_fallback_fields(fields):
    """Older heavy-chain records carry only `cdr3_*_aa`; they get no weaker check."""
    generic = {
        key.replace("cdr3_start_aa_heavy", "cdr3_start_aa")
        .replace("cdr3_end_aa_heavy", "cdr3_end_aa")
        .replace("cdr3_aa_heavy", "cdr3_aa"): value
        for key, value in fields.items()
    }
    record = _record(cdr3_start_aa_heavy=None, cdr3_end_aa_heavy=None, cdr3_aa_heavy=None, **generic)
    with pytest.raises(ValueError):
        HCDR3Span.from_record(record)


def test_from_record_rejects_a_record_with_no_heavy_sequence():
    with pytest.raises(ValueError, match="no heavy-chain sequence"):
        HCDR3Span.from_record(_record(sequence="", sequence_heavy=None))


def test_the_audited_negative_span_record_is_rejected():
    """The exact record from the scan: start -2 / end 2 on a ten-residue scaffold."""
    row = OASRecord(
        sequence=SEQ, locus="IGH", chain_group="heavy", split="train", length=10,
        cdr3_start_aa=-2, cdr3_end_aa=2, cdr3_aa="ACDE",
    )
    with pytest.raises(ValueError):
        HCDR3Span.from_record(row)


def test_a_real_record_shape_passes_with_case_and_padding_differences():
    """Producers write upper-case sequences; the tokenizer upper-cases and strips."""
    span = HCDR3Span.from_record(_record(sequence_heavy="  acdefghikl\n", cdr3_aa_heavy="EFGH"))
    assert (span.aa_start, span.aa_end, span.original_hcdr3, span.length) == (3, 7, "EFGH", 4)
    older = _record(
        sequence_heavy=None, cdr3_start_aa_heavy=None, cdr3_end_aa_heavy=None,
        cdr3_aa_heavy=None, cdr3_start_aa=3, cdr3_end_aa=7, cdr3_aa="efgh",
    )
    assert HCDR3Span.from_record(older).length == 4


def test_a_span_ending_exactly_at_the_sequence_end_is_valid():
    span = HCDR3Span.from_record(
        _record(cdr3_start_aa_heavy=6, cdr3_end_aa_heavy=10, cdr3_aa_heavy="HIKL")
    )
    assert span.aa_end == len(SEQ)


# --------------------------------------------------------------------------- #
# Direct construction
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "kwargs",
    [
        dict(aa_start=-2, aa_end=2, original_hcdr3="ACDE"),
        dict(aa_start=5, aa_end=3, original_hcdr3="AA"),
        dict(aa_start=3, aa_end=3, original_hcdr3=""),
        dict(aa_start=True, aa_end=3, original_hcdr3="CD"),
        dict(aa_start=3, aa_end=7.0, original_hcdr3="EFGH"),
        dict(aa_start=3, aa_end=7, original_hcdr3="EFG"),
        dict(aa_start=3, aa_end=7, original_hcdr3=None),
        dict(aa_start=3, aa_end=7, original_hcdr3="EFGH", token_start=5),
        dict(aa_start=3, aa_end=7, original_hcdr3="EFGH", token_start=-1, token_end=3),
        dict(aa_start=3, aa_end=7, original_hcdr3="EFGH", token_start=6, token_end=6),
    ],
)
def test_a_malformed_span_cannot_be_constructed(kwargs):
    with pytest.raises(ValueError):
        HCDR3Span(**kwargs)


def test_a_valid_span_with_token_coordinates_is_accepted():
    span = HCDR3Span(aa_start=3, aa_end=7, original_hcdr3="EFGH", token_start=5, token_end=9)
    assert span.length == 4


# --------------------------------------------------------------------------- #
# The encoder re-validates: it is the function that slices the scaffold
# --------------------------------------------------------------------------- #
def test_encoder_rejects_a_hand_built_span_that_disagrees_with_the_record(tokenizer):
    for span in (HCDR3Span(3, 7, "WWWW"), HCDR3Span(8, 12, "KLMN"), HCDR3Span(0, 3, "EFG")):
        with pytest.raises(ValueError):
            encode_masked_hcdr3_ids(tokenizer, _record(), span, proposed_length=4)


def test_encoder_rejects_a_span_corrupted_after_construction(tokenizer):
    """The audited failure through the encoder: a negative start used to wrap."""
    span = HCDR3Span(3, 7, "EFGH")
    object.__setattr__(span, "aa_start", -2)
    object.__setattr__(span, "aa_end", 2)  # width 4 still matches "EFGH"
    with pytest.raises(ValueError):
        encode_masked_hcdr3_ids(tokenizer, _record(), span, proposed_length=4)


@pytest.mark.parametrize("bad", [0, -1, True, False, 2.0, 2.5, "3", None])
def test_proposed_length_must_be_a_positive_integer(tokenizer, bad):
    span = HCDR3Span.from_record(_record())
    with pytest.raises(ValueError, match="proposed_length"):
        encode_masked_hcdr3_ids(tokenizer, _record(), span, proposed_length=bad)


def test_numpy_integer_proposed_length_is_accepted_and_equivalent(tokenizer):
    record = _record()
    span = HCDR3Span.from_record(record)
    expected = encode_masked_hcdr3_ids(tokenizer, record, span, proposed_length=5)
    assert encode_masked_hcdr3_ids(tokenizer, record, span, proposed_length=np.int64(5)) == expected


# --------------------------------------------------------------------------- #
# Valid records still encode exactly as before
# --------------------------------------------------------------------------- #
def test_single_chain_encoding_layout_is_unchanged(tokenizer):
    record = _record()
    ids, positions, prefix, suffix = encode_masked_hcdr3_ids(
        tokenizer, record, HCDR3Span.from_record(record), proposed_length=6
    )
    residues = lambda text: [tokenizer.token_to_id[aa] for aa in text]  # noqa: E731
    expected = (
        [tokenizer.cls_id, tokenizer.token_to_id["[IGH]"]]
        + residues("ACD")
        + [tokenizer.mask_id] * 6
        + residues("IKL")
        + [tokenizer.eos_id]
    )
    assert ids == expected
    assert (prefix, suffix) == ("ACD", "IKL")
    assert positions == list(range(5, 11))


def test_paired_encoding_layout_is_unchanged(tokenizer):
    record = _record(sequence_light=LIGHT, light_locus="IGK", is_paired=True)
    ids, positions, prefix, suffix = encode_masked_hcdr3_ids(
        tokenizer, record, HCDR3Span.from_record(record), proposed_length=2
    )
    residues = lambda text: [tokenizer.token_to_id[aa] for aa in text]  # noqa: E731
    expected = (
        [tokenizer.cls_id, tokenizer.token_to_id["[IGH]"]]
        + residues("ACD")
        + [tokenizer.mask_id] * 2
        + residues("IKL")
        + [tokenizer.sep_id, tokenizer.token_to_id["[IGK]"]]
        + residues(LIGHT)
        + [tokenizer.eos_id]
    )
    assert ids == expected
    assert (prefix, suffix) == ("ACD", "IKL")
    assert positions == [5, 6]


def test_collator_length_query_is_still_the_encoders_collapsed_stream(tokenizer):
    """Length-query parity: the collator's stream IS the encoder at proposed_length=1."""
    heavy = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRF"
    cdr3 = "GGSLRL"
    start = heavy.index(cdr3)
    record = OASRecord(
        sequence=heavy, locus="PAIRED_ANTIGEN", chain_group="paired_antigen", split="train",
        length=len(heavy), sequence_heavy=heavy, heavy_locus="IGH",
        sequence_antigen="MKTIIALSYIFCLVFA", is_strong_binder=True, record_id="r",
        target_key="uniprot:p1", cdr3_aa=cdr3, cdr3_start_aa=start, cdr3_end_aa=start + len(cdr3),
        cdr3_aa_heavy=cdr3, cdr3_start_aa_heavy=start, cdr3_end_aa_heavy=start + len(cdr3),
    )
    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer, max_length=192, shuffle_antigen_probability=0.0,
        hcdr3_span_probability=0.0, build_length_query=True, length_head_max=32,
    )
    batch = collator([record])
    expected, _, _, _ = encode_masked_hcdr3_ids(
        tokenizer, record, HCDR3Span.from_record(record), proposed_length=1
    )
    assert batch["length_query_input_ids"][0].tolist() == expected
    assert bool(batch["length_label_mask"][0])
    assert int(batch["length_labels"][0]) == len(cdr3) - 1


# --------------------------------------------------------------------------- #
# Consumers that treat `from_record` as the validity filter inherit the check
# --------------------------------------------------------------------------- #
def test_length_prior_does_not_count_malformed_spans():
    good = _record()
    negative = _record(cdr3_start_aa_heavy=-2, cdr3_end_aa_heavy=2, cdr3_aa_heavy="ACDE")
    mismatched = _record(cdr3_aa_heavy="WWWW")
    prior = EmpiricalHCDR3LengthPrior.fit([good, negative, mismatched])
    assert prior.length_counts == Counter({4: 1})


def test_collator_masks_the_length_label_of_a_malformed_span(tokenizer):
    """Out-of-range and invalid-span rows are masked, never clamped and never fatal."""
    heavy = "EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVSAISGSGGSTYYADSVKGRF"
    cdr3 = "GGSLRL"
    start = heavy.index(cdr3)

    def row(record_id, **span):
        return OASRecord(
            sequence=heavy, locus="PAIRED_ANTIGEN", chain_group="paired_antigen",
            split="train", length=len(heavy), sequence_heavy=heavy, heavy_locus="IGH",
            sequence_antigen="MKTIIALSYIFCLVFA", is_strong_binder=True, record_id=record_id,
            target_key=f"uniprot:{record_id}", **span,
        )

    good = dict(cdr3_aa_heavy=cdr3, cdr3_start_aa_heavy=start, cdr3_end_aa_heavy=start + len(cdr3))
    wrong_residues = dict(cdr3_aa_heavy="WWWWWW", cdr3_start_aa_heavy=start, cdr3_end_aa_heavy=start + 6)
    negative = dict(cdr3_aa_heavy="EVQL", cdr3_start_aa_heavy=-2, cdr3_end_aa_heavy=2)
    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer, max_length=192, shuffle_antigen_probability=0.0,
        hcdr3_span_probability=0.0, build_length_query=True, length_head_max=32,
    )
    batch = collator([row("a", **good), row("b", **wrong_residues), row("c", **negative)])
    assert batch["length_label_mask"].tolist() == [True, False, False]


# --------------------------------------------------------------------------- #
# The training collator's masks and metadata apply the SAME rules (CX05)
#
# `from_record` was strict while `MLMCollator._heavy_hcdr3_token_span` only checked
# that two coordinates were ints with end > start. A record could therefore be a
# valid HCDR3 to the collator -- masked, scored, counted in `hcdr3_valid_mask` --
# and an invalid one to the infiller that has to generate for it.
# --------------------------------------------------------------------------- #
MODES = ("sampled_span", "full_span", "partial_span")
GOOD_SPAN = dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=7, cdr3_aa_heavy="EFGH")
ANTIGEN = "MKTIIALSYIFCLVFA"


def _as_generic(fields: dict) -> dict:
    """The same span on the older `cdr3_*_aa` fields (heavy-chain fallback)."""
    return {
        key.replace("cdr3_start_aa_heavy", "cdr3_start_aa")
        .replace("cdr3_end_aa_heavy", "cdr3_end_aa")
        .replace("cdr3_aa_heavy", "cdr3_aa"): value
        for key, value in fields.items()
    }


def _oas_row(span: dict, *, antigen: bool = False, sequence: str = SEQ) -> OASRecord:
    base = dict(
        sequence=sequence, locus="IGH", chain_group="heavy", split="train",
        length=len(sequence),
    )
    if antigen:
        base.update(
            locus="PAIRED_ANTIGEN", chain_group="paired_antigen", sequence_heavy=sequence,
            heavy_locus="IGH", sequence_antigen=ANTIGEN, is_strong_binder=True,
            record_id="r", target_key="uniprot:p1",
        )
    base.update(span)
    return OASRecord(**base)


def _span_collator(tokenizer, mode: str, *, antigen: bool, max_length: int = 64):
    common = dict(
        tokenizer=tokenizer, max_length=max_length, hcdr3_span_probability=1.0,
        hcdr3_mask_mode=mode, mask_replacement_strategy="always_mask", rng_seed=0,
    )
    if antigen:
        return AntibodyAntigenCollator(shuffle_antigen_probability=0.0, **common)
    return MLMCollator(**common)


def _labels(batch):
    return batch["antibody_labels"] if "antibody_labels" in batch else batch["labels"]


def _assert_no_hcdr3_targets(batch, mode: str) -> None:
    """The span is not valid: nothing is flagged, masked or scored as an HCDR3."""
    assert batch["hcdr3_valid_mask"].tolist() == [False]
    assert int(batch["hcdr3_target_mask"].sum()) == 0
    if mode != "sampled_span":
        # full_span / partial_span have no other source of targets, so a record
        # without a real span must contribute NONE -- not the residues its
        # coordinates happen to land on.
        assert int((_labels(batch) != -100).sum()) == 0


def _assert_no_hcdr3_at_all(batch, mode: str) -> None:
    """A MALFORMED annotation: no targets AND no coordinates (the -1 sentinel)."""
    _assert_no_hcdr3_targets(batch, mode)
    assert batch["hcdr3_token_start"].tolist() == [-1]
    assert batch["hcdr3_token_end"].tolist() == [-1]


def test_the_audited_wrong_substring_is_not_a_valid_span_to_the_collator(tokenizer):
    """The exact record from the review: `[2:6]` of ACDEFGHIKL is DEFG, not AAAA."""
    record = SimpleNamespace(
        sequence=SEQ, sequence_heavy=SEQ, sequence_light=None, locus="IGH",
        chain_group="heavy", is_paired=False, heavy_locus="IGH",
        cdr3_start_aa_heavy=2, cdr3_end_aa_heavy=6, cdr3_aa_heavy="AAAA",
    )
    collator = MLMCollator(tokenizer=tokenizer, max_length=64)
    row = torch.tensor(tokenizer.encode_sequence(SEQ, locus="IGH", max_length=64))
    with pytest.raises(ValueError):
        HCDR3Span.from_record(record)
    # Before: (4, 8, True) -- the DEFG residues masked and scored as the "HCDR3".
    assert collator._heavy_hcdr3_token_span(row, record) == (-1, -1, False)
    assert collator._heavy_hcdr3_positions(row, record) == []


@pytest.mark.parametrize("antigen", [False, True], ids=["mlm collator", "antibody-antigen collator"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("style", ["heavy fields", "generic fields"])
@pytest.mark.parametrize("fields", BAD_RECORD_SPANS.values(), ids=BAD_RECORD_SPANS.keys())
def test_collator_masks_and_metadata_reject_a_malformed_span(
    tokenizer, fields, style, mode, antigen
):
    span = fields if style == "heavy fields" else _as_generic(fields)
    batch = _span_collator(tokenizer, mode, antigen=antigen)([_oas_row(span, antigen=antigen)])
    _assert_no_hcdr3_at_all(batch, mode)


@pytest.mark.parametrize("antigen", [False, True], ids=["mlm collator", "antibody-antigen collator"])
@pytest.mark.parametrize("mode", MODES)
@pytest.mark.parametrize("style", ["heavy fields", "generic fields"])
def test_collator_still_reports_a_well_formed_span_as_valid(tokenizer, style, mode, antigen):
    span = GOOD_SPAN if style == "heavy fields" else _as_generic(GOOD_SPAN)
    batch = _span_collator(tokenizer, mode, antigen=antigen)([_oas_row(span, antigen=antigen)])
    assert batch["hcdr3_valid_mask"].tolist() == [True]
    assert (batch["hcdr3_token_start"].tolist(), batch["hcdr3_token_end"].tolist()) == ([5], [9])
    assert batch["hcdr3_original"] == ["EFGH"]
    targeted = set((_labels(batch)[0] != -100).nonzero().flatten().tolist())
    if mode == "full_span":
        assert targeted == {5, 6, 7, 8}
        assert batch["hcdr3_target_mask"][0].nonzero().flatten().tolist() == [5, 6, 7, 8]
    if mode == "partial_span":
        assert targeted <= {5, 6, 7, 8}


def test_a_malformed_heavy_specific_span_is_not_replaced_by_the_generic_fields(tokenizer):
    """`from_record` prefers the heavy-specific fields once they are present; so does the
    collator -- a damaged one is invalid, not quietly swapped for another region."""
    row = _oas_row({**BAD_RECORD_SPANS["wrong residues for the slice"], **_as_generic(GOOD_SPAN)})
    with pytest.raises(ValueError):
        HCDR3Span.from_record(row)
    batch = _span_collator(tokenizer, "full_span", antigen=False)([row])
    _assert_no_hcdr3_at_all(batch, "full_span")


def test_collator_validity_agrees_with_from_record_on_every_shape(tokenizer):
    """Train/infill parity: a row is a valid HCDR3 to the collator exactly when the
    infiller can build its span (context limit aside: max_length is generous here)."""
    shapes = [
        GOOD_SPAN,
        dict(cdr3_start_aa_heavy=6, cdr3_end_aa_heavy=10, cdr3_aa_heavy="HIKL"),  # ends at the end
        dict(cdr3_start_aa_heavy=0, cdr3_end_aa_heavy=len(SEQ), cdr3_aa_heavy=SEQ),  # whole sequence
        dict(cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=7, cdr3_aa_heavy="efgh"),  # case
        *BAD_RECORD_SPANS.values(),
    ]
    collator = _span_collator(tokenizer, "full_span", antigen=False)
    for fields in shapes:
        row = _oas_row(fields)
        try:
            HCDR3Span.from_record(row)
            expected = True
        except ValueError:
            expected = False
        assert collator([row])["hcdr3_valid_mask"].tolist() == [expected], fields


# --------------------------------------------------------------------------- #
# Whole-sequence spans, normalization and the context limit
# --------------------------------------------------------------------------- #
WHOLE = dict(cdr3_start_aa_heavy=0, cdr3_end_aa_heavy=len(SEQ), cdr3_aa_heavy=SEQ)
MESSY = "  acdefghikl\n"  # SEQ, lower-cased and padded
SEQ_TOKENS = len(SEQ) + 3  # [CLS] [IGH] <residues> [EOS]


def test_a_span_covering_the_whole_sequence_is_valid_and_leaves_no_scaffold(tokenizer):
    record = _record(**WHOLE)
    span = HCDR3Span.from_record(record)
    assert (span.aa_start, span.aa_end) == (0, len(SEQ))
    ids, positions, prefix, suffix = encode_masked_hcdr3_ids(
        tokenizer, record, span, proposed_length=4
    )
    assert ids == (
        [tokenizer.cls_id, tokenizer.token_to_id["[IGH]"]]
        + [tokenizer.mask_id] * 4
        + [tokenizer.eos_id]
    )
    assert (prefix, suffix, positions) == ("", "", [2, 3, 4, 5])


def test_case_and_padding_do_not_change_the_masked_encoding(tokenizer):
    clean = _record()
    messy = _record(sequence=MESSY, sequence_heavy=MESSY, cdr3_aa_heavy="efgh")
    clean_ids, clean_positions, _, _ = encode_masked_hcdr3_ids(
        tokenizer, clean, HCDR3Span.from_record(clean), proposed_length=5
    )
    messy_ids, messy_positions, prefix, suffix = encode_masked_hcdr3_ids(
        tokenizer, messy, HCDR3Span.from_record(messy), proposed_length=5
    )
    assert (messy_ids, messy_positions) == (clean_ids, clean_positions)
    # Coordinates index the STRIPPED sequence: no padding leaks into the scaffold.
    assert (prefix.upper(), suffix.upper()) == ("ACD", "IKL")


def test_the_collator_sees_a_messy_record_exactly_as_it_sees_the_clean_one(tokenizer):
    def row(sequence, cdr3):
        return OASRecord(
            sequence=sequence, locus="IGH", chain_group="heavy", split="train",
            length=len(sequence), cdr3_aa=cdr3, cdr3_start_aa=3, cdr3_end_aa=7,
        )

    collator = _span_collator(tokenizer, "full_span", antigen=False)
    clean = collator([row(SEQ, "EFGH")])
    messy = collator([row(MESSY, "efgh")])
    assert messy["hcdr3_valid_mask"].tolist() == clean["hcdr3_valid_mask"].tolist() == [True]
    for key in ("input_ids", "labels", "hcdr3_target_mask", "hcdr3_token_start", "hcdr3_token_end"):
        assert torch.equal(messy[key], clean[key]), key


def test_the_length_query_of_a_messy_record_is_the_encoders_collapsed_stream(tokenizer):
    record = _oas_row(
        dict(cdr3_aa_heavy="efgh", cdr3_start_aa_heavy=3, cdr3_end_aa_heavy=7),
        antigen=True, sequence=MESSY,
    )
    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer, max_length=64, shuffle_antigen_probability=0.0,
        hcdr3_span_probability=0.0, build_length_query=True, length_head_max=32,
    )
    batch = collator([record])
    expected, _, _, _ = encode_masked_hcdr3_ids(
        tokenizer, record, HCDR3Span.from_record(record), proposed_length=1
    )
    clean = _oas_row(GOOD_SPAN, antigen=True)
    clean_stream, _, _, _ = encode_masked_hcdr3_ids(
        tokenizer, clean, HCDR3Span.from_record(clean), proposed_length=1
    )
    assert batch["length_query_input_ids"][0].tolist() == expected == clean_stream
    assert bool(batch["length_label_mask"][0]) and int(batch["length_labels"][0]) == 3
    assert batch["hcdr3_valid_mask"].tolist() == [True]


def _whole_sequence_batch(tokenizer, max_length: int):
    collator = _span_collator(tokenizer, "full_span", antigen=False, max_length=max_length)
    return collator([_oas_row(_as_generic(WHOLE))])


def test_a_whole_sequence_span_is_valid_at_the_exact_context_limit(tokenizer):
    with warnings.catch_warnings():
        # The tokenizer warns (UserWarning) on truncation: none when the row exactly fits.
        warnings.simplefilter("error", UserWarning)
        batch = _whole_sequence_batch(tokenizer, SEQ_TOKENS)
    assert batch["hcdr3_valid_mask"].tolist() == [True]
    assert (batch["hcdr3_token_start"].tolist(), batch["hcdr3_token_end"].tolist()) == (
        [2], [2 + len(SEQ)],
    )
    assert batch["hcdr3_target_mask"][0].nonzero().flatten().tolist() == list(
        range(2, 2 + len(SEQ))
    )
    assert int((batch["labels"] != -100).sum()) == len(SEQ)


def test_a_whole_sequence_span_is_invalid_one_token_past_the_context_limit(tokenizer):
    """One token of overflow loses the last residue (the tokenizer forces [EOS] into
    its slot), so the span is no longer fully present: invalid, masks nothing.

    The annotation is CORRECT, only truncated, so the collator still reports where it
    would have been (tokens 2..12, which now runs one past the last residue); the -1
    sentinel is reserved for an annotation that was never a real span (next test)."""
    with pytest.warns(UserWarning, match="truncated"):
        batch = _whole_sequence_batch(tokenizer, SEQ_TOKENS - 1)
    assert int(batch["input_ids"][0, -1]) == tokenizer.eos_id  # the final residue is gone
    assert (batch["hcdr3_token_start"].tolist(), batch["hcdr3_token_end"].tolist()) == (
        [2], [2 + len(SEQ)],
    )
    _assert_no_hcdr3_targets(batch, "full_span")


def test_a_malformed_whole_sequence_span_keeps_the_sentinel_at_the_same_limit(tokenizer):
    """The truncated row of the previous test, but with a recorded CDR3 that is not the
    sequence: no span at all, so no coordinates either."""
    wrong = _oas_row(_as_generic({**WHOLE, "cdr3_aa_heavy": "W" * len(SEQ)}))
    collator = _span_collator(tokenizer, "full_span", antigen=False, max_length=SEQ_TOKENS - 1)
    with pytest.warns(UserWarning, match="truncated"):
        batch = collator([wrong])
    _assert_no_hcdr3_at_all(batch, "full_span")


@pytest.mark.parametrize(
    "max_length, valid, length_eligible",
    [
        (SEQ_TOKENS, True, True),       # the antibody row fits exactly
        (SEQ_TOKENS - 1, True, True),   # last residue lost; span [3:7) is clear of it
        (SEQ_TOKENS - 3, True, True),   # still clear (token positions 5..8 untouched)
        (SEQ_TOKENS - 4, False, False), # [EOS] now sits at token 8, inside the span
        (SEQ_TOKENS - 5, False, False), # the span runs past the row
    ],
)
def test_a_truncated_training_span_is_valid_only_while_it_is_fully_present(
    tokenizer, max_length, valid, length_eligible
):
    """Context-limit boundary for the ordinary antibody stream AND the collapsed
    length query (10 tokens for this record: ACD + [MASK] + IKL, plus 3 specials)."""
    record = _oas_row(GOOD_SPAN, antigen=True)
    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer, max_length=max_length, shuffle_antigen_probability=0.0,
        hcdr3_span_probability=0.0, hcdr3_mask_mode="full_span",
        mask_replacement_strategy="always_mask", build_length_query=True, length_head_max=32,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # the antibody/antigen streams may be truncated
        batch = collator([record])
    assert batch["hcdr3_valid_mask"].tolist() == [valid]
    assert int(batch["hcdr3_target_mask"].sum()) == (4 if valid else 0)
    assert bool(batch["length_label_mask"][0]) is length_eligible


# --------------------------------------------------------------------------- #
# The public infill entry points guard the caller's length BEFORE coercing it
# --------------------------------------------------------------------------- #
def _tiny_dual_stream(tokenizer):
    torch.manual_seed(0)
    model = AntibodyAntigenCrossAttention(
        MLMConfig(
            vocab_size=tokenizer.vocab_size, pad_token_id=tokenizer.pad_id, max_length=64,
            d_model=32, n_heads=4, n_layers=1, d_ff=64, dropout=0.0,
        )
    )
    model.eval()
    return model


INVALID_LENGTHS = [0, -3, True, False, 4.0, 2.9, np.float64(4.0), "4", b"4", [4], (4,)]


def test_the_infillers_context_limit_is_exact(tokenizer):
    """Masked input = 2 specials + prefix(3) + L masks + suffix(3) + [EOS] = L + 9 tokens
    for this record, so max_length 15 admits L = 6 and refuses L = 7."""
    record = _record(sequence_antigen=ANTIGEN)
    span = HCDR3Span.from_record(record)
    infiller = FixedLengthHCDR3Infiller(torch.nn.Identity(), tokenizer, max_length=15)

    ids, attention, positions, _, _ = infiller._encode_antibody_with_masked_hcdr3(
        record, span, proposed_length=6
    )
    assert ids.shape == attention.shape == (1, 15)
    assert positions == list(range(5, 11))

    with pytest.raises(ValueError, match="exceeds max_length"):
        infiller._encode_antibody_with_masked_hcdr3(record, span, proposed_length=7)
    with pytest.raises(ValueError, match="exceeds max_length"):
        infiller.infill(record, length=7, num_samples=1)  # refused before any model call


@pytest.mark.parametrize("method", ["infill", "guided_infill"])
@pytest.mark.parametrize("bad", INVALID_LENGTHS, ids=lambda value: repr(value))
def test_public_infill_rejects_an_invalid_length_before_any_work_begins(
    tokenizer, monkeypatch, method, bad
):
    """`int("4")` and `int(2.9)` used to turn a caller's mistake into a different
    design length (and `True` into 1) before the encoder's own check could see it."""
    model = _tiny_dual_stream(tokenizer)
    infiller = FixedLengthHCDR3Infiller(model, tokenizer, max_length=64)
    work: list[str] = []
    for name in ("_encode_antigen", "_encode_guidance_antigen", "_encode_antibody_with_masked_hcdr3"):
        monkeypatch.setattr(infiller, name, lambda *args, _name=name, **kwargs: work.append(_name))
    monkeypatch.setattr(model, "forward", lambda *args, **kwargs: work.append("forward"))

    with pytest.raises(ValueError, match="length"):
        getattr(infiller, method)(_record(sequence_antigen=ANTIGEN), length=bad, num_samples=1)

    assert work == [], "antigen / model work began for a length that should have been refused"


@pytest.mark.parametrize("method", ["infill", "guided_infill"])
def test_public_infill_accepts_the_default_and_numpy_integer_lengths(tokenizer, method):
    infiller = FixedLengthHCDR3Infiller(_tiny_dual_stream(tokenizer), tokenizer, max_length=64)
    record = _record(sequence_antigen=ANTIGEN)
    run = getattr(infiller, method)

    (default,) = run(record, num_samples=1)
    assert default.length == 4  # the record's own span width

    for length in (5, np.int64(5), np.int32(5)):
        (candidate,) = run(record, length=length, num_samples=1)
        assert candidate.length == 5 and type(candidate.length) is int
        assert len(candidate.generated_hcdr3) == 5
