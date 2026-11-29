"""Regression tests: synthetic negatives must not be observed positives (B03, B04).

Both collators build negatives by swapping a component between rows of ONE batch.
Each guarded only against the receiver's OWN component, so a batch holding two
positives that share one side -- one heavy chain with two light chains, or one
antibody with two antigens -- let each row swap into the other's observed positive
and label it 0. The scan reproduced both with two-row batches.

What the guard covers, and what it does not:

- It is BATCH-LOCAL. A combination observed elsewhere in the corpus is invisible to
  it, so none of these tests (or the code) claims corpus-wide absence.
- Identity is the tokenizer's: sequences compared upper-cased and stripped, because
  that is what the model sees. Antigens are additionally compared by alias-resolved
  target (`canonical_target_id`, falling back to `target_key`), the existing
  target-alias convention.
- Only strong binders are positives (`is_strong_binder`), unchanged.
- No held-out data is consulted; the guard reads only the batch it is given.
"""
from __future__ import annotations

from smallAntibodyGen.data.MLMCollator import (
    AntibodyAntigenCollator,
    AntibodyAntigenRealLabelCollator,
    MLMCollator,
    OASRecord,
)
from smallAntibodyGen.tokenizer import AminoAcidTokenizer

_TOKENIZER = AminoAcidTokenizer()
SEEDS = range(40)

H_A = "EVQLVESGGGLVQPGGSLRL"
H_B = "QVQLQESGPGLVKPSETLSL"
H_C = "DVQLVESGGGLVKPGGSLKL"
L_1 = "DIQMTQSPSSLSASVGDRVT"
L_2 = "EIVLTQSPGTLSLSPGERAT"
L_3 = "QSALTQPASVSGSPGQSITI"
L_4 = "SYELTQPPSVSVSPGQTASI"


# --------------------------------------------------------------------------- #
# B03: shuffled VH/VL pairs
# --------------------------------------------------------------------------- #
def _pair(heavy: str, light: str, **overrides) -> OASRecord:
    fields = dict(
        sequence=heavy, locus="PAIRED", chain_group="paired", split="train",
        length=len(heavy) + len(light), sequence_heavy=heavy, sequence_light=light,
        heavy_locus="IGH", light_locus="IGK", is_paired=True,
    )
    fields.update(overrides)
    return OASRecord(**fields)


def _pair_collator(seed: int, probability: float = 1.0) -> MLMCollator:
    return MLMCollator(
        tokenizer=_TOKENIZER, max_length=96, hcdr3_span_probability=0.0,
        shuffle_pair_probability=probability, rng_seed=seed,
    )


def _norm(sequence: str | None) -> str:
    return (sequence or "").upper().strip()


def _observed_pairs(rows: list[OASRecord]) -> set[tuple[str, str]]:
    return {(_norm(r.sequence_heavy), _norm(r.sequence_light)) for r in rows}


def test_shared_heavy_with_two_lights_is_never_swapped_into_the_sibling_pair():
    """The audited reproduction: (H, L1) and (H, L2) both swapped to observed positives."""
    rows = [_pair(H_A, L_1), _pair(H_A, L_2)]
    for seed in SEEDS:
        effective, labels, mask = _pair_collator(seed)._build_pairing_batch(rows)
        assert labels == [1, 1], f"seed {seed}: an observed positive was labeled 0"
        assert mask == [True, True]
        assert [(r.sequence_heavy, r.sequence_light) for r in effective] == [
            (H_A, L_1), (H_A, L_2)
        ]


def test_no_donor_keeps_every_row_native_even_with_many_lights_on_one_heavy():
    rows = [_pair(H_A, L_1), _pair(H_A, L_2), _pair(H_A, L_3)]
    for seed in SEEDS:
        effective, labels, _ = _pair_collator(seed)._build_pairing_batch(rows)
        assert labels == [1, 1, 1]
        assert [r.sequence_light for r in effective] == [L_1, L_2, L_3]


def test_every_negative_in_a_mixed_batch_is_an_unobserved_combination():
    """Two heavies sharing lights across rows: no label-0 row may equal any native pair."""
    rows = [
        _pair(H_A, L_1), _pair(H_A, L_2),
        _pair(H_B, L_3), _pair(H_B, L_1),
        _pair(H_C, L_4), _pair(H_C, L_2),
    ]
    observed = _observed_pairs(rows)
    negatives = 0
    for seed in SEEDS:
        effective, labels, mask = _pair_collator(seed, probability=0.7)._build_pairing_batch(rows)
        assert mask == [True] * 6
        for row, native, label in zip(effective, rows, labels):
            if label == 1:
                assert (row.sequence_heavy, row.sequence_light) == (
                    native.sequence_heavy, native.sequence_light
                )
                continue
            negatives += 1
            assert row.sequence_heavy == native.sequence_heavy, "only the light chain may change"
            assert (_norm(row.sequence_heavy), _norm(row.sequence_light)) not in observed, (
                f"seed {seed}: negative {row.sequence_heavy[:4]}/{row.sequence_light[:4]} "
                "is an observed positive"
            )
    assert negatives > 0, "the fixture never produced a negative, so nothing was checked"


def test_a_donor_that_exists_only_outside_the_shared_heavy_is_still_used():
    """Rows 0/1 share a heavy chain; only row 2's light is unobserved with it."""
    rows = [_pair(H_A, L_1), _pair(H_A, L_2), _pair(H_B, L_3)]
    seen_receivers = set()
    for seed in SEEDS:
        effective, labels, _ = _pair_collator(seed)._build_pairing_batch(rows)
        for index in (0, 1):
            if labels[index] == 0:
                seen_receivers.add(index)
                assert effective[index].sequence_light == L_3
    assert seen_receivers == {0, 1}, "true distinct negatives were no longer produced"


def test_distinct_pairs_still_produce_negatives_with_the_donors_light_metadata():
    rows = [
        _pair(H_A, L_1, light_locus="IGK"),
        _pair(H_B, L_2, light_locus="IGL"),
        _pair(H_C, L_3, light_locus="IGK"),
        _pair(H_A + "W", L_4, light_locus="IGL"),
    ]
    produced = 0
    for seed in SEEDS:
        effective, labels, _ = _pair_collator(seed)._build_pairing_batch(rows)
        for row, native, label in zip(effective, rows, labels):
            if label == 0:
                produced += 1
                donor = next(r for r in rows if r.sequence_light == row.sequence_light)
                assert row.light_locus == donor.light_locus
                assert row.sequence_light != native.sequence_light
    assert produced > 0


def test_case_and_whitespace_aliases_of_a_light_chain_are_the_same_light():
    """The tokenizer upper-cases and strips, so these two lights are one chain."""
    rows = [_pair(H_A, L_1), _pair(H_B, "  " + L_1.lower() + "\n")]
    for seed in SEEDS:
        _, labels, _ = _pair_collator(seed)._build_pairing_batch(rows)
        assert labels == [1, 1]


def test_case_alias_of_a_shared_heavy_is_the_same_heavy():
    """(H, L2) is observed on row 1 under an alias of H, so row 0 cannot become it."""
    rows = [_pair(H_A, L_1), _pair(" " + H_A.lower(), L_2)]
    for seed in SEEDS:
        _, labels, _ = _pair_collator(seed)._build_pairing_batch(rows)
        assert labels == [1, 1]


def test_duplicate_rows_have_no_distinct_light_to_swap():
    rows = [_pair(H_A, L_1), _pair(H_A, L_1), _pair(H_A, L_1)]
    for seed in SEEDS:
        effective, labels, _ = _pair_collator(seed)._build_pairing_batch(rows)
        assert labels == [1, 1, 1]
        assert all(r.sequence_light == L_1 for r in effective)


def test_collator_output_for_a_shared_heavy_batch_carries_no_pair_negative():
    rows = [_pair(H_A, L_1), _pair(H_A, L_2)]
    for seed in SEEDS:
        batch = _pair_collator(seed)(rows)
        assert batch["pair_labels"].tolist() == [1, 1]
        assert batch["pair_mask"].tolist() == [True, True]


# --------------------------------------------------------------------------- #
# B04: shuffled antigens
# --------------------------------------------------------------------------- #
AG_1 = "MKTIIALSYIFCLVFADYKD"
AG_2 = "ACDEFGHIKLMNPQRSTVWY"
AG_3 = "GSHMTEYKLVVVGAGGVGKS"
AG_4 = "PQRSTVWYACDEFGHIKLMN"


def _binder(
    heavy: str,
    antigen: str,
    target: str,
    *,
    light: str | None = None,
    canonical: str | None = None,
    record_id: str | None = None,
    strong: bool = True,
    binder_label: int | None = None,
) -> OASRecord:
    return OASRecord(
        sequence=heavy, locus="PAIRED_ANTIGEN", chain_group="paired_antigen", split="train",
        length=len(heavy) + len(light or ""), sequence_heavy=heavy, sequence_light=light,
        heavy_locus="IGH", light_locus="IGK" if light else None, is_paired=bool(light),
        sequence_antigen=antigen, is_strong_binder=strong, binder_label=binder_label,
        target_key=target, canonical_target_id=canonical or target,
        record_id=record_id or f"{target}:{heavy[:3]}",
    )


def _antigen_collator(seed: int, probability: float = 1.0) -> AntibodyAntigenCollator:
    return AntibodyAntigenCollator(
        tokenizer=_TOKENIZER, max_length=96, hcdr3_span_probability=0.0,
        shuffle_antigen_probability=probability, rng_seed=seed,
    )


def _antibody(record: OASRecord) -> tuple[str, str]:
    heavy, light = _norm(record.sequence_heavy), _norm(record.sequence_light)
    return (heavy, light) if heavy and light else (_norm(record.sequence), "")


def test_one_antibody_with_two_antigens_is_never_swapped_into_its_sibling_positive():
    """The audited reproduction, here with the same heavy on both strong binders."""
    rows = [_binder(H_A, AG_1, "uniprot:p1"), _binder(H_A, AG_2, "uniprot:p2")]
    for probability in (1.0, 0.5):  # 0.5 also reaches the lone-negative feasibility probe
        for seed in SEEDS:
            effective, labels, mask, shuffled = _antigen_collator(
                seed, probability
            )._build_antibody_antigen_batch(rows)
            assert labels == [1, 1], f"seed {seed}: an observed positive was labeled 0"
            assert mask == [True, True]
            assert shuffled == [False, False]
            assert [r.sequence_antigen for r in effective] == [AG_1, AG_2]


def test_a_paired_antibody_is_identified_by_heavy_and_light_together():
    """Same heavy, different light: two antibodies, so the antigens may be exchanged."""
    rows = [
        _binder(H_A, AG_1, "uniprot:p1", light=L_1),
        _binder(H_A, AG_2, "uniprot:p2", light=L_2),
    ]
    produced = 0
    for seed in SEEDS:
        _, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        produced += sum(shuffled)
        assert labels == [0, 0] if all(shuffled) else labels == [1, 1]
    assert produced > 0

    same_pair = [
        _binder(H_A, AG_1, "uniprot:p1", light=L_1),
        _binder(H_A, AG_2, "uniprot:p2", light=L_1),
    ]
    for seed in SEEDS:
        _, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(same_pair)
        assert labels == [1, 1] and shuffled == [False, False]


def test_every_negative_in_a_mixed_batch_is_an_unobserved_antibody_antigen_combination():
    rows = [
        _binder(H_A, AG_1, "uniprot:p1"),
        _binder(H_A, AG_2, "uniprot:p2"),
        _binder(H_B, AG_3, "uniprot:p3"),
        _binder(H_B, AG_1, "uniprot:p1", record_id="other-p1"),
        _binder(H_C, AG_4, "uniprot:p4"),
    ]
    observed = {(_antibody(r), _norm(r.sequence_antigen)) for r in rows}
    negatives = 0
    for seed in SEEDS:
        effective, labels, _, shuffled = _antigen_collator(
            seed, probability=0.8
        )._build_antibody_antigen_batch(rows)
        for row, native, label, was_shuffled in zip(effective, rows, labels, shuffled):
            assert (label == 0) == was_shuffled
            if not was_shuffled:
                assert row.sequence_antigen == native.sequence_antigen
                continue
            negatives += 1
            assert _antibody(row) == _antibody(native), "only the antigen may change"
            assert (_antibody(row), _norm(row.sequence_antigen)) not in observed, (
                f"seed {seed}: {native.target_key} -> {row.target_key} is an observed positive"
            )
    assert negatives > 0, "the fixture never produced a negative, so nothing was checked"


def test_distinct_antibodies_still_exchange_antigens():
    rows = [
        _binder(H_A, AG_1, "uniprot:p1"),
        _binder(H_B, AG_2, "uniprot:p2"),
        _binder(H_C, AG_3, "uniprot:p3"),
    ]
    produced = 0
    for seed in SEEDS:
        effective, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        for row, native, label, was_shuffled in zip(effective, rows, labels, shuffled):
            if was_shuffled:
                produced += 1
                assert label == 0 and row.sequence_antigen != native.sequence_antigen
    assert produced > 0


def test_a_target_alias_of_an_observed_positive_is_not_a_donor():
    """
    Row 0's antibody is observed on target P2 (row 1). Row 2 is another antibody
    whose antigen is a DIFFERENT construct of that same target (distinct sequence,
    distinct legacy key, same canonical id), so handing row 0 that antigen would
    recreate a known positive. Only the alias-resolved target can rule it out.
    """
    rows = [
        _binder(H_A, AG_1, "uniprot:p1"),
        _binder(H_A, AG_2, "uniprot:p2"),
        _binder(H_B, AG_3, "pdb:3abc", canonical="uniprot:p2"),
    ]
    for seed in SEEDS:
        effective, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        assert shuffled[0] is False and labels[0] == 1
        assert effective[0].sequence_antigen == AG_1


def test_a_case_or_whitespace_alias_of_an_observed_antigen_is_not_a_donor():
    rows = [
        _binder(H_A, AG_1, "uniprot:p1"),
        _binder(H_A, AG_2, "uniprot:p2"),
        _binder(H_B, " " + AG_2.lower() + "\n", "uniprot:p9"),
    ]
    for seed in SEEDS:
        effective, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        assert shuffled[0] is False and labels[0] == 1
        assert effective[0].sequence_antigen == AG_1


def test_a_case_alias_of_the_antibody_is_the_same_antibody():
    rows = [
        _binder(H_A, AG_1, "uniprot:p1"),
        _binder(" " + H_A.lower(), AG_2, "uniprot:p2"),
    ]
    for seed in SEEDS:
        _, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        assert labels == [1, 1] and shuffled == [False, False]


def test_duplicate_records_have_no_distinct_antigen_to_swap():
    rows = [_binder(H_A, AG_1, "uniprot:p1", record_id=f"dup{i}") for i in range(3)]
    for seed in SEEDS:
        _, labels, _, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        assert labels == [1, 1, 1] and shuffled == [False, False, False]


def test_a_non_strong_binder_is_neither_a_positive_nor_a_donor():
    """Strong-binder gating is unchanged: row 1 is outside the compatibility task."""
    rows = [
        _binder(H_A, AG_1, "uniprot:p1"),
        _binder(H_A, AG_2, "uniprot:p2", strong=False, binder_label=0),
        _binder(H_B, AG_3, "uniprot:p3"),
    ]
    produced = 0
    for seed in SEEDS:
        effective, labels, mask, shuffled = _antigen_collator(seed)._build_antibody_antigen_batch(rows)
        assert mask == [True, False, True]
        assert shuffled[1] is False and effective[1].sequence_antigen == AG_2
        for index in (0, 2):
            if shuffled[index]:
                produced += 1
                assert effective[index].sequence_antigen == (AG_3 if index == 0 else AG_1)
    assert produced > 0


def test_batch_output_for_a_shared_antibody_batch_carries_no_antigen_negative():
    rows = [_binder(H_A, AG_1, "uniprot:p1"), _binder(H_A, AG_2, "uniprot:p2")]
    for seed in SEEDS:
        batch = _antigen_collator(seed)(rows)
        assert batch["compatibility_labels"].tolist() == [1, 1]
        assert batch["is_shuffled_antigen"].tolist() == [False, False]
        assert batch["target_keys"] == ["uniprot:p1", "uniprot:p2"]


def test_real_label_collator_still_takes_its_labels_from_binder_label():
    """The explicit-label override is a separate path and must be untouched."""
    rows = [
        _binder(H_A, AG_1, "uniprot:p1", binder_label=1),
        _binder(H_A, AG_2, "uniprot:p2", binder_label=0, strong=False),
    ]
    collator = AntibodyAntigenRealLabelCollator(
        tokenizer=_TOKENIZER, max_length=96, hcdr3_span_probability=0.0,
        shuffle_antigen_probability=1.0, rng_seed=7,
    )
    batch = collator(rows)
    assert batch["compatibility_labels"].tolist() == [1, 0]
    assert batch["compatibility_mask"].tolist() == [True, True]
    assert batch["is_shuffled_antigen"].tolist() == [False, False]
    assert batch["target_keys"] == ["uniprot:p1", "uniprot:p2"]
