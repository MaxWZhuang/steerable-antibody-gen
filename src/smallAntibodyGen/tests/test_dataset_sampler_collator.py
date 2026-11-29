from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from smallAntibodyGen.data.MLMCollator import (
    AntibodyAntigenCollator,
    AntibodyAntigenRealLabelCollator,
    ChainLengthBucketBatchSampler,
    MLMCollator,
    OASSequenceDataset
)
from smallAntibodyGen.tokenizer import AminoAcidTokenizer


def make_processed_record(tokenizer, sequence, locus, chain_group, split="train", cdr3_aa=None, cdr3_start_aa=None, cdr3_end_aa=None):
    token_ids = tokenizer.encode_sequence(sequence, locus=locus, max_length=192)
    return {
        "sequence": sequence,
        "token_ids": token_ids,
        "locus": locus,
        "chain_group": chain_group,
        "split": split,
        "length": len(sequence),
        "token_length": len(token_ids),
        "cdr3_aa": cdr3_aa,
        "cdr3_start_aa": cdr3_start_aa,
        "cdr3_end_aa": cdr3_end_aa,
        "v_call": None,
        "d_call": None,
        "j_call": None,
        "redundancy": 1,
        "source_file": "tiny.csv.gz",
        "metadata": {},
    }


def make_processed_pair_record(
    heavy_sequence,
    light_sequence,
    heavy_locus="IGH",
    light_locus="IGK",
    split="train",
    cdr3_aa_heavy=None,
    cdr3_start_aa_heavy=None,
    cdr3_end_aa_heavy=None,
):
    return {
        "pair_id": "pair-1",
        "is_paired": True,
        "sequence": heavy_sequence,
        "sequence_heavy": heavy_sequence,
        "sequence_light": light_sequence,
        "heavy_locus": heavy_locus,
        "light_locus": light_locus,
        "locus": "PAIRED",
        "chain_group": "paired",
        "split": split,
        "length": len(heavy_sequence) + len(light_sequence),
        "token_length": len(heavy_sequence) + len(light_sequence) + 5,
        "cdr3_aa_heavy": cdr3_aa_heavy,
        "cdr3_start_aa_heavy": cdr3_start_aa_heavy,
        "cdr3_end_aa_heavy": cdr3_end_aa_heavy,
        "cdr3_aa_light": None,
        "cdr3_start_aa_light": None,
        "cdr3_end_aa_light": None,
        "metadata": {},
        "source_file": "tiny_paired.csv.gz",
    }


def make_processed_antibody_antigen_record(
    heavy_sequence,
    antigen_sequence,
    *,
    light_sequence=None,
    split="train",
    dataset="asd-test",
    affinity_type="bool",
    affinity_raw="1.0",
    processed_measurement_raw="1.0",
    processed_measurement_float=1.0,
    binder_label=1,
    is_strong_binder=None,
    target_key="uniprot:p12345",
    record_id="antigen-1",
):
    record = {
        "record_id": record_id,
        "sequence": heavy_sequence,
        "sequence_heavy": heavy_sequence,
        "sequence_light": light_sequence,
        "sequence_antigen": antigen_sequence,
        "locus": "PAIRED_ANTIGEN",
        "chain_group": "paired_antigen",
        "split": split,
        "length": len(heavy_sequence) + len(light_sequence or ""),
        "target_key": target_key,
        "target_name": "test_target",
        "target_pdb": "1abc",
        "target_uniprot": "P12345",
        "dataset": dataset,
        "confidence": "very_high",
        "affinity_type": affinity_type,
        "affinity_raw": affinity_raw,
        "processed_measurement_raw": processed_measurement_raw,
        "processed_measurement_float": processed_measurement_float,
        "binder_label": binder_label,
        "is_nanobody": light_sequence is None,
        "scfv": False,
        "cdr3_aa_heavy": "CARDRST",
        "cdr3_start_aa_heavy": 10,
        "cdr3_end_aa_heavy": 17,
        "cdr3_aa_light": "QQYNSY" if light_sequence else None,
        "cdr3_start_aa_light": 20 if light_sequence else None,
        "cdr3_end_aa_light": 26 if light_sequence else None,
        "heavy_locus": "IGH",
        "light_locus": "IGK" if light_sequence else None,
        "is_paired": bool(light_sequence),
        "metadata": {},
        "source_file": "tiny_antigen.parquet",
    }
    if is_strong_binder is not None:
        record["is_strong_binder"] = is_strong_binder
    return record


def test_dataset_loads_and_filters_by_split(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_record(tokenizer, "CARDRST", "IGH", "heavy", split="train"),
        make_processed_record(tokenizer, "QQYNSY", "IGK", "light", split="val"),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", records)

    train_ds = OASSequenceDataset(data_path, split="train")
    val_ds = OASSequenceDataset(data_path, split="val")

    assert len(train_ds) == 1
    assert len(val_ds) == 1
    assert train_ds[0].chain_group == "heavy"
    assert val_ds[0].chain_group == "light"


def test_dataset_loads_antibody_antigen_fields_without_breaking_existing_schema(
    tmp_path: Path,
    write_processed_jsonl_gz,
):
    records = [
        make_processed_antibody_antigen_record(
            heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
            light_sequence=None,
            antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
        ),
        make_processed_antibody_antigen_record(
            heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
            light_sequence="DIQMTQSPSSLSASVGDRVTITCQASQDINNYLNWYQQKPGKAPKLLIY",
            antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
            split="val",
            binder_label=0,
            is_strong_binder=False,
        ),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen.jsonl.gz", records)

    train_ds = OASSequenceDataset(data_path, split="train")
    val_ds = OASSequenceDataset(data_path, split="val")

    train_record = train_ds[0]
    val_record = val_ds[0]

    assert train_record.sequence_antigen == "MKTIIALSYIFCLVFADYKDDDDK"
    assert train_record.target_key == "uniprot:p12345"
    assert train_record.dataset_name == "asd-test"
    assert train_record.binder_label == 1
    assert train_record.is_strong_binder is True
    assert train_record.affinity_family == "binary_binding"
    assert train_record.affinity_strength_label == 1
    assert train_record.affinity_strength_score == 1.0
    assert train_record.is_nanobody is True
    assert train_record.is_paired is False

    assert val_record.sequence_light is not None
    assert val_record.sequence_antigen == "ACDEFGHIKLMNPQRSTVWY"
    assert val_record.binder_label == 0
    assert val_record.is_strong_binder is False
    assert val_record.affinity_family == "binary_binding"
    assert val_record.affinity_strength_label == 0
    assert val_record.is_nanobody is False
    assert val_record.is_paired is True


def test_dataset_derives_bool_and_kd_threshold_affinity_strength_annotations(
    tmp_path: Path,
    write_processed_jsonl_gz,
):
    kd_strong = make_processed_antibody_antigen_record(
        heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
        light_sequence=None,
        antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
        dataset="flab-test",
        affinity_type="kd",
        affinity_raw="1e-10",
        processed_measurement_raw="1e-10",
        processed_measurement_float=1e-10,
        binder_label=None,
    )
    kd_not_strong = make_processed_antibody_antigen_record(
        heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVT",
        light_sequence=None,
        antigen_sequence="MKTIIALSYIFCLVFADYKDDDDA",
        dataset="flab-test",
        affinity_type="kd",
        affinity_raw="1e-8",
        processed_measurement_raw="1e-8",
        processed_measurement_float=1e-8,
        binder_label=None,
    )
    neg_log_kd_strong = make_processed_antibody_antigen_record(
        heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
        light_sequence=None,
        antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
        dataset="flab-test",
        affinity_type="-log KD",
        affinity_raw="9.5",
        processed_measurement_raw="9.5",
        processed_measurement_float=9.5,
        binder_label=None,
    )
    neg_log_kd_not_strong = make_processed_antibody_antigen_record(
        heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVG",
        light_sequence=None,
        antigen_sequence="ACDEFGHIKLMNPQRSTVWF",
        dataset="flab-test",
        affinity_type="-log KD",
        affinity_raw="8.5",
        processed_measurement_raw="8.5",
        processed_measurement_float=8.5,
        binder_label=None,
    )
    fuzzy_high = make_processed_antibody_antigen_record(
        heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVY",
        light_sequence=None,
        antigen_sequence="ACDEFGHIKLMNPQRSTVWG",
        dataset="buzz-test",
        affinity_type="fuzzy",
        affinity_raw="h",
        processed_measurement_raw="h",
        processed_measurement_float=None,
        binder_label=None,
        is_strong_binder=False,
    )
    records = [kd_strong, kd_not_strong, neg_log_kd_strong, neg_log_kd_not_strong, fuzzy_high]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen_affinity.jsonl.gz", records)

    ds = OASSequenceDataset(data_path, split="train")
    kd_records = [record for record in ds.records if record.affinity_type == "kd"]
    assert kd_records[0].affinity_family == "ranking_regression"
    assert kd_records[0].affinity_strength_label == 1
    assert kd_records[0].affinity_strength_score == 10.0
    assert kd_records[1].affinity_strength_label is None
    assert kd_records[1].affinity_strength_score == 8.0

    neg_log_records = [record for record in ds.records if record.affinity_type == "-log KD"]
    assert neg_log_records[0].affinity_strength_label == 1
    assert neg_log_records[0].affinity_strength_score == 9.5
    assert neg_log_records[1].affinity_strength_label is None
    assert neg_log_records[1].affinity_strength_score == 8.5

    fuzzy_record = next(record for record in ds.records if record.affinity_type == "fuzzy")
    assert fuzzy_record.affinity_family == "unknown"
    assert fuzzy_record.affinity_strength_label is None
    assert fuzzy_record.affinity_strength_score is None


def test_sampler_batches_are_chain_homogeneous_and_length_bucketed(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    """Batch encoded lengths, not raw residues; emit each loaded row exactly once.

    Four and five residues share a raw-length bucket, but their seven/eight
    tokens straddle its edge. Five and eight residues do the opposite. These
    hand-enumerated buckets cannot pass if the sampler is empty or uses raw length.
    """
    records = [
        make_processed_record(tokenizer, "A" * 4, "IGH", "heavy"),
        make_processed_record(tokenizer, "A" * 5, "IGH", "heavy"),
        make_processed_record(tokenizer, "A" * 8, "IGH", "heavy"),
        make_processed_record(tokenizer, "C" * 5, "IGK", "light"),
        make_processed_record(tokenizer, "C" * 8, "IGK", "light"),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    sampler = ChainLengthBucketBatchSampler(
        ds,
        batch_size=2,
        bucket_width=8,
        drop_last=False,
        seed=42,
    )

    batches = list(sampler)
    assert Counter(i for batch in batches for i in batch) == Counter(range(5))
    assert len(sampler) == len(batches) == 3
    assert {frozenset(batch) for batch in batches} == {
        frozenset({0}), frozenset({1, 2}), frozenset({3, 4}),
    }


def _sampler_population():
    # Four distinct (chain, token bucket) populations have 5, 3, 2 and 1 rows.
    # The sampler only needs these record fields; no tokenizer or model is involved.
    specifications = [("heavy", 10, 7)] * 5 + [("heavy", 18, 15)] * 3
    specifications += [("light", 10, 7)] * 2 + [("paired", 10, 5)]
    return SimpleNamespace(records=[
        SimpleNamespace(chain_group=chain, token_length=tokens, length=residues)
        for chain, tokens, residues in specifications
    ])


@pytest.mark.parametrize("drop_last, expected_batches, expected_rows", [
    (False, 7, (5, 3, 2, 1)),
    (True, 4, (4, 2, 2, 0)),
])
def test_sampler_counts_and_drop_last_preserve_the_expected_population(
    drop_last, expected_batches, expected_rows
):
    """Drop only each bucket's residual, never duplicate rows or merge residuals.

    With batches of two, populations 5/3/2/1 require 3/2/1/1 batches, or
    2/1/1/0 when dropping residuals. Which shuffled rows are dropped is unspecified.
    """
    sampler = ChainLengthBucketBatchSampler(
        _sampler_population(), batch_size=2, bucket_width=8,
        drop_last=drop_last, seed=17,
    )
    assert len(sampler) == expected_batches
    batches = list(sampler)
    assert len(batches) == expected_batches
    emitted = Counter(i for batch in batches for i in batch)
    assert all(count == 1 for count in emitted.values()), "a training row was repeated"
    assert set(emitted) <= set(range(11)), "sampler invented an index"
    populations = [set(range(5)), set(range(5, 8)), {8, 9}, {10}]
    assert tuple(sum(emitted[i] for i in group) for group in populations) == expected_rows
    if not drop_last:
        assert emitted == Counter(range(11))
    for batch in batches:
        assert 1 <= len(batch) <= 2
        if drop_last:
            assert len(batch) == 2
        assert any(set(batch) <= group for group in populations)


def test_sampler_epoch_shuffle_is_reproducible_without_changing_membership():
    """Epoch changes can reorder batches, while a repeated seed/epoch replays them.

    Compare observable orders without pinning random.Random's exact permutation.
    Completeness is checked independently at every epoch.
    """
    dataset = _sampler_population()
    first = ChainLengthBucketBatchSampler(dataset, batch_size=2, seed=47)
    second = ChainLengthBucketBatchSampler(dataset, batch_size=2, seed=47)
    initial = list(first)
    assert initial == list(first) == list(second)
    orders = [initial]
    for epoch in (1, 2):
        first.set_epoch(epoch)
        second.set_epoch(epoch)
        current = list(first)
        assert current == list(second)
        orders.append(current)
    for batches in orders:
        assert Counter(i for batch in batches for i in batch) == Counter(range(11))
        assert len(batches) == 7
    assert any(order != initial for order in orders[1:]), "set_epoch never changed the shuffle"
    first.set_epoch(0)
    assert list(first) == initial


def test_collator_returns_expected_shapes(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_record(tokenizer, "CARDRST", "IGH", "heavy"),
        make_processed_record(tokenizer, "QQYNSY", "IGK", "light"),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert {
        "input_ids",
        "attention_mask",
        "labels",
        "pair_labels",
        "pair_mask",
        "affinity_strength_labels",
        "affinity_strength_mask",
        "affinity_strength_scores",
        "affinity_strength_score_mask",
        "affinity_family_ids",
        "hcdr3_target_mask",
        "hcdr3_token_start",
        "hcdr3_token_end",
        "hcdr3_valid_mask",
        "hcdr3_original",
    }.issubset(batch.keys())
    assert batch["input_ids"].shape == batch["attention_mask"].shape == batch["labels"].shape
    assert batch["input_ids"].dtype == torch.long
    assert batch["attention_mask"].dtype == torch.long
    assert batch["labels"].dtype == torch.long
    assert batch["affinity_strength_labels"].dtype == torch.long
    assert batch["affinity_strength_mask"].dtype == torch.bool
    assert batch["affinity_strength_scores"].dtype == torch.float32
    assert batch["affinity_strength_score_mask"].dtype == torch.bool
    assert batch["affinity_family_ids"].dtype == torch.long


def test_collator_never_targets_special_positions(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_record(tokenizer, "CARDRST", "IGH", "heavy"),
        make_processed_record(tokenizer, "QQYNSY", "IGK", "light"),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=1.0,
        hcdr3_span_probability=0.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    for i, record in enumerate([ds[0], ds[1]]):
        token_len = record.token_length
        labels = batch["labels"][i]

        # [CLS] and chain token
        assert labels[0].item() == -100
        assert labels[1].item() == -100

        # [EOS]
        assert labels[token_len - 1].item() == -100

        # padding (if any)
        for j in range(token_len, labels.size(0)):
            assert labels[j].item() == -100


def test_hcdr3_masking_hits_hcdr3_positions(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    sequence = "AAAAABCDEFGHIIII"
    cdr3 = "ABCDEFGH"
    record = make_processed_record(
        tokenizer,
        sequence=sequence,
        locus="IGH",
        chain_group="heavy",
        cdr3_aa=cdr3,
        cdr3_start_aa=4,
        cdr3_end_aa=12,
    )
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", [record])
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=1.0,
        hcdr3_span_min=3,
        hcdr3_span_max=3,
        rng_seed=42,
    )
    batch = collator([ds[0]])
    labels = batch["labels"][0]

    hcdr3_token_positions = set(range(2 + 4, 2 + 12))
    targeted_positions = {j for j, v in enumerate(labels.tolist()) if v != -100}

    assert len(hcdr3_token_positions.intersection(targeted_positions)) > 0


def test_full_span_hcdr3_masking_masks_all_and_only_hcdr3_positions(
    tmp_path: Path,
    tokenizer,
    write_processed_jsonl_gz,
):
    sequence = "AAAAABCDEFGHIIII"
    cdr3 = "ABCDEFGH"
    record = make_processed_record(
        tokenizer,
        sequence=sequence,
        locus="IGH",
        chain_group="heavy",
        cdr3_aa=cdr3,
        cdr3_start_aa=4,
        cdr3_end_aa=12,
    )
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", [record])
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        hcdr3_mask_mode="full_span",
        mask_replacement_strategy="always_mask",
        rng_seed=42,
    )
    batch = collator([ds[0]])
    labels = batch["labels"][0]
    input_ids = batch["input_ids"][0]

    hcdr3_token_positions = set(range(2 + 4, 2 + 12))
    targeted_positions = {j for j, v in enumerate(labels.tolist()) if v != -100}

    assert targeted_positions == hcdr3_token_positions
    assert batch["hcdr3_target_mask"][0].nonzero().flatten().tolist() == sorted(hcdr3_token_positions)
    assert batch["hcdr3_valid_mask"].tolist() == [True]
    assert batch["hcdr3_token_start"].tolist() == [6]
    assert batch["hcdr3_token_end"].tolist() == [14]
    assert batch["hcdr3_original"] == [cdr3]
    for pos in hcdr3_token_positions:
        assert input_ids[pos].item() == tokenizer.mask_id
    # Target locations alone do not establish what the model is learning: the
    # labels must be the original residues, and the unmasked scaffold must survive.
    assert [labels[pos].item() for pos in sorted(hcdr3_token_positions)] == [
        tokenizer.token_to_id[aa] for aa in cdr3
    ]
    expected_tokens = ["[CLS]", "[IGH]", *sequence[:4], *(["[MASK]"] * 8), *sequence[12:], "[EOS]"]
    assert input_ids.tolist() == [tokenizer.token_to_id[token] for token in expected_tokens]


def test_full_span_hcdr3_masking_uses_heavy_offsets_for_paired_records(
    tmp_path: Path,
    tokenizer,
    write_processed_jsonl_gz,
):
    heavy_sequence = "HHHHCARDRSTYYYY"
    light_sequence = "QQYNSYPWTFGQGTK"
    record = make_processed_pair_record(
        heavy_sequence,
        light_sequence,
        cdr3_aa_heavy="CARDRST",
        cdr3_start_aa_heavy=4,
        cdr3_end_aa_heavy=11,
    )
    data_path = write_processed_jsonl_gz(tmp_path / "paired.jsonl.gz", [record])
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=96,
        mask_probability=0.15,
        hcdr3_mask_mode="full_span",
        mask_replacement_strategy="always_mask",
        rng_seed=42,
    )
    batch = collator([ds[0]])
    labels = batch["labels"][0]

    expected_positions = set(range(2 + 4, 2 + 11))
    targeted_positions = {j for j, v in enumerate(labels.tolist()) if v != -100}
    sep_position = 2 + len(heavy_sequence)

    assert targeted_positions == expected_positions
    assert max(targeted_positions) < sep_position
    assert batch["input_ids"][0, sep_position].item() == tokenizer.sep_id
    assert [labels[pos].item() for pos in sorted(expected_positions)] == [
        tokenizer.token_to_id[aa] for aa in "CARDRST"
    ]
    expected_tokens = (
        ["[CLS]", "[IGH]", *"HHHH", *(["[MASK]"] * 7), *"YYYY", "[SEP]", "[IGK]"]
        + list(light_sequence) + ["[EOS]"]
    )
    assert batch["input_ids"][0].tolist() == [tokenizer.token_to_id[token] for token in expected_tokens]


def test_attention_mask_matches_padding(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_record(tokenizer, "CARDRST", "IGH", "heavy"),
        make_processed_record(tokenizer, "QQY", "IGK", "light"),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "processed.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    for i, record in enumerate([ds[0], ds[1]]):
        token_len = record.token_length
        mask = batch["attention_mask"][i].tolist()
        assert mask[:token_len] == [1] * token_len
        assert mask[token_len:] == [0] * (len(mask) - token_len)


def test_sampler_groups_paired_records_by_paired_bucket(tmp_path: Path, write_processed_jsonl_gz):
    """Paired tokens include five specials: 195/197 share a bucket, 220 does not.

    Raw residue lengths 190/192 would wrongly separate the first two records.
    """
    records = [
        make_processed_pair_record("A" * 100, "C" * 90),
        make_processed_pair_record("A" * 101, "C" * 91),
        make_processed_pair_record("A" * 115, "C" * 100),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "paired.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    sampler = ChainLengthBucketBatchSampler(
        ds,
        batch_size=2,
        bucket_width=8,
        drop_last=False,
        seed=42,
    )

    batches = list(sampler)
    assert Counter(i for batch in batches for i in batch) == Counter(range(3))
    assert len(sampler) == len(batches) == 2
    assert {frozenset(batch) for batch in batches} == {frozenset({0, 1}), frozenset({2})}


def test_collator_can_shuffle_paired_examples(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_pair_record("H" * 10 + "AAAA", "L" * 10 + "CCCC", light_locus="IGK"),
        make_processed_pair_record("H" * 10 + "BBBB", "L" * 10 + "DDDD", light_locus="IGL"),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "paired.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.3,
        hcdr3_span_probability=0.0,
        shuffle_pair_probability=1.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert batch["pair_mask"].tolist() == [True, True]
    assert batch["pair_labels"].tolist() == [0, 0]
    assert batch["input_ids"].shape == batch["labels"].shape


def test_shuffled_negatives_are_in_batch_swaps_that_still_carry_mlm_targets(tokenizer):
    """
    Characterization of what a `pair_labels == 0` row actually IS, because the
    label alone invites two over-readings.

    1. The negative's light chain is another row's light chain from the SAME
       batch -- an unobserved pairing, not a measured incompatibility, and the
       donor pool is whatever the sampler happened to put in the batch.
    2. That row still contributes MLM targets. Residue recovery is supervised on
       a heavy chain and a light chain that were never partners, which is the
       open question recorded on `AntibodyMLM.compute_pair_loss`.

    Pinned as current behavior, not as a desirable property: if the recommended
    MLM-on-negatives ablation ever changes (2), this test is the place that says
    so out loud.
    """
    from smallAntibodyGen.data.MLMCollator import OASRecord

    lights = ["QQYNSYPWTFGQGTK", "AQYNSYPWTFGQGTA", "WQYNSYPWTFGQGTW", "YQYNSYPWTFGQGTY"]
    heavies = ["CARDRSTYWGQGTLV", "CVRDRSTYWGQGTLA", "CTRDRSTYWGQGTLC", "CQRDRSTYWGQGTLD"]
    records = [
        OASRecord(
            sequence=heavy, locus="PAIRED", chain_group="paired", split="train",
            length=len(heavy) + len(light), token_length=len(heavy) + len(light) + 5,
            sequence_heavy=heavy, sequence_light=light,
            heavy_locus="IGH", light_locus="IGK", is_paired=True,
        )
        for heavy, light in zip(heavies, lights)
    ]

    def collator():
        return MLMCollator(
            tokenizer=tokenizer,
            max_length=96,
            mask_probability=0.15,
            hcdr3_span_probability=0.0,
            shuffle_pair_probability=1.0,
            rng_seed=42,
        )

    effective, pair_labels, _ = collator()._build_pairing_batch(records)
    # The fixture must actually produce negatives, or nothing below is exercised.
    assert 0 in pair_labels, "fixture produced no shuffled rows"

    for index, (record, label) in enumerate(zip(effective, pair_labels)):
        if label == 1:
            continue
        assert record.sequence_heavy == heavies[index], "the heavy chain must be untouched"
        assert record.sequence_light in lights, "donor light chain came from outside the batch"
        assert record.sequence_light != lights[index], "a 'negative' kept its own light chain"

    batch = collator()(records)
    negatives = [i for i, label in enumerate(batch["pair_labels"].tolist()) if label == 0]
    assert negatives, "fixture produced no shuffled rows"
    supervised = sum(int((batch["labels"][i] != -100).sum()) for i in negatives)
    assert supervised > 0, "MLM is not supervised on shuffled rows"


def test_collator_returns_affinity_strength_tensors(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_antibody_antigen_record(
            heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
            light_sequence=None,
            antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
            affinity_type="bool",
            binder_label=1,
        ),
        make_processed_antibody_antigen_record(
            heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
            light_sequence=None,
            antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
            dataset="flab-test",
            affinity_type="kd",
            affinity_raw="1e-8",
            processed_measurement_raw="1e-8",
            processed_measurement_float=1e-8,
            binder_label=None,
            is_strong_binder=False,
        ),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen_batch.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = MLMCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert batch["affinity_strength_labels"].tolist() == [1, 0]
    assert batch["affinity_strength_mask"].tolist() == [True, False]
    assert batch["affinity_strength_score_mask"].tolist() == [True, True]
    assert batch["affinity_family_ids"].tolist() == [1, 3]


def test_antibody_antigen_collator_returns_dual_stream_batch(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_antibody_antigen_record(
            heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
            light_sequence=None,
            antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
            target_key="uniprot:p11111",
            record_id="antigen-1",
        ),
        make_processed_antibody_antigen_record(
            heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
            light_sequence=None,
            antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
            target_key="uniprot:p22222",
            record_id="antigen-2",
        ),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen_dual.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        shuffle_antigen_probability=0.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert {
        "antibody_input_ids",
        "antibody_attention_mask",
        "antibody_labels",
        "antigen_input_ids",
        "antigen_attention_mask",
        "compatibility_labels",
        "compatibility_mask",
        "is_shuffled_antigen",
        "record_ids",
        "target_keys",
        "dataset_names",
        "antibody_format_groups",
        "antigen_length_buckets",
    }.issubset(batch.keys())
    assert batch["antibody_input_ids"].shape == batch["antibody_attention_mask"].shape == batch["antibody_labels"].shape
    assert batch["antigen_input_ids"].shape == batch["antigen_attention_mask"].shape
    assert batch["compatibility_labels"].tolist() == [1, 1]
    assert batch["compatibility_mask"].tolist() == [True, True]
    assert batch["is_shuffled_antigen"].tolist() == [False, False]


def test_antibody_antigen_real_label_collator_uses_binder_labels_without_shuffling(
    tmp_path: Path,
    tokenizer,
    write_processed_jsonl_gz,
):
    records = [
        make_processed_antibody_antigen_record(
            heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
            light_sequence=None,
            antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
            target_key="uniprot:p11111",
            record_id="antigen-1",
            binder_label=1,
            is_strong_binder=True,
        ),
        make_processed_antibody_antigen_record(
            heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
            light_sequence=None,
            antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
            target_key="uniprot:p22222",
            record_id="antigen-2",
            binder_label=0,
            is_strong_binder=False,
        ),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen_real_labels.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = AntibodyAntigenRealLabelCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        shuffle_antigen_probability=1.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert batch["compatibility_mask"].tolist() == [True, True]
    assert batch["compatibility_labels"].tolist() == [1, 0]
    assert batch["is_shuffled_antigen"].tolist() == [False, False]
    assert batch["target_keys"] == ["uniprot:p11111", "uniprot:p22222"]


def test_antibody_antigen_collator_uses_configurable_shuffle_fraction(tmp_path: Path, tokenizer, write_processed_jsonl_gz):
    records = [
        make_processed_antibody_antigen_record(
            heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
            light_sequence=None,
            antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
            target_key="uniprot:p11111",
            record_id="antigen-1",
        ),
        make_processed_antibody_antigen_record(
            heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
            light_sequence=None,
            antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
            target_key="uniprot:p22222",
            record_id="antigen-2",
        ),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen_shuffle.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        shuffle_antigen_probability=1.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert batch["compatibility_mask"].tolist() == [True, True]
    assert batch["compatibility_labels"].tolist() == [0, 0]
    assert batch["is_shuffled_antigen"].tolist() == [True, True]
    assert batch["target_keys"][0] == "uniprot:p22222"
    assert batch["target_keys"][1] == "uniprot:p11111"


def test_antibody_antigen_collator_only_uses_strong_binders_for_compatibility(
    tmp_path: Path,
    tokenizer,
    write_processed_jsonl_gz,
):
    records = [
        make_processed_antibody_antigen_record(
            heavy_sequence="EVQLVESGGGLVQPGGSLRLSCAASGFTFSSYAMSWVRQAPGKGLEWVS",
            light_sequence=None,
            antigen_sequence="MKTIIALSYIFCLVFADYKDDDDK",
            target_key="uniprot:p11111",
            record_id="antigen-1",
            is_strong_binder=True,
        ),
        make_processed_antibody_antigen_record(
            heavy_sequence="QVQLQESGGGLVQAGGSLRLSCAASGFTFSSYAMGWFRQAPGKEREFVA",
            light_sequence=None,
            antigen_sequence="ACDEFGHIKLMNPQRSTVWY",
            target_key="uniprot:p22222",
            record_id="antigen-2",
            is_strong_binder=False,
            binder_label=0,
        ),
    ]
    data_path = write_processed_jsonl_gz(tmp_path / "antibody_antigen_strong_only.jsonl.gz", records)
    ds = OASSequenceDataset(data_path, split="train")

    collator = AntibodyAntigenCollator(
        tokenizer=tokenizer,
        max_length=64,
        mask_probability=0.15,
        hcdr3_span_probability=0.0,
        shuffle_antigen_probability=1.0,
        rng_seed=42,
    )
    batch = collator([ds[0], ds[1]])

    assert batch["compatibility_mask"].tolist() == [True, False]
    assert batch["compatibility_labels"].tolist() == [1, 0]
    assert batch["is_shuffled_antigen"].tolist() == [False, False]
