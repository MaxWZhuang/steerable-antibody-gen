"""Scientific contracts for the frozen ranking/sensitivity benchmark."""
from __future__ import annotations

from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
import torch

from smallAntibodyGen.evaluation.contrasts import (
    build_manifest, concordance, digest, heavy_context, load_json, save_json, verify_manifest,
)
from smallAntibodyGen.evaluation.contrast_exposure import audit_exposure, stage_eligible, variant_identity
from smallAntibodyGen.evaluation.contrast_scoring import group_record, score_manifest
from smallAntibodyGen.evaluation.contrast_statistics import verify_scores
from smallAntibodyGen.infill.hcdr3 import FixedLengthHCDR3Infiller, HCDR3Span, encode_masked_hcdr3_ids
from smallAntibodyGen.tokenizer import AminoAcidTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "scripts"))
from hcdr3_contrast_compare import compare_scores


def row(cdr3="AA", value=1.0, *, target="one", light="", prefix="MCC", antigen="AAAA", **extra):
    result = dict(record_id=f"{target}/{prefix}/{cdr3}/{value}/{light}", target=target,
                  sequence_heavy=prefix + cdr3 + "WG", sequence_light=light,
                  sequence_antigen=antigen, cdr3_aa_heavy=cdr3,
                  cdr3_start_aa_heavy=len(prefix), cdr3_end_aa_heavy=len(prefix) + len(cdr3),
                  dataset="alphaseq", affinity_type="alphaseq", processed_measurement_float=value,
                  split="train", is_strong_binder=False)
    result.update(extra)
    return result


def freeze(rows):
    return build_manifest(rows, canonicalize=lambda r: r["target"], provenance={},
                          protocol={"targets": ["one", "two", "pdb:3gbm", "pdb:3gbn"], "seed": 42,
                                    "assays": [{"dataset": "alphaseq", "affinity_type": "alphaseq",
                                                "direction": "lower"}]})


def two_targets():
    return [row(), row("GG", 2.0), row(target="two", antigen="DDDDD"),
            row("GG", 2.0, target="two", antigen="DDDDD")]


def reseal(manifest, *documents):
    """Recompute the manifest checksum after a LEGITIMATE manifest change; rebind the scores to it."""
    manifest["manifest_sha256"] = digest(
        {key: value for key, value in manifest.items() if key != "manifest_sha256"})
    for document in documents:
        document["manifest_sha256"] = manifest["manifest_sha256"]


def synthetic_scores(manifest, score=None, excluded=()):
    """A producer-shaped score file made without a model, for tests that need real artifacts on disk.

    ``score(variant, group)`` is each variant's native score; the default ranks perfectly under
    the group's own direction. Groups named in ``excluded`` (records as the scorer writes
    them) are left out, as the scorer leaves out a group whose antibody does not fit.
    """
    def perfect(variant, group):
        return variant["measurement"] * (1.0 if group["direction"] == "higher" else -1.0)

    score = score or perfect
    skipped = {entry["group_id"] for entry in excluded}
    groups = []
    for group in manifest["groups"]:
        if group["group_id"] in skipped:
            continue
        variants = []
        for variant in group["variants"]:
            native = float(score(variant, group))
            scores = {"native": native}
            if group["antigen_control"]:
                scores["substituted_unmeasured"] = native
            variants.append(dict(variant, scores=scores))
        groups.append({
            "group_id": group["group_id"], "target": group["target"], "fold": group["fold"],
            "native_ranking": concordance([v["measurement"] for v in variants],
                                          [v["scores"]["native"] for v in variants],
                                          direction=group["direction"]),
            "antigen_sensitivity": None, "variants": variants})
    return {"schema": "hcdr3-contrast-scores/1", "manifest_sha256": manifest["manifest_sha256"],
            "scoring_mode": "full_span", "fold": "all", "excluded": list(excluded),
            "groups": groups}


def test_order_independent_manifest_and_fixed_context_boundaries(tmp_path):
    rows = two_targets() + [row("YY", 3.0, light="QQ"), row("YY", 3.0, antigen="E"),
                            row("YY", 3.0, source_url="different-assay-source")]
    m = freeze(rows)
    assert m == freeze(list(reversed(rows)))
    assert m["summary"]["groups"] == 2
    assert m["summary"]["rows"] == 4
    assert m["summary"]["all_outside_strong_binder_gate"] == 2
    assert len({g["fold"] for g in m["groups"]}) == 1  # background shared across targets
    assert m["claims"]["historical_holdout_established"] is False
    assert m["claims"]["antigen_conditioning_correctness_established"] is False
    path = tmp_path / "manifest.json.gz"
    save_json(path, m)
    original_bytes = path.read_bytes()
    save_json(path, m)
    assert path.read_bytes() == original_bytes and load_json(path) == m
    tampered = deepcopy(m)
    tampered["groups"][0]["variants"][0]["measurement"] = 90
    with pytest.raises(ValueError, match="checksum"):
        verify_manifest(tampered)
    with pytest.raises(FileExistsError):
        save_json(path, tampered)


def test_quantitative_repeats_do_not_silently_select_a_measurement():
    rows = two_targets() + [row(value=8)]
    m = freeze(rows)
    assert m["summary"]["groups"] == 1
    assert m["exclusions"]["rows_in_group_with_conflicting_repeat_measurements"] == 3
    m = freeze(two_targets() + [row(record_id="repeat")])
    g = next(g for g in m["groups"] if g["target"] == "one")
    assert len(g["variants"]) == 2
    assert len(next(v for v in g["variants"] if v["hcdr3"] == "AA")["observation_ids"]) == 2


def test_invalid_binary_and_nonfinite_rows_are_not_graded_variants():
    bad = [row("YY", True), row("YY", float("nan")), row("YY", 4, affinity_type="bool"),
           row("YY", 4, cdr3_start_aa_heavy=0), row("XX", 5)]
    m = freeze(two_targets() + bad)
    assert m["summary"]["rows"] == 4
    old = row()
    old.update(cdr3_start_aa=3, cdr3_end_aa=5, cdr3_aa="AA", cdr3_start_aa_heavy=None)
    assert heavy_context(old)[3] == "AA"
    with pytest.raises(ValueError, match="no groups"):
        freeze([row()])


def test_full_and_graded_ha_censuses_reconcile_shared_structure_rows():
    rows = two_targets()
    for target, loop in [("pdb:3gbm", "CC"), ("pdb:3gbn", "DD")]:
        rows += [row(loop, 7, target=target, affinity_type="-log kd", prefix=loop),
                 row("SS", 1, target=target, affinity_type="bool")]
    m = freeze(rows)
    assert m["cohort_reconciliation"]["pdb:3gbm"]["rows"] == 2
    assert m["cohort_reconciliation"]["pdb:3gbm"]["graded_rows"] == 1
    assert m["cohort_reconciliation"]["ha_shared"]["antibodies"] == 1
    assert m["cohort_reconciliation"]["ha_shared"]["graded_antibodies"] == 0


@pytest.mark.parametrize("direction,scores,expected", [
    ("lower", [3., 2., 1.], 1.), ("higher", [3., 2., 1.], 0.),
    ("higher", [2., 2., 2.], .5),
])
def test_affinity_direction_and_score_ties(direction, scores, expected):
    assert concordance([1., 2., 3.], scores, direction=direction)["concordance"] == expected
    assert concordance([1., 1.], [2., 3.], direction=direction)["comparable_pairs"] == 0


class InspectableModel(torch.nn.Module):
    def __init__(self, tokenizer, antigen_sensitive=False):
        super().__init__()
        self.tokenizer = tokenizer
        self.antigen_sensitive = antigen_sensitive
        self.inputs = []

    def forward(self, antibody_input_ids, antibody_attention_mask, antigen_input_ids, antigen_attention_mask):
        self.inputs.extend(antibody_input_ids.detach().cpu().tolist())
        n, length = antibody_input_ids.shape
        logits = torch.zeros(n, length, len(self.tokenizer.token_to_id))
        bias = antigen_input_ids[:, 2].float() / 10 if self.antigen_sensitive else torch.ones(n)
        logits[:, :, self.tokenizer.token_to_id["A"]] = bias[:, None]
        logits[:, :, self.tokenizer.token_to_id["G"]] = -bias[:, None]
        return logits, torch.zeros(n, 2)


@pytest.mark.parametrize("sensitive", [False, True])
def test_scorer_masks_all_candidates_and_labels_swaps_only_as_sensitivity(sensitive):
    m = freeze(two_targets())
    tokenizer = AminoAcidTokenizer()
    model = InspectableModel(tokenizer, antigen_sensitive=sensitive)
    infiller = FixedLengthHCDR3Infiller(model, tokenizer, max_length=32, device=torch.device("cpu"))
    result = score_manifest(m, infiller, fold="all", batch_size=3, progress=lambda _: None)
    assert len(model.inputs) == 4  # two targets x two conditions, shared by both variants
    assert all(ids[5:7] == [tokenizer.mask_id, tokenizer.mask_id] for ids in model.inputs)
    for g in result["groups"]:
        assert g["native_ranking"]["concordance"] == 1
        shift = g["antigen_sensitivity"]["variant_dependent_shift_range"]
        assert (shift > 0) is sensitive
        assert g["antigen_sensitivity"]["correctness"] == "unmeasured"
        assert "substituted_ranking" not in g
    assert result["claims"]["antigen_correctness_established"] is False
    repeated = score_manifest(m, infiller, fold="all", batch_size=3, progress=lambda _: None)
    assert result == repeated


@pytest.mark.parametrize("scoring_mode", ["full_span", "pll"])
def test_overflow_excludes_whole_group_and_keeps_other_targets(scoring_mode):
    rows = [row(), row("G" * 40, 2), row(target="two", antigen="DDDDD"),
            row("GG", 2, target="two", antigen="DDDDD")]
    tokenizer = AminoAcidTokenizer()
    infiller = FixedLengthHCDR3Infiller(InspectableModel(tokenizer), tokenizer, max_length=16,
                                      device=torch.device("cpu"))
    result = score_manifest(freeze(rows), infiller, fold="all", progress=lambda _: None,
                            scoring_mode=scoring_mode)
    assert result["per_target"]["one"]["scored_groups"] == 0
    assert result["per_target"]["two"]["scored_groups"] == 1
    assert result["excluded"][0]["reason"] == "complete_antibody_exceeds_checkpoint_context"


class NeighborSensitiveModel(InspectableModel):
    def forward(self, antibody_input_ids, antibody_attention_mask, antigen_input_ids, antigen_attention_mask):
        logits, other = super().forward(antibody_input_ids, antibody_attention_mask,
                                        antigen_input_ids, antigen_attention_mask)
        a, g = [self.tokenizer.token_to_id[aa] for aa in "AG"]
        # Fixtures have no A/G in the prefix; suffix WG contributes one G.
        bias = (antibody_input_ids == a).sum(1) - (antibody_input_ids == g).sum(1) + 1
        logits.zero_()
        logits[:, :, a] = bias[:, None].float()
        return logits, other


def test_pll_hides_scored_residue_and_uses_other_candidate_residues():
    tokenizer = AminoAcidTokenizer()
    model = NeighborSensitiveModel(tokenizer)
    infiller = FixedLengthHCDR3Infiller(model, tokenizer, max_length=32,
                                      device=torch.device("cpu"))
    manifest = freeze(two_targets())
    result = score_manifest(manifest, infiller, fold="all", scoring_mode="pll",
                            batch_size=3, progress=lambda _: None)
    a, g = [tokenizer.token_to_id[aa] for aa in "AG"]
    expected_inputs = {(tokenizer.mask_id, a), (a, tokenizer.mask_id),
                       (tokenizer.mask_id, g), (g, tokenizer.mask_id)}
    assert len(model.inputs) == 16  # groups x conditions x variants x residues
    assert {tuple(ids[5:7]) for ids in model.inputs} == expected_inputs
    for group in result["groups"]:
        assert group["native_ranking"]["concordance"] == 1
        for variant in group["variants"]:
            logits = torch.zeros(20)
            logits[0] = 1 if variant["hcdr3"] == "AA" else -1
            expected = torch.log_softmax(logits, 0)[0 if variant["hcdr3"] == "AA" else 1].item()
            assert variant["scores"]["native"] == pytest.approx(expected)
            assert variant["scores"]["substituted_unmeasured"] == pytest.approx(expected)
    serial = score_manifest(manifest, infiller, fold="all", scoring_mode="pll",
                            batch_size=1, progress=lambda _: None)
    assert serial["groups"] == result["groups"]
    full = score_manifest(manifest, infiller, fold="all", progress=lambda _: None)
    assert all(group["native_ranking"]["concordance"] == .5 for group in full["groups"])


def test_one_residue_pll_equals_full_span():
    tokenizer = AminoAcidTokenizer()
    infiller = FixedLengthHCDR3Infiller(InspectableModel(tokenizer, antigen_sensitive=True),
                                      tokenizer, max_length=32, device=torch.device("cpu"))
    manifest = freeze([row("A"), row("G", 2)])
    runs = [score_manifest(manifest, infiller, fold="all", scoring_mode=mode,
                           progress=lambda _: None) for mode in ("full_span", "pll")]
    assert runs[0]["groups"] == runs[1]["groups"]


def comparison_fixture():
    tokenizer = AminoAcidTokenizer()
    infiller = FixedLengthHCDR3Infiller(NeighborSensitiveModel(tokenizer), tokenizer,
                                      max_length=32, device=torch.device("cpu"))
    manifest = freeze(two_targets())
    runs = [score_manifest(manifest, infiller, fold="all", scoring_mode=mode,
                           progress=lambda _: None) for mode in ("full_span", "pll")]
    for run in runs:
        run["provenance"] = {"checkpoint_sha256": "same-checkpoint",
                             "exposure_sha256": "same-exposure", "reconstructed_train_config": {}}
    return runs[0], runs[1], manifest


def test_paired_comparison_detects_context_gain_without_antigen_gain():
    full, pll, manifest = comparison_fixture()
    report = compare_scores(full, pll, manifest, n_resamples=20)
    assert report["pll_minus_full_span"]["estimate"] == .5
    assert report["pll_minus_full_span"]["low"] is None
    assert report["pll_minus_full_span"]["high"] is None
    assert report["pll_minus_full_span"]["status"] == "not_estimable"
    assert report["pll_minus_full_span"]["groups_by_target"] == {"one": 1, "two": 1}
    assert report["change_in_native_minus_substituted"]["estimate"] == 0
    assert report["leave_largest_group_out_difference"]["estimate"] is None
    assert report["claims"]["antigen_conditioning_correctness_established"] is False


def test_readout_comparison_explicitly_requires_complete_controls():
    from smallAntibodyGen.evaluation.contrasts import digest
    full, pll, manifest = comparison_fixture()
    # A valid new synthetic manifest can omit controls; this four-condition
    # comparison still requires them. Refuse before accessing missing scores.
    for group in manifest["groups"]:
        group["antigen_control"] = None
    del manifest["manifest_sha256"]
    manifest["manifest_sha256"] = digest(manifest)
    for document in (full, pll):
        document["manifest_sha256"] = manifest["manifest_sha256"]
        for group in document["groups"]:
            for variant in group["variants"]:
                del variant["scores"]["substituted_unmeasured"]
    verify_manifest(manifest)
    with pytest.raises(ValueError, match="declared antigen_control for every retained"):
        compare_scores(full, pll, manifest, n_resamples=20)


# A dropped variant or a changed measurement is refused by verify_scores (INVALID_SCORE_ARTIFACTS
# below), which compare_scores runs on both documents first; these three are the distinct
# refusals that remain: the provenance block, the manifest gate on the second run, and the one
# cross-run check that only a document that verifies on its own can reach.
@pytest.mark.parametrize("change,expected", [
    ("checkpoint", "score provenance differs"),
    ("group", "neither scored nor explicitly excluded"),
    ("legal_exclusion", "excluded populations differ"),
])
def test_paired_comparison_refuses_unmatched_runs(change, expected):
    full, pll, manifest = comparison_fixture()
    if change == "checkpoint":
        pll["provenance"]["checkpoint_sha256"] = "other-checkpoint"
    elif change == "group":
        pll["groups"].pop()
    else:
        dropped = pll["groups"].pop()
        pll["excluded"].append({"group_id": dropped["group_id"], "target": dropped["target"],
                                "reason": "complete_antibody_exceeds_checkpoint_context"})
        verify_scores(pll, manifest)  # a legal exclusion: only the cross-run check can refuse it
    with pytest.raises(ValueError, match=expected):
        compare_scores(full, pll, manifest, n_resamples=20)


def test_paired_comparison_enforces_the_manifest_even_when_both_runs_agree_with_each_other():
    """The cross-run checks cannot see a group missing from BOTH files; the manifest check can."""
    full, pll, manifest = comparison_fixture()
    for document in (full, pll):
        document["groups"].pop()
    with pytest.raises(ValueError, match="neither scored nor explicitly excluded"):
        compare_scores(full, pll, manifest, n_resamples=20)


# --- score artifacts must account for their manifest ---------------------------------------------

@pytest.fixture(scope="module")
def honest_scores():
    """Real producer output: target 'one' overflows the checkpoint context (a legal whole-group
    exclusion), target 'two' is scored. Tests deep-copy before they mutate."""
    rows = [row(), row("G" * 40, 2), row(target="two", antigen="DDDDD"),
            row("GG", 2, target="two", antigen="DDDDD")]
    tokenizer = AminoAcidTokenizer()
    infiller = FixedLengthHCDR3Infiller(InspectableModel(tokenizer), tokenizer, max_length=16,
                                      device=torch.device("cpu"))
    manifest = freeze(rows)
    return manifest, score_manifest(manifest, infiller, fold="all", progress=lambda _: None)


INVALID_SCORE_ARTIFACTS = {
    "tampered_manifest": (
        lambda s, m: m["groups"][0]["variants"][0].update(measurement=90.0), "checksum"),
    "wrong_schema": (lambda s, m: s.update(schema="other/1"), "schema"),
    "zero_manifest_digest": (lambda s, m: s.update(manifest_sha256="0" * 64), "different manifest"),
    "illegal_fold": (lambda s, m: s.update(fold="holdout"), "illegal fold"),
    "dropped_scored_group": (lambda s, m: s["groups"].pop(), "neither scored nor explicitly excluded"),
    "exclusion_record_removed": (
        lambda s, m: s["excluded"].clear(), "neither scored nor explicitly excluded"),
    "duplicated_group": (lambda s, m: s["groups"].append(deepcopy(s["groups"][0])), "duplicate scored group"),
    "unknown_group": (lambda s, m: s["groups"][0].update(group_id="unknown"), "not a manifest group"),
    "scored_and_excluded": (
        lambda s, m: s["excluded"].append(dict(s["excluded"][0], group_id=s["groups"][0]["group_id"],
                                               target=s["groups"][0]["target"])), "also scored"),
    "illegal_exclusion_reason": (
        lambda s, m: s["excluded"][0].update(reason="dropped by hand"), "illegal exclusion reason"),
    "changed_group_target": (lambda s, m: s["groups"][0].update(target="elsewhere"), "target or fold"),
    "dropped_variant": (lambda s, m: s["groups"][0]["variants"].pop(), "exactly the manifest's variants"),
    "changed_measurement": (
        lambda s, m: s["groups"][0]["variants"][0].update(measurement=99.0), "differs from the frozen"),
    "changed_variant_field": (
        lambda s, m: s["groups"][0]["variants"][0].update(is_strong_binder=True), "differs from the frozen"),
    "nonfinite_native_score": (
        lambda s, m: s["groups"][0]["variants"][0]["scores"].update(native=float("nan")), "finite numeric"),
    "missing_control_score": (
        lambda s, m: s["groups"][0]["variants"][0]["scores"].pop("substituted_unmeasured"),
        "missing its declared"),
}


@pytest.mark.parametrize("name", sorted(INVALID_SCORE_ARTIFACTS))
def test_verify_scores_refuses_artifacts_that_do_not_match_their_manifest(honest_scores, name):
    mutate, expected = INVALID_SCORE_ARTIFACTS[name]
    manifest, scores = deepcopy(honest_scores[0]), deepcopy(honest_scores[1])
    mutate(scores, manifest)
    with pytest.raises(ValueError, match=expected):
        verify_scores(scores, manifest)


def test_verify_scores_accepts_context_exclusions_older_artifacts_and_null_controls(honest_scores):
    manifest, scores = honest_scores
    receipt = verify_scores(scores, manifest)
    assert (receipt["selected_groups"], receipt["scored_groups"],
            receipt["context_excluded_groups"]) == (2, 1, 1)
    assert receipt["context_excluded_targets"] == ["one"]

    # Older artifacts have no scoring_mode (meaning full_span) and raw score_manifest output has no
    # provenance block: neither may be required.
    older = deepcopy(scores)
    del older["scoring_mode"]
    assert "provenance" not in older
    verify_scores(older, manifest)

    # A manifest that declares no control needs no substituted-antigen scores.
    null_manifest, null_scores = deepcopy(manifest), deepcopy(scores)
    for group in null_manifest["groups"]:
        group["antigen_control"] = None
    reseal(null_manifest, null_scores)
    for group in null_scores["groups"]:
        for variant in group["variants"]:
            del variant["scores"]["substituted_unmeasured"]
    verify_scores(null_scores, null_manifest)


def test_the_statistics_cli_analyses_only_authentic_artifacts(tmp_path):
    """The real entrypoint, thinly: an honest file is analysed and reports its population; the same
    file minus a group (no declared exclusion) is refused instead of silently changing the endpoint."""
    from hcdr3_contrast_statistics import main as statistics_main
    manifest = freeze(two_targets())
    scores = synthetic_scores(manifest)
    manifest_path, protocol_path = tmp_path / "manifest.json", tmp_path / "protocol.json"
    save_json(manifest_path, manifest)
    protocol_path.write_text(json.dumps({"n_resamples": 10, "n_permutations": 10,
                                         "n_simulations": 10, "seed": 7}), encoding="utf-8")

    def run(name, document):
        scores_path, output = tmp_path / f"{name}_scores.json", tmp_path / f"{name}_report.json"
        save_json(scores_path, document)
        code = statistics_main(["--scores", str(scores_path), "--manifest", str(manifest_path),
                                "--protocol", str(protocol_path), "--output", str(output)])
        return code, output

    code, output = run("honest", scores)
    assert code == 0
    assert json.loads(output.read_text(encoding="utf-8"))["scored_population"]["scored_groups"] == 2
    omitted = deepcopy(scores)
    omitted["groups"].pop()
    with pytest.raises(ValueError, match="neither scored nor explicitly excluded"):
        run("omitted", omitted)
    assert not (tmp_path / "omitted_report.json").exists()


def test_audit_keeps_assignment_eligibility_and_ancestor_contact_separate(tmp_path):
    m = freeze(two_targets())
    ancestor = [row(prefix="CCC", antigen="", chain_group="heavy"),
                row("GG", 2, prefix="YYY", antigen="", chain_group="light")]
    datasets = [ancestor, two_targets()]
    stages = []
    for i, (records, name) in enumerate(zip(datasets, ("base", "antigen_hcdr3_infill_refine"))):
        path = tmp_path / f"stage{i}.jsonl"
        path.write_text("\n".join(json.dumps(r) for r in records), encoding="utf8")
        stages.append({"corpus": str(path), "config": {"training_stage": name}})
    audit = audit_exposure(m, stages, progress=lambda _: None)
    g = m["groups"][0]
    a, b = g["variants"]
    a_flags = audit["variants"][variant_identity(g, a)]["stages"]
    b_flags = audit["variants"][variant_identity(g, b)]["stages"]
    assert "training:exact_hcdr3" in a_flags["0"]
    assert "0" not in b_flags  # a light-chain CDR3 is not an ancestral HCDR3
    assert a_flags["1"] == ["assigned_training"]
    assert audit["claims"]["historical_holdout_established"] is False
    assert audit["claims"]["fuzzy_hcdr3_neighborhood"].startswith("unmeasured")
    cfg = {"training_stage": "antigen_real_label_refine", "include_strength_rows": True}
    assert not stage_eligible(dict(affinity_strength_quantile=True), cfg)
    assert stage_eligible(dict(affinity_strength_quantile=.5), cfg)


ALL_CONTACT = ["assigned_training", "eligible_training", "training:exact_antibody", "training:exact_background",
               "training:exact_biology", "training:exact_hcdr3", "training:exact_heavy"]


def contact_audit(tmp_path, manifest, ancestor_row):
    """The audit of ``manifest`` against a one-row paired-refine corpus, and the corpus bytes it read."""
    corpus = tmp_path / "ancestor.jsonl"
    corpus.write_text(json.dumps(ancestor_row) + "\n", encoding="utf8")
    raw = corpus.read_bytes()
    stage = {"corpus": str(corpus), "config": {"training_stage": "paired_refine"}}
    before = deepcopy(manifest)
    audit = audit_exposure(manifest, [stage], progress=lambda _: None)
    # nothing the audit read was changed or re-hashed under another identity
    assert corpus.read_bytes() == raw and stage["corpus_sha256"] == hashlib.sha256(raw).hexdigest()
    assert manifest == before and audit["manifest_sha256"] == manifest["manifest_sha256"]
    verify_manifest(manifest)
    return audit


@pytest.mark.parametrize("changes, expected", [
    ({}, ALL_CONTACT),
    # case and the outer whitespace of whole chains, with the stored coordinates still valid
    (dict(sequence_heavy="  mccaawg\t", sequence_antigen=" aaaa ", cdr3_aa_heavy="aa"), ALL_CONTACT),
    # leading padding moves the HCDR3 away from its stored coordinates: no background, never a shifted one
    (dict(sequence_heavy="  MCCAAWG", cdr3_start_aa_heavy=5, cdr3_end_aa_heavy=7),
     [flag for flag in ALL_CONTACT if flag != "training:exact_background"]),
    (dict(cdr3_aa_heavy="GG"),                       # the annotation disagrees with the coordinates
     [flag for flag in ALL_CONTACT if flag not in ("training:exact_background", "training:exact_hcdr3")]),
    # an annotation is only upper-cased: its padding is never stripped into the stored loop "AA"
    (dict(cdr3_aa_heavy=" AA "),
     [flag for flag in ALL_CONTACT if flag not in ("training:exact_background", "training:exact_hcdr3")]),
    # a space beside or inside the flanks is a different background, not stripped away
    (dict(sequence_heavy="MCC AAWG", cdr3_start_aa_heavy=4, cdr3_end_aa_heavy=6), ["training:exact_hcdr3"]),
    (dict(sequence_heavy="MCCAA WG"), ["training:exact_hcdr3"]),
], ids=["canonical", "case_and_outer_padding", "padding_shifts_coordinates", "annotation_disagrees",
        "padded_annotation", "space_beside_hcdr3", "space_inside_suffix"])
def test_audit_contact_is_exact_after_case_and_outer_whitespace_only(tmp_path, changes, expected):
    m = freeze([row(), row("GG", 2.0)])
    audit = contact_audit(tmp_path, m, row(**changes))
    group = m["groups"][0]
    assert audit["variants"][variant_identity(group, group["variants"][0])]["stages"].get("0", []) == expected
    assert audit["query_variants_without_valid_background"] == 0
    matching = audit["claims"]["matching"]               # the bounded claim: no token, OOV or truncation equivalence
    assert "upper-casing" in matching and all(word in matching for word in ("tokens", "out-of-vocabulary", "truncation"))


def test_case_and_outer_padding_do_not_change_what_the_real_masked_encoder_sees(tmp_path):
    """The normalization the audit applies is one the shared masked-HCDR3 encoder (also the collator's) already applies."""
    def encoded(record):
        ids, positions, _, _ = encode_masked_hcdr3_ids(AminoAcidTokenizer(), record,
                                                       HCDR3Span.from_record(record), proposed_length=2)
        return ids, positions

    m = freeze([row(), row("GG", 2.0)])
    group = m["groups"][0]
    clean = group_record(group, group["variants"][0])
    padded = SimpleNamespace(**{**vars(clean), "sequence_heavy": "  mccaawg\t", "sequence": "  mccaawg\t",
                                "cdr3_aa_heavy": "aa"})
    assert encoded(clean) == encoded(padded)

    # The QUERY side, with a light chain: a manifest keeps its prefix, light chain and antigen as written (only its
    # HCDR3s must be canonical), so the audit has to read this one as the upper-case ancestor, and so must the encoder.
    background = dict(prefix="mcc", light=" qqq ", antigen=" aaaa ")
    query = freeze([row("AA", **background), row("GG", 2.0, **background)])
    audit = contact_audit(tmp_path, query, row("AA", prefix="MCC", light="QQQ", antigen="AAAA"))
    group = query["groups"][0]
    assert audit["variants"][variant_identity(group, group["variants"][0])]["stages"]["0"] == ALL_CONTACT
    record = group_record(group, group["variants"][0])
    assert (record.sequence_heavy, record.sequence_light) == ("mccAAWG", " qqq ")    # not canonical as stored
    upper = SimpleNamespace(**{**vars(record), "sequence_heavy": "MCCAAWG", "sequence": "MCCAAWG",
                               "sequence_light": "QQQ"})
    padded = SimpleNamespace(**{**vars(record), "sequence_heavy": "  mccaawg\t", "sequence": "  mccaawg\t",
                                "sequence_light": "\tqqq  ", "cdr3_aa_heavy": "aa"})
    assert encoded(record) == encoded(upper) == encoded(padded)
    assert AminoAcidTokenizer().sep_id in encoded(record)[0]                         # the light chain is in the stream


def test_two_invalid_backgrounds_never_match_each_other(tmp_path):
    """The raw coordinates fit a padded prefix, but not the normalized chain: the query has NO background key, the
    ancestor row has none either, and ``None`` is neither indexed nor probed."""
    padded = dict(prefix="  MCC")
    m = freeze([row(**padded), row("GG", 2.0, **padded)])
    assert all(group["prefix"] == "  MCC" for group in m["groups"])
    ancestor = row(sequence_heavy="  MCCAAWG", cdr3_start_aa_heavy=5, cdr3_end_aa_heavy=7)
    assert heavy_context(ancestor) is not None                  # valid raw, invalid once normalized
    audit = contact_audit(tmp_path, m, ancestor)
    assert audit["query_variants_without_valid_background"] == 2         # variants, not groups
    flags = {vid: v["stages"].get("0", []) for vid, v in audit["variants"].items()}
    assert len(flags) == 2 and all("training:exact_background" not in found for found in flags.values())
    assert any("training:exact_heavy" in found for found in flags.values())   # the other kinds still match


def test_stage4_eligibility_uses_reader_fallback_without_benchmark_span_filter():
    cfg = {"training_stage": "antigen_hcdr3_infill_refine"}
    legacy = row(affinity_type="bool", binder_label=1)
    del legacy["is_strong_binder"]
    assert stage_eligible(legacy, cfg)
    legacy["is_strong_binder"] = False
    assert not stage_eligible(legacy, cfg)  # stored reader flag wins
    legacy["is_strong_binder"] = True
    legacy["cdr3_start_aa_heavy"], legacy["cdr3_end_aa_heavy"] = 99, 101
    assert heavy_context(legacy) is None
    assert stage_eligible(legacy, cfg)  # trainer checks span length, not sequence equality
