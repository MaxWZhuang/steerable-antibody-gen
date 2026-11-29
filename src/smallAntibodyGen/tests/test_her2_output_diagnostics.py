"""Output diagnostics of generated HCDR3 windows: pure arithmetic, tested on known answers.

Nothing here touches a model, a flight or an outcome. What the tests pin, because each is a way a
descriptive table quietly becomes wrong:

* every frequency table has all TWENTY canonical residues as columns (a residue nobody used is a
  zero, not a missing column), and entropy is exact on known distributions;
* raw (duplicate-counting) and unique-weighted results are different numbers and both survive;
* a motif is a pattern in the FULL heavy chain whose span intersects the edited core: a match that
  straddles the boundary is kept, one wholly outside is not, and N-P-S is not a sequon;
* introduced / removed motifs are measured against the wild type DERIVED from the scaffold;
* the uncertainty on a raw-draw feature shift is a PAIRED bootstrap (the same draws are resampled
  for both arms, so identical arms have an identically zero difference), it refuses to invent an
  interval from one pair, it rejects arms that are not paired draw for draw, and it reports a
  constant difference as an honest zero-width interval;
* a unique-weighted shift is a point estimate with no interval, and says why;
* plug-in diversity estimators are sample-size dependent: entropy is biased downward, but the
  inverse Simpson index has no general sign, so no such claim is made for it.
"""
from __future__ import annotations

import math
import re

import numpy as np
import pytest

from smallAntibodyGen.experiments import her2_output_diagnostics as diag
from smallAntibodyGen.experiments import her2_support_paths as paths
from smallAntibodyGen.experiments.her2_data import CANONICAL, WT_CORE
from smallAntibodyGen.experiments.her2_routes_serial import her2_core_edit_map

# A small synthetic scaffold: core at heavy indices 5..14, wild type "AAAAAAAAAA".
#   idx: 0123 4 56789.. 14 15
#        GGGG N AAAAAAAAAA S GGGGGGGGGGGGGG
HEAVY = "GGGG" + "N" + "AAAAAAAAAA" + "S" + "G" * 14
LIGHT = "L" * 12
SITES = [("H", 5 + offset) for offset in range(10)]


def scaffold(heavy=HEAVY, wild="AAAAAAAAAA"):
    return diag.derive_scaffold(heavy, LIGHT, edit_sites=SITES, expected_wild_type=wild)


def feature(featurizer, window, name):
    return featurizer.row(window)[diag.FEATURE_NAMES.index(name)]


# ---------------------------------------------------------------------------
# the scaffold and its edit map
# ---------------------------------------------------------------------------

def test_the_wild_type_is_derived_from_the_scaffold_and_asserted_not_assumed():
    derived = scaffold()
    assert derived.wild_type == "AAAAAAAAAA" and derived.core_start == 5 and derived.core_stop == 15
    with pytest.raises(ValueError, match="configured"):
        scaffold(wild="WGGDGFYAMD")


def test_the_production_edit_map_and_the_trastuzumab_wild_type_agree_on_a_synthetic_scaffold():
    heavy = "Q" * 96 + "SR" + WT_CORE + "Y" + "Q" * 11
    assert len(heavy) == 120
    derived = diag.derive_scaffold(heavy, "L" * 107, edit_sites=her2_core_edit_map(),
                                   expected_wild_type=WT_CORE)
    assert (derived.core_start, derived.core_length, derived.wild_type) == (98, 10, "WGGDGFYAMD")
    document = derived.document()
    assert document["core_start_0based"] == 98 and "Kabat" not in document["numbering"].replace(
        "No Kabat", "")
    keys = diag.Featurizer(derived).wild_type_keys
    # D at heavy 101, G at 102: the wild type already carries a DG match, 4th residue of the core
    assert ("DG", 101) in keys
    assert diag.core_offset_1based(101, derived) == 4


@pytest.mark.parametrize("sites, message", [
    ([("H", 5), ("H", 7)], "contiguous"),
    ([("H", 5), ("L", 6)], "heavy chain"),
    ([], "no site"),
    ([("H", 30), ("H", 31)], "outside"),
    ([("H", -2), ("H", -1)], "negative index"),
    ([("H", -1), ("H", 0), ("H", 1)], "negative index"),
    ([("H", True), ("H", 6)], "non-integer"),
])
def test_a_malformed_edit_map_is_refused(sites, message):
    with pytest.raises(ValueError, match=message):
        diag.derive_scaffold(HEAVY, LIGHT, edit_sites=sites)


def test_a_core_that_starts_at_zero_is_valid():
    derived = diag.derive_scaffold(HEAVY, LIGHT, edit_sites=[("H", index) for index in range(4)])
    assert (derived.core_start, derived.wild_type) == (0, "GGGG")


# ---------------------------------------------------------------------------
# position usage and entropy
# ---------------------------------------------------------------------------

def test_every_frequency_table_has_all_twenty_residues_including_the_unused():
    counts = diag.position_counts(["AAAAAAAAAA", "AAAAAAAAAC"])
    assert counts.shape == (10, 20) and "".join(diag.RESIDUES) == CANONICAL
    assert counts[:, diag.RESIDUE_INDEX["A"]].tolist() == [2] * 9 + [1]
    assert counts[9, diag.RESIDUE_INDEX["C"]] == 1
    unused = [diag.RESIDUE_INDEX[r] for r in CANONICAL if r not in "AC"]
    assert int(counts[:, unused].sum()) == 0
    frequencies = diag.position_frequencies(counts)
    assert frequencies.shape == (10, 20) and np.allclose(frequencies.sum(axis=1), 1.0)


def test_entropy_is_exact_on_known_distributions():
    uniform = np.zeros((1, 20), dtype=int) + 3
    assert diag.entropy_bits(uniform) == [pytest.approx(math.log2(20))]
    point = np.zeros((1, 20), dtype=int)
    point[0, 4] = 17
    assert diag.entropy_bits(point) == [0.0]
    coin = np.zeros((1, 20), dtype=int)
    coin[0, 0], coin[0, 1] = 5, 5
    assert diag.entropy_bits(coin) == [pytest.approx(1.0)]
    quarter = np.zeros((1, 20), dtype=int)
    quarter[0, :4] = [1, 1, 2, 4]
    expected = -(0.125 * math.log2(0.125) * 2 + 0.25 * math.log2(0.25) + 0.5 * math.log2(0.5))
    assert diag.entropy_bits(quarter) == [pytest.approx(expected)]
    assert diag.entropy_bits(np.zeros((2, 20), dtype=int)) == [None, None], (
        "an empty position has no entropy, which is not zero entropy")


def test_a_frequency_delta_is_antisymmetric_and_undefined_for_an_empty_arm():
    a = diag.position_counts(["YYYYYYYYYY", "YYYYYYYYYY", "AAAAAAAAAA"])
    b = diag.position_counts(["AAAAAAAAAA"])
    delta = diag.frequency_delta(a, b)
    assert delta.shape == (10, 20)
    assert delta[0, diag.RESIDUE_INDEX["Y"]] == pytest.approx(2 / 3)
    assert delta[0, diag.RESIDUE_INDEX["A"]] == pytest.approx(1 / 3 - 1)
    assert np.allclose(delta.sum(axis=1), 0.0)
    assert np.allclose(diag.frequency_delta(b, a), -delta)
    assert diag.frequency_delta(a, diag.position_counts([])) is None


@pytest.mark.parametrize("bad", ["AAAA", "AAAAAAAAAB", "aaaaaaaaaa", "AAAAAAAAAAA", 7])
def test_a_window_that_is_not_ten_canonical_residues_is_refused(bad):
    with pytest.raises(ValueError):
        diag.validate_windows([bad])


# ---------------------------------------------------------------------------
# raw versus unique weighting
# ---------------------------------------------------------------------------

def test_raw_and_unique_weighted_results_are_both_reported_and_differ():
    featurizer = diag.Featurizer(scaffold())
    windows = ["AAAAAAAAAA"] * 3 + ["CAAAAAAAAA"]
    block = diag.describe_arm(windows, featurizer)
    assert block["draws"] == 4 and block["unique"] == 2
    raw, unique = block["raw"], block["unique_weighted"]
    assert raw["weight_total"] == 4 and unique["weight_total"] == 2
    a, c = diag.RESIDUE_INDEX["A"], diag.RESIDUE_INDEX["C"]
    assert raw["position_counts"][0][a] == 3 and raw["position_counts"][0][c] == 1
    assert unique["position_counts"][0][a] == 1 and unique["position_counts"][0][c] == 1
    assert raw["position_entropy_bits"][0] == pytest.approx(0.8112781244591328)
    assert unique["position_entropy_bits"][0] == pytest.approx(1.0)
    index = diag.FEATURE_NAMES.index("count_C")
    assert raw["feature_means"]["count_C"] == pytest.approx(0.25)
    assert unique["feature_means"]["count_C"] == pytest.approx(0.5)
    assert diag.FEATURE_NAMES[index] == "count_C"


def test_an_empty_arm_has_no_feature_means_rather_than_zeros():
    block = diag.describe_arm([], diag.Featurizer(scaffold()))
    assert block["draws"] == 0 and block["raw"]["feature_means"] is None
    assert block["raw"]["position_entropy_bits"] == [None] * 10


# ---------------------------------------------------------------------------
# composition features
# ---------------------------------------------------------------------------

def test_composition_counts_the_declared_sets_and_a_charge_proxy():
    featurizer = diag.Featurizer(scaffold())
    window = "YFWKRDEHCM"
    assert feature(featurizer, window, "aromatic_FYW") == 3
    assert feature(featurizer, window, "hydrophobic_AILMFVW") == 3        # F, W, M
    assert feature(featurizer, window, "charge_proxy_KR_minus_DE") == 0   # (K+R) - (D+E)
    assert feature(featurizer, window, "count_C") == 1 and feature(featurizer, window, "count_H") == 1
    assert feature(featurizer, "KKRRDAAAAA", "charge_proxy_KR_minus_DE") == 3
    assert feature(featurizer, "AAAAAAAAAA", "hamming_to_wild_type") == 0
    assert feature(featurizer, "YAAAAAAAAA", "hamming_to_wild_type") == 1


def test_no_composite_or_clinical_score_exists_among_the_features():
    banned = ("developab", "affinity", "immunogen", "structure", "score", "net_charge", "pH")
    for name in diag.FEATURE_NAMES:
        assert not any(word in name for word in banned), name
    schema = diag.feature_schema()
    assert schema["features"]["count_C"] and "unpaired" in " ".join(schema["notes"])
    assert diag.feature_schema_digest() == paths.digest_document(schema)
    assert "not a net charge" in diag.FEATURE_DESCRIPTIONS["charge_proxy_KR_minus_DE"]


# ---------------------------------------------------------------------------
# motifs, boundary aware
# ---------------------------------------------------------------------------

def motifs(window, derived=None):
    derived = derived or scaffold()
    return sorted((name, start) for name, start, _length, _text in diag.core_motifs(
        derived.variant_heavy(window), derived.core_start, derived.core_stop))


def test_a_sequon_that_starts_in_the_scaffold_and_ends_in_the_core_is_kept():
    # N at heavy 4 (scaffold), A at 5, S at 6 -> N-A-S straddles the left boundary
    assert motifs("ASAAAAAAAA") == [("N_glyc_sequon", 4)]
    assert diag.core_offset_1based(4, scaffold()) == 0, "one before the first core position"


def test_n_p_s_is_not_a_sequon_and_a_proline_blocks_only_the_middle_position():
    assert motifs("PSAAAAAAAA") == []                         # N-P-S: X = P is excluded
    assert motifs("ATAAAAAAAA") == [("N_glyc_sequon", 4)]     # N-A-T qualifies
    assert motifs("AAAAAAAAAA") == []                         # N-A-A does not


def test_dipeptide_motifs_at_the_right_boundary_and_inside_the_core():
    # N at the last core position (14) then the scaffold S at 15 -> NS straddles the right edge
    assert motifs("AAAAAAAAAN") == [("NS", 14)]
    assert diag.core_offset_1based(14, scaffold()) == 10
    assert motifs("AADGAAAAAA") == [("DG", 7)]
    assert motifs("AADSAAAAAA") == [("DS", 7)]
    assert motifs("AANGAAAAAA") == [("NG", 7)]


def test_overlapping_matches_are_all_reported():
    # N-G-S: the NG dipeptide AND the N-G-S sequon, both at the same start
    assert motifs("NGSAAAAAAA") == [("NG", 5), ("N_glyc_sequon", 5)]


def test_a_match_wholly_outside_the_core_is_not_the_edits_doing():
    derived = scaffold("NGGG" + "N" + "AAAAAAAAAA" + "S" + "G" * 14)
    assert ("NG", 0) in {(n, s) for n, s, _l, _t in diag.find_motifs(derived.heavy)}
    assert motifs("AAAAAAAAAA", derived) == []


def test_motifs_introduced_and_removed_are_relative_to_the_derived_wild_type():
    featurizer = diag.Featurizer(scaffold())
    assert feature(featurizer, "ASAAAAAAAA", "motifs_introduced_vs_wild_type") == 1
    assert feature(featurizer, "ASAAAAAAAA", "motifs_removed_vs_wild_type") == 0
    with_dg = scaffold("GGGG" + "N" + "AADGAAAAAA" + "S" + "G" * 14, wild="AADGAAAAAA")
    other = diag.Featurizer(with_dg)
    assert feature(other, "AAAAAAAAAA", "motifs_removed_vs_wild_type") == 1
    assert feature(other, "AADGAAAAAA", "motifs_removed_vs_wild_type") == 0
    assert feature(other, "AADGAAAAAA", "motifs_introduced_vs_wild_type") == 0
    assert feature(other, "AADGAAAAAA", "motif_present_DG") == 1


def test_the_presence_table_weights_draws_and_distinct_windows_separately():
    derived = scaffold()
    table = diag.motif_presence_table(["ASAAAAAAAA", "ASAAAAAAAA", "AAAAAAAAAA"], derived)
    (row,) = table
    assert (row["motif"], row["heavy_start_0based"], row["core_start_1based"]) == (
        "N_glyc_sequon", 4, 0)
    assert row["fraction_of_draws"] == pytest.approx(2 / 3)
    assert row["fraction_of_unique"] == pytest.approx(1 / 2)
    assert row["in_wild_type"] is False


# ---------------------------------------------------------------------------
# diversity
# ---------------------------------------------------------------------------

def test_diversity_profile_on_known_samples():
    profile = diag.diversity_profile(["AAAAAAAAAA", "AAAAAAAAAA", "CAAAAAAAAA", "DAAAAAAAAA"])
    assert (profile["draws"], profile["unique"], profile["duplicates"]) == (4, 3, 1)
    assert profile["duplicate_rate"] == pytest.approx(0.25)
    assert profile["exp_shannon"] == pytest.approx(2 ** 1.5)           # p = (.5, .25, .25)
    assert profile["inverse_simpson"] == pytest.approx(1 / 0.375)
    flat = diag.diversity_profile([f"{r}AAAAAAAAA" for r in "ACDEFG"])
    assert flat["exp_shannon"] == pytest.approx(6) and flat["inverse_simpson"] == pytest.approx(6)
    same = diag.diversity_profile(["AAAAAAAAAA"] * 5)
    assert same["exp_shannon"] == pytest.approx(1) and same["duplicate_rate"] == pytest.approx(0.8)
    assert diag.diversity_profile([])["exp_shannon"] is None


def test_mean_pairwise_hamming_uses_distinct_windows_only():
    assert diag.hamming_matrix_mean(["AAAAAAAAAA", "AAAAAAAAAC"]) == pytest.approx(1.0)
    assert diag.hamming_matrix_mean(["AAAAAAAAAA", "AAAAAAAAAA", "AAAAAAAAAC"]) == pytest.approx(1.0)
    assert diag.hamming_matrix_mean(["AAAAAAAAAA"] * 3) is None
    assert diag.hamming_matrix_mean(["AAAAAAAAAA", "CCCCCCCCCC", "AAAAACCCCC"]) == pytest.approx(
        (10 + 5 + 5) / 3)


# ---------------------------------------------------------------------------
# uncertainty on feature shifts
# ---------------------------------------------------------------------------

def matrix(windows):
    return diag.Featurizer(scaffold()).matrix(windows)


def paired(a, b, **kwargs):
    """A paired bootstrap of arms whose row k is the same sampling seed and draw index."""
    keys = [(1, index) for index in range(len(a))]
    return diag.paired_bootstrap_mean_difference(a, b, keys_a=keys, keys_b=keys, **kwargs)


def test_a_constant_paired_difference_gets_a_zero_width_interval_not_a_missing_one():
    a = matrix(["YYYAAAAAAA"] * 6)
    b = matrix(["AAAAAAAAAA"] * 6)
    result = paired(a, b, seed=1, draws=200)
    entry = result["features"]["count_Y"]
    assert result["status"] == "ok" and result["pairs"] == 6
    assert result["method"] == "paired_raw_draw_bootstrap" and result["pairing"] == diag.PAIRING
    assert entry["delta"] == 3.0 and entry["interval"] == [3.0, 3.0] and entry["zero_width"]
    assert result["features"]["count_W"]["delta"] == 0.0


def test_identical_paired_arms_have_an_identically_zero_difference_and_interval():
    rng = np.random.default_rng(2)
    windows = ["".join(rng.choice(list("KRDEAGY"), 10)) for _ in range(40)]
    a = matrix(windows)
    result = paired(a, a.copy(), seed=5, draws=300)
    for name, entry in result["features"].items():
        assert entry["delta"] == 0.0 and entry["interval"] == [0.0, 0.0] and entry["zero_width"], (
            name)
    # the independent resampling this replaces is wide for the very same data: it resampled the
    # two copies separately, so it reported sampling noise around a difference that is exactly 0
    generator = np.random.default_rng(5)
    charge = a[:, diag.FEATURE_NAMES.index("charge_proxy_KR_minus_DE")]
    independent = [charge[generator.integers(0, 40, 40)].mean()
                   - charge[generator.integers(0, 40, 40)].mean() for _ in range(300)]
    assert np.quantile(independent, 0.975) - np.quantile(independent, 0.025) > 0.5


def test_fewer_than_two_pairs_carries_no_interval_and_an_empty_arm_is_undefined():
    one = matrix(["YYYAAAAAAA"])
    other = matrix(["AAAAAAAAAA"])
    result = paired(one, other, seed=1, draws=50)
    assert result["status"] == "no_resampling_support" and result["pairs"] == 1
    assert result["features"]["count_Y"]["interval"] is None
    assert result["features"]["count_Y"]["delta"] == 3.0
    empty = paired(matrix([]), matrix([]), seed=1, draws=50)
    assert empty["status"] == "undefined" and empty["features"] is None


def test_the_paired_bootstrap_is_deterministic_in_its_seed_and_brackets_the_observed_shift():
    rng = np.random.default_rng(5)
    letters = list("YAGSDKR")
    a = matrix(["".join(rng.choice(letters, 10)) for _ in range(40)])
    b = matrix(["".join(rng.choice(letters, 10)) for _ in range(40)])
    first = paired(a, b, seed=11, draws=300)
    again = paired(a, b, seed=11, draws=300)
    other = paired(a, b, seed=12, draws=300)
    assert first == again and first != other
    for name, entry in first["features"].items():
        assert entry["delta"] == pytest.approx(entry["mean_a"] - entry["mean_b"])
        assert entry["interval"][0] <= entry["interval"][1]
    # bracketing is asserted only for count-like features whose bootstrap law is centred on the
    # observed shift; a rare binary flag can legitimately sit at the edge of a discrete interval
    for name in ("count_Y", "count_G", "count_D", "count_K", "count_R", "charge_proxy_KR_minus_DE",
                 "hamming_to_wild_type"):
        entry = first["features"][name]
        assert entry["interval"][0] <= entry["delta"] <= entry["interval"][1], name


def test_arms_that_are_not_paired_draw_for_draw_are_refused():
    a = matrix(["YAAAAAAAAA", "CAAAAAAAAA", "DAAAAAAAAA"])
    b = matrix(["AAAAAAAAAA", "AAAAAAAAAC", "AAAAAAAAAD"])
    keys = [(1, 0), (1, 1), (1, 2)]
    ok = diag.paired_bootstrap_mean_difference(a, b, keys_a=keys, keys_b=keys, seed=1, draws=20)
    assert ok["status"] == "ok"
    for other in ([(1, 0), (1, 2), (1, 1)],            # the same draws in another order
                  [(1, 0), (1, 1), (2, 2)]):           # a different sampling seed
        with pytest.raises(ValueError, match="not paired"):
            diag.paired_bootstrap_mean_difference(a, b, keys_a=keys, keys_b=other, seed=1, draws=20)
    with pytest.raises(ValueError, match="not paired"):
        diag.paired_bootstrap_mean_difference(a, b[:2], keys_a=keys, keys_b=keys[:2], seed=1,
                                              draws=20)
    with pytest.raises(ValueError, match=r"one \(seed, index\) key per row"):
        diag.paired_bootstrap_mean_difference(a, b[:2], keys_a=keys, keys_b=keys, seed=1, draws=20)
    with pytest.raises(ValueError, match=r"one \(seed, index\) key per row"):
        diag.paired_bootstrap_mean_difference(a, b, keys_a=keys[:2], keys_b=keys[:2], seed=1,
                                              draws=20)


def test_the_paired_bootstrap_refuses_misshapen_or_non_finite_matrices():
    good = matrix(["AAAAAAAAAA", "CAAAAAAAAA"])
    with pytest.raises(ValueError, match="must be"):
        paired(good[:, :5], good, seed=1, draws=10)
    bad = good.copy()
    bad[0, 0] = float("nan")
    with pytest.raises(ValueError, match="non-finite"):
        paired(bad, good, seed=1, draws=10)


def test_a_unique_weighted_shift_is_a_point_estimate_with_no_interval_and_a_reason():
    a = matrix(["YYYAAAAAAA", "AAAAAAAAAA"])
    b = matrix(["AAAAAAAAAA"])
    result = diag.mean_difference_without_interval(a, b)
    assert result["status"] == "point_estimate_only" and result["method"] == "none"
    assert result["reason"] == diag.UNIQUE_WEIGHTED_NO_INTERVAL
    assert "independent draws" in result["reason"] and result["units"] == [2, 1]
    entry = result["features"]["count_Y"]
    assert (entry["delta"], entry["mean_a"], entry["mean_b"]) == (1.5, 1.5, 0.0)
    assert all(item["interval"] is None for item in result["features"].values())
    undefined = diag.mean_difference_without_interval(matrix([]), b)
    assert undefined["status"] == "undefined" and undefined["features"] is None
    with pytest.raises(ValueError, match="must be"):
        diag.mean_difference_without_interval(a[:, :5], b)


def test_per_seed_differences_pair_the_same_seed_and_refuse_a_mismatch():
    a = {1: matrix(["YAAAAAAAAA", "YAAAAAAAAA"]), 2: matrix(["YYAAAAAAAA"])}
    b = {1: matrix(["AAAAAAAAAA"]), 2: matrix(["YAAAAAAAAA"])}
    result = diag.per_seed_differences(a, b)
    entry = result["features"]["count_Y"]
    assert result["seeds"] == [1, 2] and entry["per_seed"] == [1.0, 1.0]
    assert entry["mean"] == 1.0 and entry["min"] == entry["max"] == 1.0
    with pytest.raises(ValueError, match="different seeds"):
        diag.per_seed_differences({1: a[1]}, {2: b[1]})
    constant = diag.per_seed_differences({1: matrix(["AAAAAAAAAA"])}, {1: matrix(["AAAAAAAAAA"])})
    assert constant["features"]["count_Y"]["per_seed"] == [0.0]
    assert diag.per_seed_differences({1: matrix([])}, {1: matrix(["AAAAAAAAAA"])})["features"] is None


def test_derived_seeds_are_stable_and_distinct():
    assert diag.derive_seed(7, "a") == diag.derive_seed(7, "a")
    assert diag.derive_seed(7, "a") != diag.derive_seed(7, "b") != diag.derive_seed(8, "b")
    assert 0 <= diag.derive_seed(7, "a") < 2 ** 63


# ---------------------------------------------------------------------------
# strict JSON, the figure and the source registry
# ---------------------------------------------------------------------------

def test_jsonable_converts_numpy_and_refuses_non_finite_numbers():
    converted = diag.jsonable({"a": np.arange(3), "b": np.float64(1.5), 3: (np.int64(2),)})
    assert converted == {"a": [0, 1, 2], "b": 1.5, "3": [2]}
    for bad in (float("nan"), float("inf"), np.float64("-inf")):
        with pytest.raises(ValueError, match="non-finite"):
            diag.jsonable({"x": [bad]})


def test_the_heatmap_is_a_deterministic_self_contained_svg_with_its_scale():
    delta = np.zeros((10, 20))
    delta[0, 0], delta[9, 19] = 0.25, -0.25
    first = diag.delta_heatmap_svg(delta, title="a < b & c")
    assert first == diag.delta_heatmap_svg(delta, title="a < b & c")
    assert first.startswith("<svg") and "a &lt; b &amp; c" in first and "+/-0.250" in first
    assert first.count("<rect") == 200 and "<script" not in first
    with pytest.raises(ValueError):
        diag.delta_heatmap_svg(np.zeros((10, 19)), title="x")
    with pytest.raises(ValueError):
        diag.delta_heatmap_svg(np.full((10, 20), np.nan), title="x")


def svg_width(svg):
    return int(re.search(r'<svg[^>]* width="(\d+)"', svg).group(1))


def test_a_long_title_widens_the_canvas_so_it_is_never_clipped():
    delta = np.zeros((10, 20))
    delta[0, 0] = 0.25
    grid = 54 + 22 * 20 + 12
    assert svg_width(diag.delta_heatmap_svg(delta, title="short")) == grid == 506, (
        "a short title keeps the grid's canvas")
    # the titles the evaluation writes; the longest is wider than the grid at any monospace face
    titles = [
        "adapted_minus_pretrained: best/high minus zero_shot/high (unique_weighted)",
        "adapted_minus_pretrained: step20000/high minus zero_shot/high (unique_weighted)",
        "last_minus_best: last/high minus best/high (unique_weighted)",
        "high_minus_null_within_label: zero_shot/high minus zero_shot/null (unique_weighted)"]
    for title in titles:
        figure = diag.delta_heatmap_svg(delta, title=title)
        width = svg_width(figure)
        assert width >= grid
        assert width >= 0.60 * 12 * len(title) + 12, "wide enough at the common 0.6 em advance"
        assert width in (grid, diag.text_canvas_width(title, diag.TITLE_FONT))
    longest = max(titles, key=len)
    assert svg_width(diag.delta_heatmap_svg(delta, title=longest)) > grid, (
        "the audited title overflowed 506 px and now widens the canvas")
    figure = diag.delta_heatmap_svg(delta, title=longest)
    assert 'font-size="12"' in figure and 'font-size="11"' in figure, "text is not shrunk"
    assert "scale: +/-0.250" in figure and figure.count("<rect") == 200
    assert diag.delta_heatmap_svg(delta, title=longest) == figure, "deterministic"


def test_the_canvas_grows_monotonically_with_the_title_and_counts_visible_characters():
    delta = np.zeros((10, 20))
    widths = [svg_width(diag.delta_heatmap_svg(delta, title="x" * count))
              for count in (1, 10, 60, 80, 120, 200)]
    assert widths == sorted(widths) and widths[0] == 506 and widths[-1] > widths[-2] > 506
    escaped = diag.delta_heatmap_svg(delta, title="&" * 100)
    assert svg_width(escaped) == diag.text_canvas_width("&" * 100, diag.TITLE_FONT), (
        "the width follows the characters a reader sees, not the &amp; entity")
    huge = diag.delta_heatmap_svg(delta, title="t", scale=1e15)
    line = "scale: +/-1000000000000000.000 frequency difference (red: first arm higher)"
    assert svg_width(huge) == diag.text_canvas_width(line, diag.BODY_FONT) > 506, (
        "a long scale line widens the canvas too")


def source(name):
    return next(item for item in diag.SOURCES if item["id"] == name)


def test_the_source_registry_states_a_supported_reading_and_a_caveat_for_every_source():
    ids = {item["id"] for item in diag.SOURCES}
    assert ids == {"ProGen3", "Fellouse2004", "Birtalan2008", "Rabia2019", "Tiller2017",
                   "Courtois2016", "vandeBovenkamp2018", "Almagro2012", "Lu2019", "Spanov2022"}
    for item in diag.SOURCES:
        assert item["supported_reading"] and item["caveat"] and item["where"]
    assert "not applied to ten residues" in source("ProGen3")["caveat"]
    assert any("training-seed" in text for text in diag.LIMITATIONS)


def test_every_primary_source_is_a_usable_link():
    for item in diag.SOURCES:
        assert item["url"].startswith("https://"), item["id"]
        found = re.search(r"doi:(10\.[^\s,]+)", item["where"])
        if found:
            assert item["url"] == f"https://doi.org/{found.group(1)}", item["id"]
    progen = source("ProGen3")["url"]
    assert progen.startswith("https://papers.nips.cc/") and "2025" in progen
    assert "41b6674c28a9b93ec8d22a53ca25bc3b" in progen


def test_the_registry_attributes_each_claim_to_the_paper_that_makes_it():
    almagro = source("Almagro2012")
    assert "2012" in almagro["where"] and "22407976" in almagro["where"]
    assert "10.1002/jmr.1168" in almagro["url"] and "2008" not in almagro["where"]
    rabia = source("Rabia2019")
    assert "six CDRs" in rabia["supported_reading"] and "gzz002" in rabia["url"]
    assert "Nov 2018" in rabia["where"] and "Feb 2019" in rabia["where"]
    assert "Tessier" in rabia["where"] and "10.1093/protein/gzz002" in rabia["where"]
    birtalan = source("Birtalan2008")
    assert "six" not in birtalan["supported_reading"] + birtalan["caveat"]
    assert "charge" not in birtalan["supported_reading"] + birtalan["caveat"]
    courtois = source("Courtois2016")
    assert "constant domains" in courtois["supported_reading"] and "CH1" in courtois["supported_reading"]
    assert "constant-domain" in courtois["caveat"] and "variable-domain" in courtois["caveat"]
    bovenkamp = source("vandeBovenkamp2018")
    assert "variable domain" in bovenkamp["supported_reading"] and "direct" in bovenkamp[
        "supported_reading"]
    for name in ("Courtois2016", "vandeBovenkamp2018"):
        assert "not automatically a liability" in source(name)["caveat"], "the caveat is kept"


def test_plug_in_inverse_simpson_is_not_always_biased_low_while_plug_in_entropy_is_downward():
    """p = (.9, .1) and 10 draws: the exact expectation of each plug-in estimator, by enumeration."""
    n, p = 10, 0.1
    expected_simpson = expected_entropy = 0.0
    for k in range(n + 1):
        weight = math.comb(n, k) * p ** k * (1 - p) ** (n - k)
        windows = ["AAAAAAAAAA"] * (n - k) + ["CCCCCCCCCC"] * k
        expected_simpson += weight * diag.diversity_profile(windows)["inverse_simpson"]
        expected_entropy += weight * diag.entropy_bits(np.array([[n - k, k]]))[0]
    population_simpson = 1 / (0.9 ** 2 + 0.1 ** 2)
    population_entropy = -(0.9 * math.log2(0.9) + 0.1 * math.log2(0.1))
    assert population_simpson == pytest.approx(1.21951, abs=1e-5)
    assert expected_simpson == pytest.approx(1.22969, abs=1e-4)
    assert expected_simpson > population_simpson, "the plug-in index is ABOVE the population value"
    assert expected_entropy < population_entropy, "plug-in entropy is biased downward"
    claims = " ".join(diag.LIMITATIONS) + diag.__doc__
    assert "biased low" not in claims and "always biased" not in claims
    assert "commonly biased downward" in claims
