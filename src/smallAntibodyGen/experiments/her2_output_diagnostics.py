"""Descriptive diagnostics of generated HER2 HCDR3 cores: residue usage, composition counts,
sequence-motif presence and diversity.

What it is
----------
Pure numpy / standard-library arithmetic on *windows* -- the ten edited HCDR3 residues a generator
produced -- and on the fixed scaffold they were written into. It reads no model, no flight and no
measured outcome, so it can be re-run (and re-checked) from saved draws alone.

What it is not
--------------
* Not a developability, affinity, structure, immunogenicity or causal-representation score, and
  nothing here is combined into one. Every feature is a separate count or a separate presence flag.
* Not a prediction of chemistry. A motif is a *sequence pattern present in the full heavy chain*,
  not an occupancy, a modification rate or a measured liability (motif screens have false
  positives, and the same pattern behaves differently in different structural environments).
* ``count_C`` is a cysteine COUNT. It does not say whether a cysteine is paired or unpaired.
* ``charge_proxy_KR_minus_DE`` is ``(K + R) - (D + E)`` over the ten residues. It is not a net
  charge at any pH and ignores H, the termini and the rest of the antibody.
* Positions are reported as 0-based heavy-chain indices and as 1-based core offsets. No Kabat,
  IMGT or PDB numbering is inferred.

Diversity here is the *observed*, plug-in kind (empirical frequencies of the draws that were
made). Plug-in estimators depend on the number of draws and are bounded above by it, so they are
only comparable at equal draw counts. The plug-in Shannon entropy is commonly biased downward; the
plug-in inverse Simpson index has no such general sign (for p = (.9, .1) and 10 draws its
expectation, 1.2297, is above the population value, 1.2195), so no direction is claimed for it.

Uncertainty. A raw-draw feature shift gets a PAIRED bootstrap interval: row k of one arm is paired
with row k of the other (the same sampling seed and draw index) and the pairs are resampled
together. It is pointwise, exploratory and sampling-only. A unique-weighted shift is a point
estimate with no interval, because distinct windows are not independent draws.
"""
from __future__ import annotations

import hashlib
import math
from collections import Counter
from dataclasses import dataclass

import numpy as np

from . import her2_support_paths as paths
from .her2_data import CANONICAL, CORE_LENGTH
from .her2_runtime import require

SCHEMA = "her2-output-diagnostics/1"

#: The twenty canonical residues, in the repository's own order. Every frequency table has all of
#: them as columns, whether or not a draw ever used one.
RESIDUES = tuple(CANONICAL)
RESIDUE_INDEX = {residue: index for index, residue in enumerate(RESIDUES)}

HEAVY = "H"

#: Single-residue counts reported individually.
COUNT_RESIDUES = ("Y", "F", "W", "G", "P", "C", "M", "R", "K", "D", "E", "H")
AROMATIC = "FYW"
#: A declared counting set, not a hydrophobicity scale: aliphatic and aromatic side chains that are
#: commonly grouped as hydrophobic. Y, C, G, P and T are deliberately outside it.
HYDROPHOBIC = "AILMFVW"

#: ``(name, length, description)``. The five patterns the report tracks.
MOTIFS = (
    ("N_glyc_sequon", 3, "N-X-S/T with X not P: a potential N-linked glycosylation sequon "
                          "(sequence pattern only; says nothing about occupancy)"),
    ("NG", 2, "Asn-Gly: a candidate deamidation motif (sequence pattern only)"),
    ("NS", 2, "Asn-Ser: a candidate deamidation motif (sequence pattern only)"),
    ("DG", 2, "Asp-Gly: a candidate isomerisation motif (sequence pattern only)"),
    ("DS", 2, "Asp-Ser: a candidate isomerisation motif (sequence pattern only)"),
)
MOTIF_NAMES = tuple(name for name, _length, _text in MOTIFS)
MOTIF_LENGTH = {name: length for name, length, _text in MOTIFS}

#: What a reader may take from each primary source, and what they may not. Paraphrased and short:
#: the registry exists so a number in a report cannot be read as stronger than its motivation.
def _doi_url(doi):
    return f"https://doi.org/{doi}"


#: ``where`` names the paper and the part of it relied on; ``url`` is the usable link.
SOURCES = (
    {"id": "ProGen3", "where": "NeurIPS 2025, sections 2 and 3.1, Fig. 2",
     "url": ("https://papers.nips.cc/paper_files/paper/2025/hash/"
             "41b6674c28a9b93ec8d22a53ca25bc3b-Abstract-Conference.html"),
     "supported_reading": ("generated-sequence breadth is worth reporting as coverage of a fixed "
                           "set of reference clusters at comparable budgets, and a generation can "
                           "occupy more than one cluster"),
     "caveat": ("their cluster thresholds are for full proteins; they are not applied to ten "
                "residues here, and these entropy / Hamming statistics are this project's own "
                "local diagnostics, not the formulas that paper used")},
    {"id": "Fellouse2004", "where": "PNAS 2004, doi:10.1073/pnas.0401786101",
     "url": _doi_url("10.1073/pnas.0401786101"),
     "supported_reading": "tyrosine contributes contacts in restricted-alphabet anti-VEGF Fabs",
     "caveat": "not evidence that tyrosine content improves HER2 binding"},
    {"id": "Birtalan2008", "where": "J Mol Biol 2008, doi:10.1016/j.jmb.2008.01.093",
     "url": _doi_url("10.1016/j.jmb.2008.01.093"),
     "supported_reading": ("the composition of CDR residues (tyrosine, serine, glycine, arginine) "
                           "is associated with affinity and specificity"),
     "caveat": "context-dependent; a synthetic-library result, not a rule for one HCDR3 window"},
    {"id": "Rabia2019",
     "where": ("Rabia, Zhang, Ludwig, Julian & Tessier, 'Net charge of antibody "
               "complementarity-determining regions is a key predictor of specificity', Protein "
               "Eng Des Sel (issue Nov 2018, online Feb 2019), doi:10.1093/protein/gzz002"),
     "url": _doi_url("10.1093/protein/gzz002"),
     "supported_reading": ("CDR net charge is a predictor of specificity, and the charge of all "
                           "six CDRs is more informative than the charge of one CDR"),
     "caveat": ("context-dependent; one HCDR3 window is a small part of the paratope, and the "
                "charge proxy here is a composition count, not that paper's net charge")},
    {"id": "Tiller2017", "where": "J Biol Chem 2017, doi:10.1074/jbc.M117.783837",
     "url": _doi_url("10.1074/jbc.M117.783837"),
     "supported_reading": "arginine can accompany either poor or improved specificity",
     "caveat": "the direction depends on context, so an arginine count has no fixed sign"},
    {"id": "Courtois2016", "where": "mAbs 2016, doi:10.1080/19420862.2015.1112477",
     "url": _doi_url("10.1080/19420862.2015.1112477"),
     "supported_reading": ("an introduced glycosylation site in the Fab constant domains (CH1 / "
                           "CL) can be stabilising"),
     "caveat": ("a constant-domain result: it is not evidence about the variable-domain core "
                "edited here. A sequon is not automatically a liability")},
    {"id": "vandeBovenkamp2018", "where": "Front Immunol 2018, doi:10.3389/fimmu.2018.00740",
     "url": _doi_url("10.3389/fimmu.2018.00740"),
     "supported_reading": ("N-glycans on the antibody variable domain are direct evidence that a "
                           "variable-domain glycan can be stabilising"),
     "caveat": ("a sequon is not automatically a liability; occupancy and effect depend on the "
                "antibody, and a sequon flag says nothing about either")},
    {"id": "Almagro2012", "where": "J Mol Recognit 2012, PMID 22407976, doi:10.1002/jmr.1168",
     "url": _doi_url("10.1002/jmr.1168"),
     "supported_reading": ("a CDRH3 cysteine pair was an experimentally confirmed disulfide and "
                           "was beneficial in one antibody"),
     "caveat": "no cysteine pairing is inferred for any generated window here"},
    {"id": "Lu2019", "where": "mAbs 2019, doi:10.1080/19420862.2018.1548233",
     "url": _doi_url("10.1080/19420862.2018.1548233"),
     "supported_reading": "sequence-motif screens for chemical modification have false positives",
     "caveat": "a motif flag is a prompt for measurement, not a finding"},
    {"id": "Spanov2022", "where": "Front Chem 2022 (volume 9, 2021), doi:10.3389/fchem.2021.794247",
     "url": _doi_url("10.3389/fchem.2021.794247"),
     "supported_reading": ("in an experiment on trastuzumab, bound versus free antibody changed "
                           "CDR modification rates, so a motif's behaviour depends on its "
                           "environment"),
     "caveat": ("their residue numbering is not mapped onto this project's indices; no alignment "
                "was validated")},
)

LIMITATIONS = (
    "Every feature is a sequence count or a sequence-pattern flag. None is a measurement of "
    "affinity, expression, stability, immunogenicity or chemistry.",
    "Motif matches are patterns in the full heavy chain that touch the edited core. They are "
    "reported as present or absent, never as occupied or damaging.",
    "Raw-draw feature intervals are pointwise, exploratory, PAIRED bootstrap intervals: draw k of "
    "one arm (same sampling seed and draw index) is resampled together with draw k of the other. "
    "They describe decoder sampling noise for these fixed checkpoints only. They say nothing "
    "about training-seed variance, ignore the multiplicity of the many features shown, and "
    "support no causal claim.",
    "Unique-weighted feature shifts are point estimates with no interval: a set of distinct "
    "windows is not a sample of independent draws. Their spread over the sampling seeds is shown "
    "instead, as a description and not an interval.",
    "Sampling seeds are shared between arms (common random numbers), so per-seed differences are "
    "paired, not independent replicates.",
    "Plug-in diversity depends on the number of draws. Plug-in entropy is commonly biased "
    "downward; no direction is claimed for the plug-in inverse Simpson index.",
)


# ---------------------------------------------------------------------------
# small utilities
# ---------------------------------------------------------------------------

def derive_seed(base, *parts):
    """A stable 63-bit seed from ``base`` and some labels. Identical on every platform."""
    text = "|".join([str(int(base)), *[str(part) for part in parts]])
    return int.from_bytes(hashlib.sha256(text.encode("utf-8")).digest()[:8], "big") >> 1


def jsonable(node):
    """Plain-Python, strictly finite copy of ``node`` (numpy scalars and arrays converted).

    A NaN or an infinity is refused rather than written: canonical JSON forbids them and a
    silently-substituted number would be invented evidence.
    """
    if isinstance(node, dict):
        return {str(key): jsonable(value) for key, value in node.items()}
    if isinstance(node, (list, tuple)):
        return [jsonable(value) for value in node]
    if isinstance(node, np.ndarray):
        return jsonable(node.tolist())
    if isinstance(node, np.generic):
        return jsonable(node.item())
    if isinstance(node, float):
        require(math.isfinite(node), f"a non-finite number {node!r} cannot be recorded")
        return node
    return node


def validate_windows(windows, *, width=CORE_LENGTH):
    """The windows as a list of strings, or a refusal naming the first bad one."""
    checked = []
    for index, window in enumerate(windows):
        require(isinstance(window, str) and len(window) == int(width),
                f"window {index} {window!r} is not exactly {width} residues")
        require(set(window) <= set(RESIDUES),
                f"window {index} {window!r} carries a non-canonical residue")
        checked.append(window)
    return checked


# ---------------------------------------------------------------------------
# the scaffold and where the core sits in it
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class CoreScaffold:
    """The fixed heavy / light pair and the contiguous heavy-chain span a generator edits."""

    heavy: str
    light: str
    core_start: int
    core_length: int

    @property
    def core_stop(self):
        return self.core_start + self.core_length

    @property
    def wild_type(self):
        return self.heavy[self.core_start:self.core_stop]

    def variant_heavy(self, window):
        require(len(window) == self.core_length,
                f"a window of {len(window)} residues does not fit a core of {self.core_length}")
        return self.heavy[:self.core_start] + window + self.heavy[self.core_stop:]

    def document(self):
        return {"heavy": self.heavy, "light": self.light, "heavy_length": len(self.heavy),
                "light_length": len(self.light),
                "heavy_sha256": hashlib.sha256(self.heavy.encode("ascii")).hexdigest(),
                "scaffold_sha256": hashlib.sha256(
                    f"{self.heavy}|{self.light}".encode("utf-8")).hexdigest(),
                "core_start_0based": self.core_start, "core_length": self.core_length,
                "wild_type_core": self.wild_type,
                "numbering": ("0-based indices into the heavy chain as given; the core offset is "
                              "1-based inside the ten edited residues. No Kabat / IMGT / PDB "
                              "numbering is inferred.")}


def derive_scaffold(heavy, light, *, edit_sites, expected_wild_type=None):
    """The scaffold with its wild-type core DERIVED from the sequence and the edit map.

    ``edit_sites`` is the generator's own edit map: ``(chain, index)`` pairs. They must all be on
    the heavy chain and form one contiguous ascending run, because a "core" that skips a position
    would not be a window. ``expected_wild_type`` (the configured wild-type core) is an
    assertion about what the derivation must give, never a replacement for it.
    """
    sites = [(str(chain), index) for chain, index in edit_sites]
    require(sites, "the edit map names no site")
    require(all(chain == HEAVY for chain, _index in sites),
            f"the edit map {sites} leaves the heavy chain; the core is a heavy-chain span")
    indices = [index for _chain, index in sites]
    require(all(isinstance(index, int) and not isinstance(index, bool) for index in indices),
            f"the edit map has a non-integer index: {indices}")
    require(indices == list(range(indices[0], indices[0] + len(indices))),
            f"the edit map {indices} is not one contiguous ascending run")
    require(indices[0] >= 0,
            f"the edit map starts at index {indices[0]}; a negative index would slice from the "
            "end of the chain and move the motif bounds, so the core start must be >= 0")
    scaffold = CoreScaffold(heavy=str(heavy), light=str(light), core_start=indices[0],
                            core_length=len(indices))
    require(scaffold.core_stop <= len(scaffold.heavy),
            f"the core [{scaffold.core_start}, {scaffold.core_stop}) is outside a heavy chain of "
            f"{len(scaffold.heavy)} residues")
    require(set(scaffold.heavy) <= set(RESIDUES) and set(scaffold.light) <= set(RESIDUES),
            "the scaffold carries a non-canonical residue")
    if expected_wild_type is not None:
        require(scaffold.wild_type == str(expected_wild_type),
                f"the wild-type core derived from the scaffold at the edit map is "
                f"{scaffold.wild_type!r}, not the configured {expected_wild_type!r}")
    return scaffold


# ---------------------------------------------------------------------------
# motifs (boundary aware)
# ---------------------------------------------------------------------------

def _matches_at(heavy, index):
    found = []
    if (index + 3 <= len(heavy) and heavy[index] == "N" and heavy[index + 1] != "P"
            and heavy[index + 2] in "ST"):
        found.append("N_glyc_sequon")
    if index + 2 <= len(heavy) and heavy[index:index + 2] in ("NG", "NS", "DG", "DS"):
        found.append(heavy[index:index + 2])
    return found


def find_motifs(heavy):
    """Every match of every tracked motif in ``heavy``: ``[(motif, start0, length, text)]``."""
    found = []
    for index in range(len(heavy)):
        for name in _matches_at(heavy, index):
            length = MOTIF_LENGTH[name]
            found.append((name, index, length, heavy[index:index + length]))
    return found


def core_motifs(heavy, start, stop):
    """The matches whose span INTERSECTS the half-open interval ``[start, stop)``.

    A match that begins in the scaffold and ends inside the core (or the reverse) is kept, because
    the edit decides whether it exists. A match entirely outside the core is not the edit's doing
    and is excluded.
    """
    return [match for match in find_motifs(heavy)
            if match[1] < stop and match[1] + match[2] > start]


def motif_keys(heavy, start, stop):
    """``frozenset((motif, start0))`` of the core-touching matches: a position-specific identity."""
    return frozenset((name, begin) for name, begin, _length, _text in core_motifs(heavy, start, stop))


def core_offset_1based(start0, scaffold):
    """1-based position inside the core of a heavy index (0 or negative: before the core)."""
    return int(start0) - scaffold.core_start + 1


# ---------------------------------------------------------------------------
# per-window features
# ---------------------------------------------------------------------------

FEATURE_DESCRIPTIONS = {
    **{f"count_{residue}": f"number of {residue} among the ten edited residues"
       for residue in COUNT_RESIDUES},
    f"aromatic_{AROMATIC}": f"number of {', '.join(AROMATIC)} residues (aromatic set)",
    f"hydrophobic_{HYDROPHOBIC}": (f"number of residues in the declared set {HYDROPHOBIC}; a "
                                   "composition counter, not a hydrophobicity scale"),
    "charge_proxy_KR_minus_DE": ("(K + R) - (D + E): a composition-based charge PROXY, not a net "
                                 "charge at any pH"),
    **{f"motif_count_{name}": (f"matches of {name} in the full heavy chain whose span intersects "
                               "the edited core") for name in MOTIF_NAMES},
    **{f"motif_present_{name}": f"1 if motif_count_{name} > 0 else 0" for name in MOTIF_NAMES},
    "motifs_introduced_vs_wild_type": ("core-touching motif matches (any tracked type, position-"
                                       "specific) that the wild-type scaffold does not have"),
    "motifs_removed_vs_wild_type": ("core-touching motif matches the wild-type scaffold has that "
                                    "this window lacks"),
    "hamming_to_wild_type": "substitutions relative to the wild-type core",
}
FEATURE_NAMES = tuple(FEATURE_DESCRIPTIONS)


def feature_schema():
    """The complete, ordered feature definition. Digested into the evaluation specification."""
    return {"schema": SCHEMA, "residues": "".join(RESIDUES), "features": dict(FEATURE_DESCRIPTIONS),
            "motifs": {name: {"length": length, "description": text}
                       for name, length, text in MOTIFS},
            "aromatic_set": AROMATIC, "hydrophobic_set": HYDROPHOBIC,
            "single_residue_counts": list(COUNT_RESIDUES),
            "motif_scope": ("matches in the FULL heavy chain whose span intersects the edited "
                            "core; a match straddling the core boundary is kept"),
            "notes": ["count_C is a cysteine count, not an unpaired-cysteine prediction",
                      "motifs are patterns, not occupancy or measured damage",
                      "no composite developability, affinity or structure score exists"]}


def feature_schema_digest():
    return paths.digest_document(feature_schema())


class Featurizer:
    """Turns windows into the ordered feature rows, relative to one scaffold."""

    def __init__(self, scaffold):
        self.scaffold = scaffold
        self.wild_type_keys = motif_keys(scaffold.heavy, scaffold.core_start, scaffold.core_stop)
        self._cache = {}

    def row(self, window):
        cached = self._cache.get(window)
        if cached is not None:
            return cached
        require(len(window) == self.scaffold.core_length and set(window) <= set(RESIDUES),
                f"cannot featurize {window!r}")
        scaffold = self.scaffold
        counts = Counter(window)
        keys = motif_keys(scaffold.variant_heavy(window), scaffold.core_start, scaffold.core_stop)
        by_motif = Counter(name for name, _start in keys)
        values = {f"count_{residue}": float(counts[residue]) for residue in COUNT_RESIDUES}
        values[f"aromatic_{AROMATIC}"] = float(sum(counts[r] for r in AROMATIC))
        values[f"hydrophobic_{HYDROPHOBIC}"] = float(sum(counts[r] for r in HYDROPHOBIC))
        values["charge_proxy_KR_minus_DE"] = float(
            counts["K"] + counts["R"] - counts["D"] - counts["E"])
        for name in MOTIF_NAMES:
            values[f"motif_count_{name}"] = float(by_motif[name])
            values[f"motif_present_{name}"] = 1.0 if by_motif[name] else 0.0
        values["motifs_introduced_vs_wild_type"] = float(len(keys - self.wild_type_keys))
        values["motifs_removed_vs_wild_type"] = float(len(self.wild_type_keys - keys))
        values["hamming_to_wild_type"] = float(
            sum(1 for a, b in zip(window, scaffold.wild_type) if a != b))
        row = tuple(values[name] for name in FEATURE_NAMES)
        self._cache[window] = row
        return row

    def matrix(self, windows):
        """``(n, F)`` float matrix, one row per window (duplicates repeated)."""
        windows = list(windows)
        if not windows:
            return np.zeros((0, len(FEATURE_NAMES)), dtype=np.float64)
        return np.asarray([self.row(window) for window in windows], dtype=np.float64)


def motif_presence_table(windows, scaffold, *, featurizer=None):
    """Which core-touching motif matches occur, how often, and whether the wild type has them.

    One row per ``(motif, heavy start)`` that is in the wild type or in at least one window.
    ``fraction_of_draws`` weights every draw; ``fraction_of_unique`` weights each distinct window
    once. ``introduced`` means "absent from the wild-type scaffold", ``removed_fraction`` is the
    share of windows that lost a match the wild type has.
    """
    windows = list(windows)
    raw, unique = Counter(), Counter()
    seen_unique = sorted(set(windows))
    for window in windows:
        for key in motif_keys(scaffold.variant_heavy(window), scaffold.core_start,
                              scaffold.core_stop):
            raw[key] += 1
    for window in seen_unique:
        for key in motif_keys(scaffold.variant_heavy(window), scaffold.core_start,
                              scaffold.core_stop):
            unique[key] += 1
    wild = (featurizer.wild_type_keys if featurizer is not None
            else motif_keys(scaffold.heavy, scaffold.core_start, scaffold.core_stop))
    rows = []
    for key in sorted(set(raw) | set(wild), key=lambda item: (item[1], item[0])):
        name, begin = key
        in_wild = key in wild
        rows.append({
            "motif": name, "heavy_start_0based": begin,
            "core_start_1based": core_offset_1based(begin, scaffold),
            "in_wild_type": in_wild,
            "fraction_of_draws": None if not windows else raw[key] / len(windows),
            "fraction_of_unique": None if not seen_unique else unique[key] / len(seen_unique),
            "reading": ("introduced relative to the wild-type scaffold" if not in_wild
                        else "present in the wild-type scaffold; a window lacking it removed it")})
    return rows


# ---------------------------------------------------------------------------
# position usage
# ---------------------------------------------------------------------------

def position_counts(windows, *, width=CORE_LENGTH):
    """``(width, 20)`` counts; every canonical residue is a column, used or not."""
    counts = np.zeros((int(width), len(RESIDUES)), dtype=np.int64)
    for window in validate_windows(windows, width=width):
        for position, residue in enumerate(window):
            counts[position, RESIDUE_INDEX[residue]] += 1
    return counts


def position_frequencies(counts):
    """Row-normalised counts; a position nobody filled has no frequencies (``None``)."""
    counts = np.asarray(counts, dtype=np.float64)
    totals = counts.sum(axis=1)
    if not bool((totals > 0).all()):
        return None
    return counts / totals[:, None]


def entropy_bits(counts):
    """Plug-in Shannon entropy in bits of each row of ``counts``; ``None`` for an empty row.

    ``0 log 0`` is 0, so a column with every draw on one residue has entropy exactly 0 and a
    uniform column over the twenty residues has ``log2(20)``.
    """
    counts = np.asarray(counts, dtype=np.float64)
    if counts.ndim == 1:
        counts = counts[None, :]
    result = []
    for row in counts:
        total = row.sum()
        if total <= 0:
            result.append(None)
            continue
        probabilities = row[row > 0] / total
        result.append(float(-(probabilities * np.log2(probabilities)).sum()))
    return result


def frequency_delta(counts_a, counts_b):
    """``freq(a) - freq(b)`` per position and residue, or ``None`` if either arm is empty."""
    freq_a, freq_b = position_frequencies(counts_a), position_frequencies(counts_b)
    if freq_a is None or freq_b is None:
        return None
    return freq_a - freq_b


# ---------------------------------------------------------------------------
# diversity
# ---------------------------------------------------------------------------

def hamming_matrix_mean(windows):
    """Mean Hamming distance over all unordered pairs of DISTINCT windows; ``None`` below two."""
    unique = set(windows)
    if len(unique) < 2:
        return None
    width = len(next(iter(unique)))
    counts = position_counts(unique, width=width)
    pairs = len(unique) * (len(unique) - 1) // 2
    agreements = int((counts * (counts - 1) // 2).sum())
    return (width * pairs - agreements) / pairs


def diversity_profile(windows):
    """Plug-in diversity of the draws exactly as made (duplicates count).

    ``exp_shannon`` is exp of the Shannon entropy (nats) of the empirical distribution over
    distinct windows, and ``inverse_simpson`` is ``1 / sum p^2`` for the same distribution; both
    equal the unique count for a flat sample and are 1 when every draw is the same window.
    """
    windows = list(windows)
    draws = len(windows)
    if draws == 0:
        return {"draws": 0, "unique": 0, "duplicates": 0, "duplicate_rate": None,
                "exp_shannon": None, "inverse_simpson": None}
    counts = np.asarray(sorted(Counter(windows).values()), dtype=np.float64)
    probabilities = counts / draws
    return {"draws": draws, "unique": int(counts.size), "duplicates": int(draws - counts.size),
            "duplicate_rate": float((draws - counts.size) / draws),
            "exp_shannon": float(np.exp(-(probabilities * np.log(probabilities)).sum())),
            "inverse_simpson": float(1.0 / (probabilities ** 2).sum())}


def describe_arm(windows, featurizer):
    """Raw and unique-weighted position usage and mean features for one set of draws.

    ``raw`` counts every draw; ``unique_weighted`` counts each distinct window once. Both are
    always reported side by side: a decoder that repeats a few windows looks very different under
    the two.
    """
    windows = validate_windows(windows)
    unique = sorted(set(windows))
    block = {"draws": len(windows), "unique": len(unique)}
    for name, members in (("raw", windows), ("unique_weighted", unique)):
        counts = position_counts(members)
        matrix = featurizer.matrix(members)
        block[name] = {
            "weight_total": len(members),
            "position_counts": counts.tolist(),
            "position_entropy_bits": entropy_bits(counts),
            "feature_means": (None if not len(members) else
                              {feature: float(value) for feature, value in
                               zip(FEATURE_NAMES, matrix.mean(axis=0))})}
    return block


# ---------------------------------------------------------------------------
# uncertainty for feature shifts
# ---------------------------------------------------------------------------

PAIRING = ("row k of one arm is paired with row k of the other: the same sampling seed and the "
           "same draw index")

UNIQUE_WEIGHTED_NO_INTERVAL = (
    "a set of distinct windows is not a sample of independent draws (a window is in it once "
    "however often it was drawn), so resampling it has no sampling interpretation; point "
    "estimates only, with the per-sampling-seed differences beside them")


def _feature_matrices(matrix_a, matrix_b):
    a, b = np.asarray(matrix_a, dtype=np.float64), np.asarray(matrix_b, dtype=np.float64)
    require(a.ndim == 2 and b.ndim == 2 and a.shape[1] == b.shape[1] == len(FEATURE_NAMES),
            f"feature matrices must be (n, {len(FEATURE_NAMES)}); got {a.shape} and {b.shape}")
    require(bool(np.isfinite(a).all() and np.isfinite(b).all()), "a feature value is non-finite")
    return a, b


def paired_bootstrap_mean_difference(matrix_a, matrix_b, *, keys_a, keys_b, seed, draws,
                                     confidence=0.95, chunk=100):
    """Observed ``mean(a) - mean(b)`` per feature with a PAIRED raw-draw bootstrap interval.

    ``keys_*`` give each row's ``(sampling seed, draw index)``; they must be equal, in order,
    because the unit resampled is a PAIR: the same row indices are drawn for both arms, so the
    interval is that of the paired difference (identical arms give an identically zero
    difference and a zero-width interval, never one inflated by independent resampling). The
    interval is POINTWISE per feature, exploratory, and describes decoder sampling noise for
    fixed checkpoints only. Fewer than two pairs carry no resampling information, so the
    interval is ``None`` with the reason, never a zero-width interval dressed up as certainty.
    A feature whose paired difference is constant gives an honest zero-width interval, flagged
    ``zero_width``.
    """
    a, b = _feature_matrices(matrix_a, matrix_b)
    keys_a, keys_b = [tuple(key) for key in keys_a], [tuple(key) for key in keys_b]
    require(len(keys_a) == a.shape[0] and len(keys_b) == b.shape[0],
            f"each arm needs one (seed, index) key per row; got {len(keys_a)} keys for "
            f"{a.shape[0]} rows and {len(keys_b)} for {b.shape[0]}")
    require(keys_a == keys_b,
            "the arms are not paired on the same ordered (seed, index) draws; refusing to "
            "resample unmatched rows together")
    pairs = int(a.shape[0])
    if pairs == 0:
        return {"status": "undefined", "reason": "an arm has no draws", "pairs": 0,
                "features": None}
    difference = a - b
    observed = difference.mean(axis=0)
    base = {"method": "paired_raw_draw_bootstrap", "pairing": PAIRING, "pairs": pairs,
            "draws": int(draws), "confidence": float(confidence), "seed": int(seed)}
    features = {}
    if pairs < 2:
        for index, name in enumerate(FEATURE_NAMES):
            features[name] = {"delta": float(observed[index]),
                              "mean_a": float(a[:, index].mean()),
                              "mean_b": float(b[:, index].mean()), "interval": None,
                              "zero_width": None}
        return {"status": "no_resampling_support",
                "reason": "fewer than two pairs, so resampling carries no uncertainty",
                **base, "features": features}
    rng = np.random.default_rng(int(seed))
    pieces = []
    remaining = int(draws)
    require(remaining > 0 and int(chunk) > 0, "Bootstrap draws and chunk must be positive")
    # Bound the index array and its gathered float64 feature rows together.
    bytes_per_draw = pairs * (8 + difference.shape[1] * difference.itemsize)
    chunk = min(int(chunk), max(1, (16 * 1024**2) // bytes_per_draw))
    while remaining > 0:
        take = min(int(chunk), remaining)
        picked = rng.integers(0, pairs, (take, pairs))
        pieces.append(difference[picked].mean(axis=1))
        remaining -= take
    sampled = np.concatenate(pieces, axis=0)
    alpha = (1.0 - float(confidence)) / 2.0
    low, high = np.quantile(sampled, alpha, axis=0), np.quantile(sampled, 1.0 - alpha, axis=0)
    for index, name in enumerate(FEATURE_NAMES):
        features[name] = {"delta": float(observed[index]), "mean_a": float(a[:, index].mean()),
                          "mean_b": float(b[:, index].mean()),
                          "interval": [float(low[index]), float(high[index])],
                          "zero_width": bool(low[index] == high[index])}
    return {"status": "ok", "reason": None, **base, "features": features}


def mean_difference_without_interval(matrix_a, matrix_b, *, reason=UNIQUE_WEIGHTED_NO_INTERVAL):
    """Observed ``mean(a) - mean(b)`` per feature as a point estimate; ``interval`` is ``None``.

    For arms whose rows are not independent draws (the unique-weighted sets), where any resampling
    interval would be an invented one. The reason is recorded with the numbers.
    """
    a, b = _feature_matrices(matrix_a, matrix_b)
    units = [int(a.shape[0]), int(b.shape[0])]
    if min(units) == 0:
        return {"status": "undefined", "reason": "an arm has no draws", "units": units,
                "features": None}
    observed = a.mean(axis=0) - b.mean(axis=0)
    return {"status": "point_estimate_only", "reason": str(reason), "method": "none",
            "units": units,
            "features": {name: {"delta": float(observed[index]),
                                "mean_a": float(a[:, index].mean()),
                                "mean_b": float(b[:, index].mean()), "interval": None,
                                "zero_width": None}
                         for index, name in enumerate(FEATURE_NAMES)}}


def per_seed_differences(matrices_a, matrices_b):
    """Per-sampling-seed mean-feature differences ``a - b`` (same seed on both sides).

    ``matrices_*`` map a sampling seed to an ``(n, F)`` matrix. The seeds must be the same set:
    a seed present on one side only would silently drop a pair. The summary (mean, min, max over
    seeds) is a description of decoder-seed spread, NOT an interval.
    """
    require(set(matrices_a) == set(matrices_b),
            f"the arms were sampled under different seeds: {sorted(matrices_a)} vs "
            f"{sorted(matrices_b)}")
    seeds = sorted(matrices_a)
    deltas = {name: [] for name in FEATURE_NAMES}
    usable = []
    for seed in seeds:
        a, b = np.asarray(matrices_a[seed], dtype=np.float64), np.asarray(matrices_b[seed],
                                                                        dtype=np.float64)
        if a.shape[0] == 0 or b.shape[0] == 0:
            continue
        usable.append(seed)
        difference = a.mean(axis=0) - b.mean(axis=0)
        for index, name in enumerate(FEATURE_NAMES):
            deltas[name].append(float(difference[index]))
    if not usable:
        return {"seeds": [], "features": None,
                "reason": "no seed had draws on both sides"}
    return {"seeds": usable, "reason": None,
            "features": {name: {"per_seed": values, "mean": float(np.mean(values)),
                                "min": float(np.min(values)), "max": float(np.max(values))}
                         for name, values in deltas.items()}}


# ---------------------------------------------------------------------------
# a small figure
# ---------------------------------------------------------------------------

#: A CONSERVATIVE width of one monospace glyph, as a fraction of its font size. Common monospace
#: faces advance 0.55 to 0.60 em; 0.62 leaves a margin, so a rendered line is never wider than the
#: canvas the figure computes for it. The figure widens for a long title; it never shrinks the
#: text, so labels and the colour scale stay as readable as in a short-titled one.
GLYPH_EM = 0.62
TITLE_FONT, BODY_FONT, TEXT_INSET = 12, 11, 6


def text_canvas_width(text, font_size):
    """Pixels a line of ``text`` needs at ``font_size``, inset from the left and a margin right."""
    return int(math.ceil(TEXT_INSET + GLYPH_EM * font_size * len(str(text)) + TEXT_INSET))


def delta_heatmap_svg(delta, *, title, scale=None):
    """A self-contained SVG heatmap of a ``(positions, 20)`` frequency-difference matrix.

    Red is a higher frequency in the first arm, blue a higher frequency in the second. The colour
    scale is symmetric about zero; ``scale`` (default: the largest absolute cell, at least 0.01)
    is printed in the figure so two figures are not compared by eye with different scales. The
    canvas is at least as wide as the grid and as the title and scale lines at a conservative
    glyph width (``GLYPH_EM``), so a long title is not clipped.
    """
    matrix = np.asarray(delta, dtype=np.float64)
    require(matrix.ndim == 2 and matrix.shape[1] == len(RESIDUES) and bool(np.isfinite(matrix).all()),
            "the heatmap needs a finite (positions, 20) matrix")
    positions = matrix.shape[0]
    limit = float(scale) if scale is not None else max(0.01, float(np.abs(matrix).max()))
    cell, left, top = 22, 54, 58
    scale_line = f"scale: +/-{limit:.3f} frequency difference (red: first arm higher)"
    width = max(left + cell * len(RESIDUES) + 12, text_canvas_width(title, TITLE_FONT),
                text_canvas_width(scale_line, BODY_FONT))
    height = top + cell * positions + 34

    def colour(value):
        strength = min(1.0, abs(value) / limit)
        shade = int(round(255 * (1.0 - strength)))
        return (f"rgb(255,{shade},{shade})" if value >= 0 else f"rgb({shade},{shade},255)")

    def escape(text):
        return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" '
             f'font-family="monospace" font-size="{BODY_FONT}">',
             f'<text x="{TEXT_INSET}" y="16" font-size="{TITLE_FONT}">{escape(title)}</text>',
             f'<text x="{TEXT_INSET}" y="32">{scale_line}</text>']
    for column, residue in enumerate(RESIDUES):
        parts.append(f'<text x="{left + column * cell + 6}" y="{top - 6}">{residue}</text>')
    for row in range(positions):
        parts.append(f'<text x="8" y="{top + row * cell + 15}">core {row + 1:>2}</text>')
        for column in range(len(RESIDUES)):
            value = float(matrix[row, column])
            parts.append(
                f'<rect x="{left + column * cell}" y="{top + row * cell}" width="{cell - 1}" '
                f'height="{cell - 1}" fill="{colour(value)}"><title>core {row + 1} '
                f'{RESIDUES[column]}: {value:+.4f}</title></rect>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"
