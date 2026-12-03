"""Encode assay family, quality bin and assay name as separate categorical inputs.

Quality and assay identity can each be dropped independently. Family remains
available for every example. The explicit random generator makes dropout
reproducible without relying on global RNG state.
"""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from decimal import Decimal, localcontext
from math import isfinite, isnan

import numpy as np

from .her2_runtime import require

FAMILY_DISPLAY = "display"
FAMILY_AFFINITY = "affinity"
FAMILY_ENRICHMENT = "enrichment"
FAMILIES = (FAMILY_DISPLAY, FAMILY_AFFINITY, FAMILY_ENRICHMENT)

BIN_LOW = "low"
BIN_MID = "mid"
BIN_HIGH = "high"
BIN_NULL = "null"
BINS = (BIN_LOW, BIN_MID, BIN_HIGH, BIN_NULL)

ASSAY_NULL = "null"


@dataclass(frozen=True)
class Condition:
    """One resolved request: a family, a quality bin and an assay identity."""

    family: str
    bin: str
    assay: str

    def __post_init__(self):
        require(self.family in FAMILIES, f"Unknown condition family {self.family!r}")
        require(self.bin in BINS, f"Unknown condition bin {self.bin!r}")

    @property
    def is_answer_free(self):
        """True when no quality is requested. The observation heads see only these."""
        return self.bin == BIN_NULL

    def document(self):
        return {"family": self.family, "bin": self.bin, "assay": self.assay}


@dataclass(frozen=True)
class ConditionSpec:
    """The enrolled assay identities and the three dropout rates, frozen together."""

    assays: tuple
    bin_dropout: float = 0.10
    assay_dropout: float = 0.25
    families: tuple = FAMILIES

    def __post_init__(self):
        # The ORDER is the embedding row index: own it as tuples, so a caller's list cannot grow (or reorder) under a built model.
        object.__setattr__(self, "assays", tuple(self.assays))
        object.__setattr__(self, "families", tuple(self.families))
        require(self.assays, "A condition spec with no enrolled assay cannot encode anything")
        require(len(set(self.assays)) == len(self.assays), "Duplicate assay identity")
        require(ASSAY_NULL not in self.assays,
                f"{ASSAY_NULL!r} is the reserved dropped-assay slot and cannot also be a study")
        for name, value in (("bin_dropout", self.bin_dropout),
                            ("assay_dropout", self.assay_dropout)):
            require(0.0 <= float(value) < 1.0, f"{name} must be in [0, 1), got {value!r}")

    @classmethod
    def from_enrolled(cls, vocabulary, *, bin_dropout=0.10, assay_dropout=0.25):
        """Build the spec from :func:`her2_routes_sources.derive_assay_vocabulary`.

        The alternative -- a hand-written list in a config -- is a second source
        of truth that drifts: the Li releases carry a per-row ``Assay`` column, so
        the identities the stream produces are a property of the data and not of
        the config. A name in the config that the stream never produces trains an
        embedding row on nothing; a name the stream produces that the config does
        not know raises inside the training loop.
        """
        names = tuple(dict(vocabulary)["assays"])
        require(names, "The enrolled observations produced no assay identity to condition on")
        return cls(assays=names, bin_dropout=float(bin_dropout),
                   assay_dropout=float(assay_dropout))

    @property
    def assay_order(self):
        """Assay identities in the frozen index order, with ``null`` last."""
        return (*sorted(self.assays), ASSAY_NULL)

    @property
    def sizes(self):
        return {"family": len(self.families), "bin": len(BINS), "assay": len(self.assay_order)}

    @property
    def rows(self):
        """Total embedding rows the model allocates for conditions."""
        return sum(self.sizes.values())

    def vocabulary(self):
        """What each row of the three condition tables means, in table order.

        This is the thing a checkpoint must carry. A table row is only an index: the same
        weights read through a different order, or a different name at the same size, answer a
        different request without any shape changing. ``assays`` is the *canonical* order
        (sorted, ``null`` last), so specs built from the same names in a different input order
        have equal vocabularies, while a changed name or a changed family order does not.
        """
        return {"families": list(self.families), "bins": list(BINS), "assays": list(self.assay_order)}

    def checkpoint_vocabulary(self):
        """``vocabulary()`` as a checkpoint records it: a conditioned model, with its rows."""
        return {"conditioned": True, **self.vocabulary()}

    def dropout(self):
        """The two training-time dropout rates. They never change what a row means."""
        return {"bin_dropout": float(self.bin_dropout), "assay_dropout": float(self.assay_dropout)}

    def encode(self, condition):
        """``(family index, bin index, assay index)``. An unknown assay is refused."""
        require(isinstance(condition, Condition), "encode takes a Condition")
        require(condition.assay in self.assay_order,
                f"Assay {condition.assay!r} is not enrolled. An unseen study is served by the "
                f"dropped-assay route ({ASSAY_NULL!r}), never by an untrained embedding row.")
        return (self.families.index(condition.family), BINS.index(condition.bin),
                self.assay_order.index(condition.assay))

    def apply_dropout(self, condition, rng):
        """Independently drop the bin and the assay component. Family is untouched."""
        bin_name = condition.bin
        assay = condition.assay
        if bin_name != BIN_NULL and float(rng.random()) < float(self.bin_dropout):
            bin_name = BIN_NULL
        if assay != ASSAY_NULL and float(rng.random()) < float(self.assay_dropout):
            assay = ASSAY_NULL
        return Condition(family=condition.family, bin=bin_name, assay=assay)

    def answer_free(self, condition):
        """The same request with the quality answer removed. Used by every head batch."""
        return Condition(family=condition.family, bin=BIN_NULL, assay=condition.assay)

    def document(self):
        return {"families": list(self.families), "bins": list(BINS),
                "assays": list(self.assay_order), "sizes": dict(self.sizes),
                "embedding_rows": int(self.rows),
                "bin_dropout": float(self.bin_dropout),
                "assay_dropout": float(self.assay_dropout),
                "rule": ("family is never dropped; bin and assay are dropped independently at "
                         "the two declared rates. display_high and affinity_high cannot collapse "
                         "onto one another because the family component survives both dropouts.")}


# ---------------------------------------------------------------------------
# train-only bin thresholds
# ---------------------------------------------------------------------------

#: The population a set of thresholds is fitted over. A parental background is
#: part of it: a mutational scan's "high" third is high *relative to its own
#: parent*, and pooling two backgrounds inside one assay makes the bin a
#: statement about which parent a row came from.
PARENT_ANY = "*"

#: Raw concentration units, as the power of ten of one unit in molar. The tokens are exact on
#: purpose: ``"nm"`` is a length, ``"NM"`` and ``"MM"`` are typos, and a unit read from case-folded
#: text is how a nanomolar cut ends up applied to millimolar data. The micro sign and the Greek mu
#: are the same unit written two ways.
CONCENTRATION_EXPONENT = {"M": 0, "mM": -3, "uM": -6, "µM": -6, "μM": -6, "nM": -9, "pM": -12,
                          "fM": -15}
#: The canonical coordinate for affinity: pKD = -log10(KD / M). Higher is tighter; 1 nM is 9.
PKD = "pKD"
#: A value exactly at a cut belongs to the LOWER-quality class (``pKD <= cut`` is the lower one).
TIE_LOWER_CLASS = "lower_quality_class"
THRESHOLDS_SCHEMA = "bin-thresholds/2"
#: A record that IS its raw cutoffs: its pKD cuts are derived from them and are never an independent truth.
LEGACY_INTERPRETATION = "legacy_raw_units_converted_to_pkd"
_DIRECTIONS = ("higher_is_better", "lower_is_better")
_CLASSES = (BIN_LOW, BIN_MID, BIN_HIGH)


def _unit_token(unit):
    """The unit token, or a refusal. Whitespace around the token is ignored; nothing else is."""
    require(isinstance(unit, str) and unit.strip(),
            f"A unit must be a nonempty string, got {unit!r}")
    token = unit.strip()
    return token


def is_concentration_unit(unit):
    return isinstance(unit, str) and unit.strip() in CONCENTRATION_EXPONENT


def _is_boolean(value):
    """Python and NumPy booleans: ``float(True)`` is 1.0, which is how a flag column becomes a measurement."""
    return isinstance(value, (bool, np.bool_))


def _as_number(value):
    """``float(value)`` for a measurement in any numeric spelling, with NaN left as NaN.

    ``np.float32``, ``Decimal("NaN")``, the string ``"nan"`` and a 0-d tensor are not ``float`` instances,
    so an ``isinstance`` test for missingness misses them: the NaN then compares False all the way up and
    lands in the top class. Missingness is decided on the CONVERTED number, once, by the caller. A signalling
    ``Decimal`` NaN has no ``float()`` at all, so it is mapped to NaN here."""
    if isinstance(value, Decimal) and value.is_nan():
        return math.nan
    return float(value)


def _scaled_decimal(number, exponent):
    """``number``, read as the decimal it was published as, times ``10 ** exponent``: EXACT, and independent of the
    caller's ambient decimal precision (``scaleb`` rounds to the current context, so under ``prec=6`` a cutoff would be
    rounded and a value one float below it would tie with it). Formed here in a fixed 60-digit context, like ``to_pkd``."""
    with localcontext() as context:
        context.prec = 60
        return Decimal(repr(float(number))).scaleb(exponent)


def _cut_pair(cuts):
    """Two finite real non-boolean numbers as floats, or a ``ValueError`` (never a ``TypeError``/``OverflowError``,
    never a silently coerced ``True`` or ``"8"``). Ordering is the caller's business: two raw cutoffs one float
    apart legitimately derive EQUAL pKD cuts."""
    require(isinstance(cuts, (tuple, list)) and len(cuts) == 2,
            f"Canonical cuts must be a pair of two numbers, got {cuts!r}")
    pair = []
    for cut in cuts:
        require(isinstance(cut, (int, float, np.integer, np.floating)) and not isinstance(cut, (bool, np.bool_)),
                f"A canonical cut must be a real number, got {cut!r} in {cuts!r}")
        try:
            number = float(cut)
        except OverflowError:
            number = math.inf
        require(math.isfinite(number), f"A canonical cut must be finite, got {cut!r} in {cuts!r}")
        pair.append(number)
    return tuple(pair)


def to_pkd(value, unit):
    """The canonical coordinate pKD = -log10(KD in molar) of one raw measurement.

    The raw number is read as the DECIMAL it was published as (the shortest representation that
    round-trips the float) and scaled to molar with exact decimal arithmetic, so ``5e-9`` M and
    ``5`` nM, which are one decimal number, give the same float. One rounding happens, at the end.
    A raw concentration must be positive; a pKD of zero or less is an ordinary transformed value
    (1 M is pKD 0) and is not subject to that check. ``unit == "pKD"`` returns the value unchanged.
    """
    unit = _unit_token(unit)
    require(not _is_boolean(value), f"A boolean is not a measurement, got {value!r}")
    number = float(value)
    require(math.isfinite(number), f"A measurement must be finite to be converted, got {value!r}")
    if unit == PKD:
        return number
    require(unit in CONCENTRATION_EXPONENT,
            f"Unsupported or ambiguous concentration unit {unit!r}; supported: "
            f"{sorted(CONCENTRATION_EXPONENT)} or {PKD!r}")
    require(number > 0, f"A raw concentration must be positive, got {value!r} {unit}")
    with localcontext() as context:
        context.prec = 60
        molar = Decimal(repr(number)).scaleb(CONCENTRATION_EXPONENT[unit])
        return float(-molar.log10())


def from_pkd(coordinate, unit):
    """The concentration (or pKD) a canonical coordinate corresponds to, for DISPLAY only."""
    unit = _unit_token(unit)
    if unit == PKD:
        return float(coordinate)
    require(unit in CONCENTRATION_EXPONENT, f"Unsupported or ambiguous concentration unit {unit!r}")
    with localcontext() as context:
        context.prec = 60
        molar = Decimal(10) ** (-Decimal(repr(float(coordinate))))
        return float(molar.scaleb(-CONCENTRATION_EXPONENT[unit]))


def _validate_affinity_scale(scale, direction):
    """Refuse concentration metadata that is unsupported, ambiguous or self-contradictory."""
    token = _unit_token(scale)
    require(token in CONCENTRATION_EXPONENT or token == PKD,
            f"Unsupported or ambiguous affinity scale {scale!r}; expected one of "
            f"{sorted(CONCENTRATION_EXPONENT)} or {PKD!r}")
    expected = "lower_is_better" if token in CONCENTRATION_EXPONENT else "higher_is_better"
    require(direction == expected,
            f"Scale {token!r} is {'a concentration' if expected == 'lower_is_better' else 'pKD'}, "
            f"for which {expected!r} is the only coherent direction; got {direction!r}")
    return token


@dataclass(frozen=True)
class BinThresholds:
    """Frozen low/mid and mid/high cut points for one (family, assay, parent).

    ``lower`` and ``upper`` are the cut points in ``scale`` units, as originally recorded. For an
    affinity assay in a concentration unit or pKD they are the DISPLAY form: the stored truth is
    ``canonical_cuts`` in the canonical pKD coordinate (higher is tighter), ``(low/mid, mid/high)``,
    and every classification is made there. A record built from raw fields alone (a historical
    record) gets its canonical cuts derived from them and says so in ``interpretation``.

    ``tie_convention`` is fixed: a value exactly at a cut falls in the lower-quality class.
    """

    family: str
    assay: str
    lower: float
    upper: float
    support: int
    scale: str
    direction: str
    parent: str = PARENT_ANY
    quantile_method: str | None = None
    canonical_cuts: tuple | None = None
    coordinate: str | None = None
    tie_convention: str = TIE_LOWER_CLASS
    cohort_sha256: str | None = None
    missing_dropped: int = 0
    interpretation: str = "assay_units"

    def __post_init__(self):
        require(isinstance(self.family, str) and self.family in FAMILIES,
                f"Unknown assay family {self.family!r}; expected one of {FAMILIES}")
        require(self.direction in _DIRECTIONS, f"Unknown direction {self.direction!r}")
        require(isinstance(self.support, int) and not isinstance(self.support, bool) and self.support >= 1,
                f"Support must be a positive integer, got {self.support!r}")
        # Judged here, before the family return below, so that EVERY record is covered: ``True`` is not one
        # dropped row, ``-1`` is not a count, and ``int("3")`` / ``int(1.5)`` would have hidden a malformed field.
        # (``np.timedelta64`` is a NumPy integer subtype and would pass an ``np.integer`` test.)
        require(isinstance(self.missing_dropped, (int, np.integer))
                and not isinstance(self.missing_dropped, (bool, np.bool_, np.timedelta64)) and self.missing_dropped >= 0,
                f"missing_dropped must be a non-negative integer, got {self.missing_dropped!r}")
        object.__setattr__(self, "missing_dropped", int(self.missing_dropped))
        for name in ("lower", "upper"):
            require(isinstance(getattr(self, name), (int, float)) and not isinstance(getattr(self, name), bool)
                    and math.isfinite(getattr(self, name)), f"Cutoff {name} must be finite, got {getattr(self, name)!r}")
        require(self.tie_convention == TIE_LOWER_CLASS,
                f"Unsupported tie convention {self.tie_convention!r}")
        if self.family != FAMILY_AFFINITY:
            # ``_oriented_cuts`` and ``classify_bin`` treat the PRESENCE of canonical cuts as "this is an affinity
            # record": a non-affinity record that carried some would be classified with them, ignoring its own cutoffs.
            require(self.canonical_cuts is None,
                    f"A {self.family!r} record has no canonical cuts; got {self.canonical_cuts!r}")
            # Likewise the tag: ``_exact_cuts`` trusts a legacy tag, so a non-affinity record carrying one would be
            # compared as raw concentrations (``nM`` is a concentration unit whatever the family).
            require(self.interpretation == "assay_units",
                    f"A {self.family!r} record is read in its own assay units, not {self.interpretation!r}")
            require(self.lower < self.upper, f"Cutoffs must be ordered: {self.lower} !< {self.upper}")
            return
        token = _validate_affinity_scale(self.scale, self.direction)
        object.__setattr__(self, "scale", token)         # " nM " is accepted as nM; carry the token, not the spelling
        concentration = token in CONCENTRATION_EXPONENT
        if concentration:
            require(self.lower > 0 and self.upper > 0, "Concentration cuts must be positive")
        require(self.lower < self.upper, f"Cutoffs must be ordered: {self.lower} !< {self.upper}")
        derived = self._cuts_from_display(token)
        if self.canonical_cuts is None:
            object.__setattr__(self, "canonical_cuts", derived)
            object.__setattr__(self, "interpretation", LEGACY_INTERPRETATION)
        else:
            cuts = _cut_pair(self.canonical_cuts)
            require(cuts[0] < cuts[1], f"Canonical cuts must be two finite ordered values, got {self.canonical_cuts!r}")
            object.__setattr__(self, "canonical_cuts", cuts)
            require(all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) for a, b in zip(derived, cuts)),
                    f"The display cutoffs ({self.lower}, {self.upper}) {self.scale} disagree with the stored "
                    f"canonical cuts {cuts}; they must be derived from them")
            object.__setattr__(self, "interpretation", "stored_canonical_pkd")
        object.__setattr__(self, "coordinate", PKD)

    def _cuts_from_display(self, token):
        if token == PKD:
            return (float(self.lower), float(self.upper))
        # raw lower is the TIGHT cut T (small KD), raw upper the WEAK cut W: pKD flips their order.
        return (to_pkd(self.upper, token), to_pkd(self.lower, token))

    @property
    def population(self):
        return f"{self.family}::{self.assay}::{self.parent}"

    def display(self, unit=None):
        """The cutoffs as they would be shown in ``unit``, derived from the stored canonical cuts."""
        unit = self.scale if unit is None else _unit_token(unit)
        if self.canonical_cuts is None:
            require(unit == self.scale, "Only the recorded scale can be displayed for a non-affinity assay")
            return {"unit": unit, "lower": float(self.lower), "upper": float(self.upper)}
        if self.interpretation == LEGACY_INTERPRETATION:
            # A legacy record IS its raw cutoffs, so it shows them -- in its own unit, and in any other concentration
            # unit by exact decimal scaling (which also covers the three spellings of micromolar) -- rather than a pKD
            # round trip of them (which turned 5.0 nM into 5.000000000000003 nM, and 2.0 uM into 1.9999999999999991).
            # Only pKD, which is not a rescaling of a concentration, is derived (a legacy pKD record derives
            # to exactly its own raw cutoffs).
            if is_concentration_unit(self.scale) and is_concentration_unit(unit):
                shift = CONCENTRATION_EXPONENT[self.scale] - CONCENTRATION_EXPONENT[unit]
                return {"unit": unit, "lower": float(_scaled_decimal(self.lower, shift)),
                        "upper": float(_scaled_decimal(self.upper, shift))}
        low_mid, mid_high = self.canonical_cuts
        if unit == PKD:
            return {"unit": unit, "lower": low_mid, "upper": mid_high}
        return {"unit": unit, "lower": from_pkd(mid_high, unit), "upper": from_pkd(low_mid, unit)}

    def document(self):
        return {"schema": THRESHOLDS_SCHEMA, "family": self.family, "assay": self.assay,
                "parent": self.parent, "population": self.population, "lower": float(self.lower),
                "upper": float(self.upper), "support": int(self.support), "scale": self.scale,
                "direction": self.direction, "tie_convention": self.tie_convention,
                "interpretation": self.interpretation, "coordinate": self.coordinate,
                "canonical_cuts": None if self.canonical_cuts is None else list(self.canonical_cuts),
                "display": self.display(), "cohort_sha256": self.cohort_sha256,
                "missing_dropped": int(self.missing_dropped),
                **({"quantile_method": self.quantile_method} if self.quantile_method else {})}

    @classmethod
    def from_document(cls, document):
        """Read a stored record. One without a ``schema`` is historical: raw fields, derived cuts."""
        keys = ("family", "assay", "lower", "upper", "support", "scale", "direction")
        missing = [key for key in keys if key not in document]
        require(not missing, f"A threshold record lacks {missing}")
        schema = document.get("schema")
        require(schema in (None, THRESHOLDS_SCHEMA), f"Unknown threshold schema {schema!r}")
        extra, tag, has_tag, saved_cuts = {}, None, False, None
        if schema == THRESHOLDS_SCHEMA:
            # The saved ``interpretation`` says which representation is AUTHORITATIVE, and it is honoured: a record
            # that was its raw cutoffs when saved is its raw cutoffs when read back. (Handing its derived pKD cuts
            # to the constructor would relabel it ``stored_canonical_pkd`` and switch exact raw comparison off.)
            # A tag that is PRESENT (even null) is a claim to check; only an ABSENT one is the pre-tag compatibility case.
            has_tag = "interpretation" in document
            tag = document.get("interpretation")
            saved_cuts = document.get("canonical_cuts")
            # The provenance of a current record survives whether or not it has canonical cuts: a
            # non-affinity record has none, and its cohort digest and dropped count are still its own.
            # Both go to the constructor unconverted, which is what validates them.
            extra = {"cohort_sha256": document.get("cohort_sha256"),
                     "missing_dropped": document.get("missing_dropped", 0)}
            if saved_cuts is not None and tag != LEGACY_INTERPRETATION:
                extra["canonical_cuts"] = saved_cuts
        # The tie convention goes through the constructor, which refuses any but the frozen one: a saved
        # document cannot quietly reverse which class a value at a cut belongs to.
        record = cls(**{key: document[key] for key in keys}, parent=document.get("parent", PARENT_ANY),
                     quantile_method=document.get("quantile_method"),
                     tie_convention=document.get("tie_convention", TIE_LOWER_CLASS), **extra)
        if has_tag:
            require(record.interpretation == tag,
                    f"The saved interpretation {tag!r} contradicts the record, which reads as {record.interpretation!r}")
        if tag == LEGACY_INTERPRETATION and saved_cuts is not None:
            # Saved beside the raw cutoffs they were derived from; they must still agree with them. They are then
            # DISCARDED (the constructor derived its own), so the 1e-9 tolerance only decides what counts as corruption;
            # it is as wide as the constructor's own display-to-pKD check so an archival cache survives a refinement of
            # the derivation. Ordering is not required: raw cutoffs one float apart derive equal cuts.
            saved = _cut_pair(saved_cuts)
            require(all(abs(a - b) <= 1e-9 * max(1.0, abs(b)) for a, b in zip(saved, record.canonical_cuts)),
                    f"The saved canonical cuts {saved_cuts!r} disagree with the cuts derived from the raw cutoffs "
                    f"({record.lower}, {record.upper}) {record.scale}; a legacy record is its raw cutoffs")
        return record


def fit_bin_thresholds(values, *, family, assay, scale, direction="higher_is_better",
                       minimum_support=30, parent=PARENT_ANY):
    """Thirds of a **train-only** qualified distribution, with the tie rule fixed.

    The cut points are the 1/3 and 2/3 empirical quantiles of the finite,
    qualified, **train-only** values of one ``(family, assay, parent)``
    population. Train-only is the load-bearing word: thresholds fitted over every
    observation put the development and reserved rows' own values into the
    definition of the bin those rows are later conditioned on, which is a
    quantity the model can only get right by having seen them.

    For an affinity assay the raw values are converted ONCE to the canonical pKD coordinate (see
    :func:`to_pkd`) and the quantiles are taken there, by linear interpolation; the cuts are
    stored in that coordinate and the display cutoffs in the raw unit are derived from them. The
    metadata is validated before anything is fitted: an unsupported or ambiguous unit, a
    concentration declared higher-is-better, a non-positive raw concentration, or an infinite
    value is refused. A missing (NaN) value is not an observation and is dropped, counted.

    Two further rules are frozen here rather than decided per call:

    * **ties.** A value exactly equal to a cut point falls in the *lower* bin. A dataset with a
      spike at the cut -- Adams' censored tails, Koenig's enrichment plateau -- otherwise
      distributes identical measurements across two bins depending on sort order.
    * **support.** Below ``minimum_support`` qualified values no thresholds are
      produced at all, and every row of that population trains with
      ``bin=null``. Thirds of eleven measurements is not a quality semantics.
    """
    require(isinstance(family, str) and family in FAMILIES,
            f"Unknown assay family {family!r}; expected one of {FAMILIES}")
    require(direction in _DIRECTIONS, f"Unknown direction {direction!r}")
    values = list(values)
    require(not any(_is_boolean(v) for v in values), "A boolean is not a measurement")
    raw = np.asarray([_as_number(v) for v in values], dtype=np.float64)
    missing = int(np.isnan(raw).sum())
    raw = raw[~np.isnan(raw)]
    require(bool(np.isfinite(raw).all()), "An infinite measurement is invalid, not missing")
    if family == FAMILY_AFFINITY:
        token = _validate_affinity_scale(scale, direction)     # before any fitting
        if token in CONCENTRATION_EXPONENT:
            # Judged BEFORE the minimum-support return: a population too small to fit is still not
            # allowed to hide a zero or negative concentration. (A pKD of zero is 1 M: ordinary.)
            bad = raw[raw <= 0]
            require(bad.size == 0,
                    f"A raw concentration must be positive, got {float(bad[0])!r} {token}" if bad.size else "")
        if raw.size < int(minimum_support):
            return None
        coordinates = np.asarray([to_pkd(v, token) for v in raw], dtype=np.float64)
        low_mid, mid_high = map(float, np.quantile(coordinates, [1 / 3, 2 / 3]))
        require(low_mid <= mid_high, "Quantile order inverted")
        if low_mid == mid_high:
            # A degenerate distribution has no thirds. Reporting that is the answer;
            # nudging one cut point would manufacture a bin boundary from nothing.
            return None
        digest = hashlib.sha256(np.ascontiguousarray(coordinates, dtype="<f8").tobytes()).hexdigest()
        if token == PKD:
            display = (low_mid, mid_high)
            method = "linear_in_assay_units"
        else:
            display = (from_pkd(mid_high, token), from_pkd(low_mid, token))
            method = "linear_in_log_concentration"
        return BinThresholds(family=family, assay=assay, parent=str(parent), lower=display[0],
                             upper=display[1], support=int(raw.size), scale=str(scale).strip(),
                             direction=direction, quantile_method=method,
                             canonical_cuts=(low_mid, mid_high), cohort_sha256=digest,
                             missing_dropped=missing)
    if raw.size < int(minimum_support):
        return None
    lower, upper = map(float, np.quantile(raw, [1 / 3, 2 / 3]))
    require(lower <= upper, "Quantile order inverted")
    if lower == upper:
        return None
    digest = hashlib.sha256(np.ascontiguousarray(raw, dtype="<f8").tobytes()).hexdigest()
    return BinThresholds(family=family, assay=assay, parent=str(parent), lower=lower, upper=upper,
                         support=int(raw.size), scale=str(scale), direction=direction,
                         quantile_method="linear_in_assay_units", cohort_sha256=digest,
                         missing_dropped=missing)


def _oriented_cuts(thresholds):
    """``(low/mid, mid/high)`` in the coordinate where higher is better."""
    if thresholds.canonical_cuts is not None:
        return thresholds.canonical_cuts
    if thresholds.direction == "higher_is_better":
        return (float(thresholds.lower), float(thresholds.upper))
    return (-float(thresholds.upper), -float(thresholds.lower))


def _region_at(z, cuts):
    return 0 if z <= cuts[0] else (1 if z <= cuts[1] else 2)


def _region_above(z, cuts):
    """The class of points immediately above ``z`` (an exclusive lower endpoint)."""
    return 0 if z < cuts[0] else (1 if z < cuts[1] else 2)


def _region_below(z, cuts):
    """The class of points immediately below ``z`` (an exclusive upper endpoint)."""
    return _region_at(z, cuts)


def _published_interval(value, digits):
    """The closed interval of decimals that a value published to ``digits`` significant digits stands for.

    Formed in decimal arithmetic. The half-step is half a unit in the last published digit, in the value's
    own decade, EXCEPT on the side of an exact signed power of ten that faces zero: there the next decade
    down has a step ten times finer, so the narrow half-step is a tenth of the wide one. One significant
    digit gives ``1.0 -> [0.95, 1.5]`` and ``-1.0 -> [-1.5, -0.95]``; a value that is not a power of ten
    stays symmetric (``3.0 -> [2.5, 3.5]``). Zero is exact.
    """
    number = Decimal(repr(float(value)))
    if number == 0:
        return float(number), float(number)
    magnitude = abs(number)
    exponent = magnitude.adjusted()
    wide = Decimal(5).scaleb(exponent - int(digits))
    narrow = Decimal(5).scaleb(exponent - int(digits) - 1) if magnitude == Decimal(1).scaleb(exponent) else wide
    if number > 0:
        return float(number - narrow), float(number + wide)
    return float(number - wide), float(number + narrow)


def _exact_cuts(thresholds):
    """``(tight, weak)`` in molar as exact decimals, for a record that is its raw cutoffs and nothing else.

    A legacy record (no stored canonical cuts) in a concentration unit IS two raw numbers; its pKD cuts
    are derived. Binary64 pKD cannot tell apart neighbouring raw concentrations (``5.0`` nM and the
    float just below it map to one pKD), so such a record is compared in a common decimal unit instead.
    A record with STORED canonical cuts is authoritative in pKD and returns ``None`` here.
    """
    if thresholds.interpretation != LEGACY_INTERPRETATION or not is_concentration_unit(thresholds.scale):
        return None
    exponent = CONCENTRATION_EXPONENT[_unit_token(thresholds.scale)]
    return (_scaled_decimal(thresholds.lower, exponent), _scaled_decimal(thresholds.upper, exponent))


def _exact_regions(cuts, low, high, unit, lower_inclusive, upper_inclusive):
    """``(lowest, highest)`` class indexes of the KD set ``low .. high`` against exact decimal cuts, or ``None`` if empty.

    The classes in KD (molar) are ``KD >= weak`` -> 0, ``tight <= KD < weak`` -> 1, ``KD < tight`` -> 2, so a
    value exactly at a cut belongs to the lower-quality class. ``None`` ends are unbounded (a lower end of
    ``0`` is the same: KD is positive). Which end is open decides the class only at the HIGH-KD end: points
    immediately below an open upper end are not the end itself.
    """
    tight, weak = cuts
    exponent = CONCENTRATION_EXPONENT[_unit_token(unit)]
    kd = lambda x: _scaled_decimal(x, exponent)                        # noqa: E731
    unbounded_low = low is None or low == 0
    if not unbounded_low and high is not None:
        if low > high or (low == high and not (lower_inclusive and upper_inclusive)):
            return None
    if high is None:
        lowest = 0
    else:
        top = kd(high)
        if upper_inclusive:
            lowest = 0 if top >= weak else (1 if top >= tight else 2)
        else:
            lowest = 0 if top > weak else (1 if top > tight else 2)
    if unbounded_low:
        highest = 2
    else:
        bottom = kd(low)
        highest = 0 if bottom >= weak else (1 if bottom >= tight else 2)
    return lowest, highest


def _pkd_of(thresholds, value, unit):
    """The pKD of a raw concentration, with a value equal to a DISPLAYED cutoff placed exactly on its cut.

    ``display`` derives each displayed cutoff from the stored pKD cut with :func:`from_pkd`; for about one
    cut in a hundred the displayed number converts back one float off the cut it came from. A measurement
    equal to the displayed cutoff is at that cutoff by the documented display conversion, so it is a tie
    (the lower class) rather than something a rounding error pushes into the stricter one.
    """
    z = to_pkd(value, unit)
    if thresholds.canonical_cuts is not None and unit != PKD:
        for cut in thresholds.canonical_cuts:
            if z != cut and abs(z - cut) <= 1e-12 and from_pkd(cut, unit) == float(value):
                return cut
    return z


def _to_oriented_interval(thresholds, low, high, unit, lower_inclusive, upper_inclusive):
    """The permitted set as ``(z_low, z_low_closed, z_high, z_high_closed)``, or ``("invalid", why)``.

    ``z`` is the coordinate in which higher is better and the cuts are stored. ``None`` ends are
    unbounded. Three cases, kept apart on purpose:

    * affinity thresholds, a concentration ``unit``: KD is mapped to pKD, which REVERSES the order
      of the endpoints and swaps which end's inclusivity applies where. A missing or zero lower
      end is a lower bound on a POSITIVE KD, so it is an open pKD of +inf, not a negative KD;
    * affinity thresholds, ``unit == "pKD"``: already the canonical coordinate;
    * any other assay: the recorded scale, negated if lower is better.
    """
    inf = math.inf
    if thresholds.canonical_cuts is not None and is_concentration_unit(unit):
        if low is not None and low < 0:
            return "invalid", f"a negative concentration endpoint ({low} {unit})"
        if high is not None and high <= 0:
            return "invalid", f"an upper concentration endpoint that is not positive ({high} {unit})"
        z_low = -inf if high is None else _pkd_of(thresholds, high, unit)
        z_high = inf if low is None or low == 0 else _pkd_of(thresholds, low, unit)
        return (z_low, bool(upper_inclusive) and math.isfinite(z_low),
                z_high, bool(lower_inclusive) and math.isfinite(z_high))
    if thresholds.canonical_cuts is None and thresholds.direction == "lower_is_better":
        low, high = (None if high is None else -high), (None if low is None else -low)
        lower_inclusive, upper_inclusive = upper_inclusive, lower_inclusive
    z_low = -inf if low is None else float(low)
    z_high = inf if high is None else float(high)
    return (z_low, bool(lower_inclusive) and math.isfinite(z_low),
            z_high, bool(upper_inclusive) and math.isfinite(z_high))


def classify_bin(thresholds, *, value=None, interval=None, unit=None, lower_inclusive=True,
                 upper_inclusive=True, published_digits=None):
    """Classify one measurement or censoring interval, saying WHY when it gets no class.

    Returns ``{"class": name | None, "status": ..., "reason": ..., "unit": ..., "raw": ...}`` with
    ``status`` one of ``assigned``, ``missing`` (no usable number), ``invalid`` (an impossible
    point: zero or negative concentration, an infinite point, an empty set),
    ``censored_spans_classes`` (the permitted interval reaches more than one class) and
    ``unresolved_boundary`` (the published precision cannot say which side of a cut it is on).

    ``unit`` is the unit of ``value``/``interval`` (default: the thresholds' own scale), so the same
    physical point can be given in M, nM or pKD. ``interval`` is ``(low, high)`` with ``None`` for
    an unbounded end; ``lower_inclusive``/``upper_inclusive`` say whether each end belongs to the
    set, defaulting to closed (so ``(None, T)`` is ``0 < KD <= T``, which reaches the mid class when
    ``T`` is the tight cut; pass ``upper_inclusive=False`` for ``0 < KD < T``). ``published_digits``
    is the number of significant digits a point was published with: the point stands for the whole
    rounding interval, and one that straddles a cut is ``unresolved_boundary``.
    """
    report = {"class": None, "status": None, "reason": None, "raw": {"value": value, "interval": interval},
              "unit": unit}
    if thresholds is None:
        return {**report, "status": "missing", "reason": "no thresholds were fitted for this population"}
    unit = thresholds.scale if unit is None else _unit_token(unit)
    report["unit"] = unit
    if thresholds.canonical_cuts is None:
        require(unit == thresholds.scale,
                f"These thresholds are in {thresholds.scale!r}; got values in {unit!r} and no conversion is defined")
    else:
        require(unit == PKD or unit in CONCENTRATION_EXPONENT,
                f"Unsupported or ambiguous unit {unit!r} for an affinity classification")
    cuts = _oriented_cuts(thresholds)
    if interval is None:
        if _is_boolean(value):
            return {**report, "status": "invalid", "reason": f"a boolean is not a measurement ({value!r})"}
        if value is None:
            return {**report, "status": "missing", "reason": "no measurement"}
        low = high = _as_number(value)
        if math.isnan(low):                              # any spelling of NaN: judged on the converted number
            return {**report, "status": "missing", "reason": "no measurement"}
        if not math.isfinite(low):
            return {**report, "status": "invalid", "reason": f"an infinite point ({value!r})"}
        if published_digits is not None:
            require(isinstance(published_digits, int) and not isinstance(published_digits, bool)
                    and published_digits >= 1, "published_digits must be a positive integer")
            low, high = _published_interval(low, published_digits)
            lower_inclusive = upper_inclusive = True
    else:
        low, high = interval
        # Booleans first (``float(True)`` is a number). Each present endpoint is then converted ONCE, and a NaN in
        # EITHER end (any spelling: it is judged on the converted number) is missing evidence, before anything is
        # compared, oriented or mapped to a unit. ``None`` is not missing: it is the explicit unbounded end of a
        # censored interval.
        if any(_is_boolean(e) for e in (low, high)):
            return {**report, "status": "invalid", "reason": "a boolean is not a measurement (an interval endpoint)"}
        low = None if low is None else _as_number(low)
        high = None if high is None else _as_number(high)
        if any(e is not None and math.isnan(e) for e in (low, high)):
            return {**report, "status": "missing", "reason": "an interval endpoint is not a number"}
        if low is not None and high is not None:
            require(low <= high, f"Inverted interval [{low}, {high}]")
            if math.isinf(low) and low == high:
                return {**report, "status": "invalid", "reason": "a degenerate infinite point"}
        if (low is not None and math.isinf(low) and low > 0) or (high is not None and math.isinf(high) and high < 0):
            return {**report, "status": "invalid", "reason": "an interval that is empty on the real line"}
        if low is not None and math.isinf(low):
            low = None
        if high is not None and math.isinf(high):
            high = None
    result = _to_oriented_interval(thresholds, low, high, unit, lower_inclusive, upper_inclusive)
    if result[0] == "invalid":
        return {**report, "status": "invalid", "reason": result[1]}
    z_low, closed_low, z_high, closed_high = result
    exact = _exact_cuts(thresholds) if is_concentration_unit(unit) else None
    if exact is not None:
        # A legacy raw cutoff against a raw concentration: both are exact decimals, so the comparison is
        # made in one decimal unit and neither endpoint openness nor the tie rule is lost to pKD's rounding.
        regions = _exact_regions(exact, low, high, unit, lower_inclusive, upper_inclusive)
        if regions is None:
            return {**report, "status": "invalid", "reason": "the permitted set is empty"}
        lowest, highest = regions
    else:
        if z_low > z_high or (z_low == z_high and not (closed_low and closed_high)):
            return {**report, "status": "invalid", "reason": "the permitted set is empty"}
        lowest = _region_at(z_low, cuts) if closed_low else _region_above(z_low, cuts)
        highest = _region_at(z_high, cuts) if closed_high else _region_below(z_high, cuts)
    if lowest != highest:
        status = "unresolved_boundary" if (published_digits is not None and interval is None) \
            else "censored_spans_classes"
        reason = ("the published precision cannot place the value on one side of a cut"
                  if status == "unresolved_boundary" else
                  f"the permitted interval reaches {_CLASSES[lowest]!r} through {_CLASSES[highest]!r}")
        return {**report, "status": status, "reason": reason}
    return {**report, "class": _CLASSES[lowest], "status": "assigned"}


def assign_bin(thresholds, *, value=None, interval=None, unit=None, lower_inclusive=True,
               upper_inclusive=True, published_digits=None):
    """The bin a measurement or a censoring interval falls in, or ``None``.

    A bin is assigned only when the whole measurement-or-censoring interval fits inside one bin.
    A right-censored Tite-Seq row at ``pKD >= 9.5`` is high only if ``9.5`` is already above the
    upper cut; a row whose interval straddles a cut is genuinely ambiguous and returns ``None`` --
    it still trains the observation likelihood and the null-conditioned reconstruction. So does an
    invalid point (zero or negative concentration) and a degenerate infinite one. See
    :func:`classify_bin` for the reason behind a ``None`` and for the endpoint conventions.
    """
    return classify_bin(thresholds, value=value, interval=interval, unit=unit,
                        lower_inclusive=lower_inclusive, upper_inclusive=upper_inclusive,
                        published_digits=published_digits)["class"]


def compare_thresholds(first, second, observed, *, unit):
    """Two sets of cuts, compared two separate ways that must not be confused.

    ``cutpoint_disagreement`` is how far apart the cuts are (canonical coordinate, per cut): a
    property of the thresholds. ``fraction_changed`` is the share of the OBSERVED rows whose class
    actually differs between them: a property of the data. A cut can move a long way and change no
    row, or move a little and change several. Rows that either set cannot classify are counted apart
    rather than treated as "unchanged".
    """
    require(first.canonical_cuts is not None and second.canonical_cuts is not None,
            "Cutpoint comparison needs canonical cuts")
    changed = unchanged = unclassified = 0
    for raw in observed:
        a = assign_bin(first, value=raw, unit=unit)
        b = assign_bin(second, value=raw, unit=unit)
        if a is None or b is None:
            unclassified += 1
        elif a == b:
            unchanged += 1
        else:
            changed += 1
    classified = changed + unchanged
    return {"cutpoint_disagreement": {"low_mid": abs(first.canonical_cuts[0] - second.canonical_cuts[0]),
                                      "mid_high": abs(first.canonical_cuts[1] - second.canonical_cuts[1]),
                                      "coordinate": PKD},
            "observed_rows": changed + unchanged + unclassified, "classified_rows": classified,
            "class_changes": changed, "unclassified_rows": unclassified,
            "fraction_changed": (changed / classified) if classified else None}


VOCABULARY_NAMES = ("families", "bins", "assays")


def unconditioned_vocabulary():
    """An unconditioned model is a distinct case, not an empty vocabulary that matches another."""
    return {"conditioned": False, "families": [], "bins": [], "assays": []}


def vocabulary_difference(saved, mine):
    """``None`` when the saved vocabulary is exactly the receiver's, else the first difference.

    Order matters: row ``i`` of each table is the request named by entry ``i``, so a same-size
    substitution, a changed family order or a conditioned/unconditioned mismatch each answer a
    different request without any tensor changing shape. Shared by every route that owns condition
    tables, so they cannot drift apart on what "the same vocabulary" means.
    """
    if not isinstance(saved, dict) or not isinstance(saved.get("conditioned"), bool):
        return "the checkpoint carries no usable condition vocabulary"
    if saved["conditioned"] != mine["conditioned"]:
        which = lambda flag: "conditioned" if flag else "unconditioned"  # noqa: E731
        return (f"the checkpoint is for a {which(saved['conditioned'])} model and this one is "
                f"{which(mine['conditioned'])}")
    for name in VOCABULARY_NAMES:
        if saved.get(name) != mine[name]:
            return (f"the {name} differ: the checkpoint's rows are {saved.get(name)}, this model's "
                    f"are {mine[name]}; the same row index would answer a different request")
    return None
