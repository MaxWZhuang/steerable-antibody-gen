from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import numbers
import os
import re
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence, Tuple

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_ROOT = PROJECT_ROOT / "src"
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

import numpy as np
import pandas as pd

from smallAntibodyGen.data import affinity as affinity_rules

try:
    from tqdm import tqdm
except ImportError:  # pragma: no cover - exercised only when tqdm is absent
    def tqdm(iterable, **kwargs):
        return iterable

VALID_AA = set("ACDEFGHIKLMNPQRSTVWYBXZOU")
AA_ONLY = re.compile(r"[^A-Z]")

BOOLEAN_TRUE = {"1", "TRUE", "T", "YES", "Y"}
BOOLEAN_FALSE = {"0", "FALSE", "F", "NO", "N"}

# Historical inference only: magnitude does not establish physical units. New
# numeric KD rows require a declaration unless legacy inference is requested.
KD_MOLAR_NANOMOLAR_BOUNDARY = affinity_rules.KD_MOLAR_NANOMOLAR_BOUNDARY


def clean_aa_sequence(seq: object) -> str:
    """
    Normalize amino-acid strings into the compact format used everywhere else
    in this repository.

    This mirrors the OAS preprocessing path:
    - cast missing values safely
    - uppercase
    - remove punctuation / whitespace / non-letters
    - retain only accepted amino-acid symbols

    Args:
        seq:
            Raw sequence-like value from parquet.

    Returns:
        Cleaned amino-acid string. Empty string means unusable / missing.
    """
    if seq is None or pd.isna(seq):
        return ""
    seq = str(seq).upper().replace(" ", "")
    seq = AA_ONLY.sub("", seq)
    return "".join(ch for ch in seq if ch in VALID_AA)


def _json_default(value: object) -> object:
    """
    Coerce the non-JSON-native types ``pd.read_parquet`` produces.

    The nested ``metadata`` struct is passed through into the record verbatim, and
    parquet list fields (e.g. ``target_chains``) arrive as ``numpy.ndarray`` while
    numeric scalars arrive as ``numpy`` scalar types. ``json.dumps`` raises
    ``TypeError: Object of type ndarray is not JSON serializable`` on those, and
    the serialization happens in ``JsonlWriter.write`` -- OUTSIDE the per-row
    guard -- so a single such row aborted the whole run, discarded every shard
    already processed, and left an orphan ``.tmp``. That is exactly the failure
    the per-row guard's own comment claims to prevent.

    Anything still unrecognized falls back to ``str`` rather than raising: this is
    passthrough provenance metadata, so preserving an approximate rendering is
    strictly better than losing the corpus.
    """
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, (set, frozenset, tuple)):
        return list(value)
    return str(value)


def clean_text(value: object) -> str:
    """
    Normalize generic metadata text fields without over-interpreting them.

    Args:
        value:
            Raw scalar value from parquet or nested metadata.

    Returns:
        Trimmed string, or empty string when missing.
    """
    if value is None or pd.isna(value):
        return ""
    return str(value).strip()


def normalize_bool(value: object) -> Optional[bool]:
    """
    Conservative boolean parser used for parquet scalar fields.

    Args:
        value:
            Raw scalar.

    Returns:
        True / False when confidently parseable, else None.
    """
    if value is None or pd.isna(value):
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, numbers.Real):
        # Real numeric 0 / 1 (numpy ints and floats included) are booleans; NaN, inf and
        # anything else out of domain stay unknown rather than falling through to text.
        if value == 1:
            return True
        if value == 0:
            return False
        return None
    text = str(value).strip().upper()
    if text in BOOLEAN_TRUE:
        return True
    if text in BOOLEAN_FALSE:
        return False
    return None


def safe_float(value: object, default: Optional[float] = None) -> Optional[float]:
    """
    Parse one numeric field while tolerating noisy strings.

    Args:
        value:
            Raw scalar value.
        default:
            Value returned when parsing fails.

    Returns:
        Parsed float, or default.
    """
    if value is None or pd.isna(value):
        return default
    text = str(value).strip()
    if not text:
        return default
    try:
        out = float(text)
    except ValueError:
        return default
    if math.isnan(out) or math.isinf(out):
        return default
    return out


def deterministic_split(key: str, val_percent: int = 10) -> str:
    """
    Deterministically assign a row to train/val.

    The key should reflect the grouping choice we care about. For this dataset,
    we usually want target-aware grouping to reduce leakage, so callers should
    pass a target-derived key rather than a row id when possible.

    Args:
        key:
            Stable grouping string.
        val_percent:
            Fraction of examples routed to validation.

    Returns:
        "train" or "val".
    """
    h = hashlib.sha1(key.encode("utf-8")).hexdigest()
    bucket = int(h[:8], 16) % 100
    return "val" if bucket < val_percent else "train"


def locate_cdr3_span(sequence: str, cdr3_aa: str) -> tuple[Optional[int], Optional[int]]:
    """
    Find one unique CDR3 span inside a cleaned variable-domain sequence.

    We intentionally require a unique match. If the substring appears more than
    once, we return None/None rather than silently choosing the wrong span.

    Args:
        sequence:
            Cleaned variable-domain amino-acid sequence.
        cdr3_aa:
            Cleaned CDR3 amino-acid sequence.

    Returns:
        Tuple `(start, end)` using zero-based, end-exclusive indexing.
    """
    if not sequence or not cdr3_aa:
        return None, None

    starts = []
    start = sequence.find(cdr3_aa)
    while start != -1:
        starts.append(start)
        start = sequence.find(cdr3_aa, start + 1)

    if len(starts) != 1:
        return None, None

    s = starts[0]
    e = s + len(cdr3_aa)
    return s, e


def normalize_confidence(value: object) -> str:
    """
    Normalize confidence into a small stable vocabulary.

    Args:
        value:
            Raw parquet confidence field.

    Returns:
        Lowercase confidence label, or "unknown".
    """
    text = clean_text(value).lower()
    return text if text else "unknown"


def normalize_metadata_dict(value: object) -> Dict[str, object]:
    """
    Ensure the nested parquet metadata field is always a plain dictionary.

    Args:
        value:
            Raw `metadata` parquet field.

    Returns:
        Dictionary suitable for downstream access and JSON serialization.
    """
    if isinstance(value, dict):
        return value
    return {}


def normalize_target_name(text: str) -> str:
    """
    Canonicalize noisy target names for grouping / split assignment.

    Args:
        text:
            Raw target name.

    Returns:
        Lowercased, punctuation-normalized target name.
    """
    text = clean_text(text).lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    return text.strip("_")


def canonicalize_accession(value: object) -> str:
    """
    Canonicalize a UniProt/PDB accession for leakage-aware grouping.

    A leakage-aware split must group all rows of one biological target, but raw
    accessions from heterogeneous sources carry character-level noise that
    splits the same target across train/val. This lowercases, trims, drops any
    chain/assembly suffix introduced by a separator (``6XYZ_A`` / ``6xyz.A`` ->
    ``6xyz``), and drops a trailing UniProt isoform/version suffix (``P12345-2``
    -> ``p12345``). UniProt and PDB accessions contain no internal ``_``/``.``,
    so this is safe for both.
    """
    text = clean_text(value).lower().strip()
    if not text:
        return ""
    text = re.split(r"[\s_.]", text, maxsplit=1)[0]
    text = re.sub(r"-\d+$", "", text)
    return text


def extract_target_fields(metadata: Dict[str, object]) -> Dict[str, str]:
    """
    Pull out the most important target identity fields from nested metadata.

    These fields are central for:
    - leakage-aware split assignment
    - dataset auditing
    - later antigen-family analysis

    Args:
        metadata:
            Normalized nested metadata dict.

    Returns:
        Dictionary with cleaned target descriptors.
    """
    return {
        "target_name": clean_text(metadata.get("target_name")),
        "target_pdb": clean_text(metadata.get("target_pdb")),
        "target_uniprot": clean_text(metadata.get("target_uniprot")),
        "source_url": clean_text(metadata.get("source_url")),
    }


def build_target_key(metadata: Dict[str, object], antigen_sequence: str) -> str:
    """
    Build a stable target grouping key used for leakage-aware splitting.

    Priority:
    1. UniProt when present
    2. PDB code when present
    3. normalized target name when present
    4. fallback hash of antigen sequence

    Args:
        metadata:
            Nested metadata dict.
        antigen_sequence:
            Cleaned antigen sequence.

    Returns:
        Stable target-group key.
    """
    fields = extract_target_fields(metadata)
    uniprot = canonicalize_accession(fields["target_uniprot"])
    if uniprot:
        return f"uniprot:{uniprot}"
    pdb = canonicalize_accession(fields["target_pdb"])
    if pdb:
        return f"pdb:{pdb}"
    normalized_name = normalize_target_name(fields["target_name"])
    if normalized_name:
        return f"name:{normalized_name}"
    antigen_hash = hashlib.sha1(antigen_sequence.encode("utf-8")).hexdigest()[:16]
    return f"antigen_sha1:{antigen_hash}"


# --------------------------------------------------------------------------- #
# Canonical target identity
#
# `build_target_key` above picks the FIRST available identifier out of four
# mutually exclusive branches, with no reconciliation between them. One antigen
# annotated once with a UniProt accession and once with only a PDB code
# therefore produced two keys, and `deterministic_split` hashed each one
# independently -- so the same biological target could land in train under one
# alias and in val under another. That is exactly the leakage the
# target-aware split exists to prevent.
#
# The replacement treats target identity as a graph. Every identifier a source
# record carries becomes a namespaced node; identifiers seen together on ONE
# record are joined; the antigen sequence hash is itself a node, so records
# sharing a byte-identical antigen are joined through it. Connected components
# are the biological targets, and each component's id is derived from its
# SORTED nodes, never from the order records were read in.
#
# Deliberately NOT included: any fuzzy or approximate name matching. Merging
# "spike protein" with "spike protein s1" requires a separately reviewed
# biological-name policy; only exact normalized equality merges here.
# --------------------------------------------------------------------------- #

# Lower rank wins when choosing a component's representative node. UniProt is
# the most stable cross-source identifier, a PDB code the next, a normalized
# name the least, and a sequence hash is a fallback that names no database
# entry at all. Ranking (rather than plain lexicographic sorting) is what keeps
# a merged component labelled by its strongest identifier.
TARGET_NAMESPACE_RANK = {"uniprot": 0, "pdb": 1, "name": 2, "seq": 3}


def target_node_sort_key(node: str) -> Tuple[int, str]:
    """
    Order identity nodes by namespace strength, then lexicographically.

    Args:
        node:
            Namespaced identity node, e.g. ``"uniprot:p12345"``.

    Returns:
        Sort key. Unknown namespaces sort after every known one.
    """
    namespace = node.split(":", 1)[0]
    return (TARGET_NAMESPACE_RANK.get(namespace, len(TARGET_NAMESPACE_RANK)), node)


def extract_target_nodes(metadata: Dict[str, object], antigen_sequence: str) -> List[str]:
    """
    Normalize one source record's target identifiers into namespaced nodes.

    Only identity is read here. Labels, affinities and confidences are never
    consulted, so supervision cannot influence which rows are grouped together
    and therefore cannot influence the split.

    Args:
        metadata:
            Nested metadata dict (or any mapping carrying the target fields).
        antigen_sequence:
            Cleaned antigen sequence. Contributes a ``seq:`` node when present,
            which is what links two records annotated with different accessions
            over a byte-identical antigen.

    Returns:
        Sorted, de-duplicated node list. Empty when the row carries no usable
        target identity at all.
    """
    fields = extract_target_fields(metadata)
    nodes = set()

    uniprot = canonicalize_accession(fields["target_uniprot"])
    if uniprot:
        nodes.add(f"uniprot:{uniprot}")
    pdb = canonicalize_accession(fields["target_pdb"])
    if pdb:
        nodes.add(f"pdb:{pdb}")
    normalized_name = normalize_target_name(fields["target_name"])
    if normalized_name:
        nodes.add(f"name:{normalized_name}")
    if antigen_sequence:
        # SHA-256 rather than the legacy truncated SHA-1: this node participates
        # in merging, so an accidental collision would fuse two real targets.
        digest = hashlib.sha256(antigen_sequence.encode("utf-8")).hexdigest()[:32]
        nodes.add(f"seq:{digest}")

    return sorted(nodes, key=target_node_sort_key)


def canonical_target_id_from_nodes(nodes: Sequence[str]) -> str:
    """
    Pick one component's id from its node set.

    Derived purely from the sorted nodes, so it does not depend on the order
    records were encountered. Nodes are never shared between components, so the
    representative is unique to its component.

    Args:
        nodes:
            All nodes belonging to one component.

    Returns:
        The strongest node, or "" when there are none.
    """
    if not nodes:
        return ""
    return min(nodes, key=target_node_sort_key)


class TargetIdentityIndex:
    """
    Union-find over target identity nodes, built in a first pass over the input.

    Usage is strictly two-phase: ``observe_row`` for every input row, then
    ``finalize()``, then ``canonical_id`` / ``stats`` for the write pass. Edges
    are collected as a set and only resolved in ``finalize``, so the resulting
    partition -- and every id derived from it -- is independent of the order
    rows arrived in.
    """

    def __init__(self) -> None:
        self._nodes: set = set()
        # Identifier-to-identifier links: two named identifiers co-occurring on
        # one source record. These are the alias merges.
        self._alias_edges: set = set()
        # Links through an antigen sequence hash. Counted separately because
        # "we merged these because a curator wrote both names on one row" and
        # "we merged these because the antigen sequences are byte-identical"
        # are different evidence and deserve separate reporting.
        self._sequence_edges: set = set()
        self._canonical: Dict[str, str] = {}
        self._rows_without_identity = 0
        self._rows_without_identifier = 0
        self._component_count = 0
        self._alias_merges = 0
        self._sequence_merges = 0
        self._finalized = False

    def observe(self, nodes: Sequence[str]) -> None:
        """
        Record one source row's identity nodes and the edges between them.

        Args:
            nodes:
                Nodes from `extract_target_nodes` for one row.
        """
        if self._finalized:
            raise RuntimeError("TargetIdentityIndex.observe after finalize()")
        if not nodes:
            self._rows_without_identity += 1
            self._rows_without_identifier += 1
            return

        identifiers = [node for node in nodes if not node.startswith("seq:")]
        sequence_nodes = [node for node in nodes if node.startswith("seq:")]
        if not identifiers:
            self._rows_without_identifier += 1

        self._nodes.update(nodes)
        # Star edges from the first identifier are enough: union is transitive,
        # so a star spans the same component as a clique at a fraction of the
        # edge count.
        for other in identifiers[1:]:
            self._alias_edges.add((identifiers[0], other))
        for sequence_node in sequence_nodes:
            for identifier in identifiers:
                self._sequence_edges.add((sequence_node, identifier))

    def observe_row(self, row: Dict[str, object]) -> List[str]:
        """
        Convenience wrapper: derive nodes from a raw input row and observe them.

        Args:
            row:
                One parquet row converted to a dict.

        Returns:
            The nodes that were observed.
        """
        nodes = extract_target_nodes(
            normalize_metadata_dict(row.get("metadata")),
            clean_aa_sequence(row.get("antigen_sequence")),
        )
        self.observe(nodes)
        return nodes

    @staticmethod
    def _resolve(parent: Dict[str, str], node: str) -> str:
        root = node
        while parent[root] != root:
            root = parent[root]
        while parent[node] != root:
            parent[node], node = root, parent[node]
        return root

    @classmethod
    def _components(cls, nodes: set, edges: Sequence[Tuple[str, str]]) -> Dict[str, str]:
        parent = {node: node for node in nodes}
        for left, right in edges:
            left_root = cls._resolve(parent, left)
            right_root = cls._resolve(parent, right)
            if left_root != right_root:
                # Deterministic orientation. The partition does not depend on it,
                # but a stable parent array keeps debugging output reproducible.
                if target_node_sort_key(left_root) <= target_node_sort_key(right_root):
                    parent[right_root] = left_root
                else:
                    parent[left_root] = right_root
        return {node: cls._resolve(parent, node) for node in nodes}

    def finalize(self) -> None:
        """
        Resolve every component and derive its canonical id.

        Merge counts come from two staged resolutions of the same edge set:
        alias edges alone, then alias plus sequence edges. Both are counted over
        NAMED identifier nodes only. A row's own antigen-sequence node always
        attaches to that row's identifiers, and counting those would report a
        "merge" for every identified row while telling nobody anything; what the
        sequence count is for is the case where two DIFFERENT named targets turn
        out to carry a byte-identical antigen. Because the number of merges in a
        stage is exactly ``nodes - components`` over the same node set, both
        counts are order-independent like everything else here.
        """
        alias_edges = sorted(self._alias_edges)
        sequence_edges = sorted(self._sequence_edges)
        identifier_nodes = [node for node in self._nodes if not node.startswith("seq:")]

        alias_roots = self._components(self._nodes, alias_edges)
        identified_after_alias = len({alias_roots[node] for node in identifier_nodes})
        self._alias_merges = len(identifier_nodes) - identified_after_alias

        full_roots = self._components(self._nodes, alias_edges + sequence_edges)
        members: Dict[str, list] = {}
        for node, root in full_roots.items():
            members.setdefault(root, []).append(node)
        self._component_count = len(members)
        identified_after_sequence = len({full_roots[node] for node in identifier_nodes})
        self._sequence_merges = identified_after_alias - identified_after_sequence

        for component_members in members.values():
            canonical = canonical_target_id_from_nodes(component_members)
            for node in component_members:
                self._canonical[node] = canonical

        self._finalized = True

    def canonical_id(self, nodes: Sequence[str]) -> str:
        """
        Look up the canonical target id for one row's nodes.

        Args:
            nodes:
                Nodes from `extract_target_nodes` for one row.

        Returns:
            The component id, or "" when the row has no usable identity. Nodes
            never observed during the first pass fall back to a singleton id so
            a caller that skipped the index still gets a stable answer.
        """
        if not self._finalized:
            raise RuntimeError("TargetIdentityIndex.canonical_id before finalize()")
        if not nodes:
            return ""
        for node in nodes:
            canonical = self._canonical.get(node)
            if canonical:
                return canonical
        return canonical_target_id_from_nodes(nodes)

    def stats(self) -> Dict[str, int]:
        """
        Report what the identity pass did, for the run summary.
        """
        if not self._finalized:
            raise RuntimeError("TargetIdentityIndex.stats before finalize()")
        return {
            "target_identity_node_count": len(self._nodes),
            "target_components": self._component_count,
            "target_alias_merges": self._alias_merges,
            "target_sequence_merges": self._sequence_merges,
            "target_rows_without_identifier": self._rows_without_identifier,
            "target_rows_without_identity": self._rows_without_identity,
        }


def build_target_identity_index(
    parquet_files: Sequence[Path],
    stats: dict,
) -> TargetIdentityIndex:
    """
    First pass: read every shard for target identity only.

    This is what makes the script two-pass. The write pass needs each row's
    component, and a component is only known once every row has been seen, so
    identity cannot be resolved while streaming. Rather than holding every
    processed record in memory, this pass keeps only the identity graph (a set
    of short strings, bounded by the number of distinct identifiers) and the
    input is read a second time to write.

    Two consequences worth stating plainly:

    - Rows later dropped by `keep_record` or by dedupe still contribute their
      identifiers here. That is deliberate: a curator writing "P12345" and
      "1ABC" on a row is evidence about the target regardless of whether that
      particular antibody survives filtering, and dropping the evidence would
      make identity depend on filter thresholds.
    - `--max-records` truncates the write pass, not this one, so ids stay a
      property of the input rather than of the cap.

    Args:
        parquet_files:
            Shards to scan, in the same order the write pass will use.
        stats:
            Mutable stats dict; only error counters are touched.

    Returns:
        A finalized `TargetIdentityIndex`.
    """
    index = TargetIdentityIndex()
    for parquet_path in tqdm(list(parquet_files), desc="identity_pass"):
        try:
            df = pd.read_parquet(parquet_path)
        except Exception:
            # The write pass reports and counts this shard; staying silent here
            # avoids emitting the same warning twice per unreadable shard.
            continue
        for _, row in df.iterrows():
            try:
                index.observe_row(row.to_dict())
            except Exception:
                stats["identity_row_errors"] += 1
                continue
    index.finalize()
    return index


def build_chain_features(
    row: Dict[str, object],
    chain_name: str,
) -> Dict[str, object]:
    """
    Derive the modeling-ready representation for one antibody chain.

    The parquet has both full expressed sequences and RIOT-numbered variable
    regions nested inside metadata. For modeling, the variable-domain alignment
    is usually the cleaner choice because it removes signal peptides / tags /
    constant regions when available. We therefore:
    - preserve the cleaned raw input sequence
    - prefer metadata `sequence_alignment_aa` as the modeling sequence
    - carry over CDR annotations and compute CDR3 span coordinates

    Args:
        row:
            One parquet row converted to a dict.
        chain_name:
            `"heavy"` or `"light"`.

    Returns:
        Dictionary of derived chain features.
    """
    metadata = normalize_metadata_dict(row.get("metadata"))
    numbering = metadata.get(f"{chain_name}_riot_numbering")
    if not isinstance(numbering, dict):
        numbering = {}

    raw_sequence = clean_aa_sequence(row.get(f"{chain_name}_sequence"))
    aligned_sequence = clean_aa_sequence(numbering.get("sequence_alignment_aa"))
    model_sequence = aligned_sequence or raw_sequence
    sequence_source = "metadata_sequence_alignment_aa" if aligned_sequence else "raw_sequence"

    cdr1_aa = clean_aa_sequence(numbering.get("cdr1_aa"))
    cdr2_aa = clean_aa_sequence(numbering.get("cdr2_aa"))
    cdr3_aa = clean_aa_sequence(numbering.get("cdr3_aa"))
    # Compute the HCDR3 span only against the variable-domain alignment so the
    # coordinate origin is consistent across rows. When no alignment is present
    # the raw sequence is still kept as the model sequence, but we emit no span
    # rather than full-chain-relative coordinates we can't trust downstream.
    if aligned_sequence:
        cdr3_start_aa, cdr3_end_aa = locate_cdr3_span(aligned_sequence, cdr3_aa)
    else:
        cdr3_start_aa, cdr3_end_aa = None, None
    if cdr3_start_aa is not None:
        # Invariant: a stored span must slice the stored sequence back to the
        # annotated CDR3. Guaranteed here (alignment == model_sequence), so this
        # is a regression guard against future changes to span sourcing.
        assert model_sequence[cdr3_start_aa:cdr3_end_aa] == cdr3_aa, (
            "CDR3 span does not index the model sequence (coordinate-origin mismatch)"
        )

    return {
        f"{chain_name}_sequence_raw": raw_sequence,
        f"{chain_name}_variable_aa": model_sequence,
        f"{chain_name}_sequence_source": sequence_source,
        f"cdr1_aa_{chain_name}": cdr1_aa or None,
        f"cdr2_aa_{chain_name}": cdr2_aa or None,
        f"cdr3_aa_{chain_name}": cdr3_aa or None,
        f"cdr3_start_aa_{chain_name}": cdr3_start_aa,
        f"cdr3_end_aa_{chain_name}": cdr3_end_aa,
    }


def parse_binder_label(affinity_type: str, processed_measurement: object) -> Optional[int]:
    """
    Convert explicitly boolean assay rows into a binary binding label.

    We intentionally keep this conservative. Only rows whose `affinity_type`
    says `bool` are converted. Everything else stays unlabeled here and can be
    handled later by task-specific code.

    Args:
        affinity_type:
            Cleaned affinity type.
        processed_measurement:
            Raw processed measurement field.

    Returns:
        1, 0, or None.
    """
    if affinity_type.strip().lower() != "bool":
        return None
    numeric = safe_float(processed_measurement)
    if numeric is None:
        parsed = normalize_bool(processed_measurement)
        if parsed is None:
            return None
        return 1 if parsed else 0
    return 1 if numeric > 0.5 else 0


def infer_is_strong_binder(
    affinity_type: str,
    affinity_raw: object,
    processed_measurement: object,
    *,
    normalized_kd_molar: float | None = None,
) -> bool:
    """
    Return the conservative strong-binder flag used for the first
    antibody-antigen compatibility stage.

    Current policy:
    - explicit boolean binder rows with positive labels
    - fuzzy assay rows labeled "h"
    - kd rows with Kd <= 1 nM (molar values <= 1e-9, or nanomolar values <= 1.0)
    - -log KD rows with processed measurement >= 9

    The decision tree itself lives in ``smallAntibodyGen.data.affinity``, shared
    with the reader-side fallback in ``data/MLMCollator.py`` so the two cannot
    drift apart. THIS function keeps the producer's own coercion (pandas-aware
    ``clean_text`` / ``safe_float`` / ``parse_binder_label``), which parses
    numeric strings and treats ``pd.NA`` as missing -- the reader's json-side
    coercion does neither, and conflating them would change what this producer
    labels.
    """
    normalized_type = clean_text(affinity_type).lower()
    # Resolve the fuzzy marker here so a present-but-falsy processed measurement
    # (0, 0.0, False) is not treated as absent and silently replaced by
    # affinity_raw -- `clean_text` stringifies first, so "0.0" is truthy.
    marker = clean_text(processed_measurement) or clean_text(affinity_raw)
    return affinity_rules.is_strong_binder_from_fields(
        affinity_type=normalized_type,
        marker=marker,
        measurement=safe_float(processed_measurement),
        binder_label=parse_binder_label(affinity_type, processed_measurement),
        normalized_kd_molar=normalized_kd_molar,
    )


def load_kd_units(path: Path | None) -> dict[str, str]:
    """Read explicit dataset declarations; never derive a mapping from values."""
    if path is None:
        return {}

    def unique_pairs(pairs):
        result = {}
        for key, value in pairs:
            if key in result:
                raise affinity_rules.AffinityValidationError(f"duplicate KD unit mapping for {key!r}")
            result[key] = value
        return result

    mapping = json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=unique_pairs)
    if not isinstance(mapping, dict):
        raise affinity_rules.AffinityValidationError("KD units JSON must be a dataset-to-unit object")
    validated = {}
    for dataset, unit in mapping.items():
        if not isinstance(dataset, str) or not dataset.strip() or dataset != dataset.strip():
            raise affinity_rules.AffinityValidationError(f"invalid dataset key in KD units JSON: {dataset!r}")
        validated[dataset] = affinity_rules.normalize_kd_unit(unit)
    return validated


def resolve_kd_metadata(row: Dict[str, object], measurement: float | None,
                        args: argparse.Namespace) -> dict[str, str]:
    """Resolve units of processed KD, recording declarations or legacy inference."""
    if affinity_rules.normalize_affinity_type(row.get("affinity_type")) != "kd":
        return {}
    declaration = row.get("kd_unit")
    absent = (declaration is None or declaration is pd.NA
              or isinstance(declaration, float) and math.isnan(declaration))
    row_unit = None if absent else affinity_rules.normalize_kd_unit(declaration)
    # Missing measurements stay unlabelled. An explicit row declaration must
    # not turn a malformed marked row into legacy data.
    if measurement is None and row_unit is None:
        return {}
    dataset = clean_text(row.get("dataset"))
    mapped_unit = getattr(args, "kd_units_by_dataset", {}).get(dataset)
    if row_unit is not None and mapped_unit is not None and row_unit != mapped_unit:
        raise affinity_rules.AffinityValidationError(
            f"dataset {dataset!r}: row KD unit {row_unit!r} conflicts with mapping {mapped_unit!r}"
        )
    if row_unit is not None:
        unit, policy = row_unit, "explicit-row-v1"
    elif mapped_unit is not None:
        unit, policy = mapped_unit, "explicit-dataset-v1"
    elif getattr(args, "legacy_kd_unit_heuristic", False):
        unit = "nM" if measurement >= KD_MOLAR_NANOMOLAR_BOUNDARY else "M"
        policy = "legacy-magnitude-v1"
    else:
        raise affinity_rules.AffinityValidationError(
            f"dataset {dataset!r}: numeric KD has no declared processed-measurement unit; "
            "provide kd_unit or --kd-units-json, or explicitly request --legacy-kd-unit-heuristic"
        )
    metadata = {"kd_unit": unit, "kd_unit_policy": policy}
    affinity_rules.kd_molar_from_record({
        "affinity_type": "kd", "processed_measurement_float": measurement, **metadata,
    })
    return metadata


def guess_kd_unit_label(median_kd: float) -> str:
    """
    Describe the legacy median heuristic, not evidence of physical units.

    Retained for historical diagnostics and callers of the field-only inference
    helper. It describes a guess about the median, never a unit validation rule.

    Args:
        median_kd:
            Median raw processed measurement across one dataset's kd rows.

    Returns:
        "molar?" below the molar/nanomolar boundary, else "nanomolar?".
    """
    return "molar?" if median_kd < KD_MOLAR_NANOMOLAR_BOUNDARY else "nanomolar?"


def keep_record(
    *,
    heavy_variable_aa: str,
    light_variable_aa: str,
    antigen_sequence: str,
    confidence: str,
    args: argparse.Namespace,
) -> tuple[bool, str]:
    """
    Centralized row-level filtering policy for parquet preprocessing.

    This function is intentionally narrow and explicit so future experiments can
    relax or tighten individual criteria without rewriting the whole script.

    Args:
        heavy_variable_aa:
            Modeling heavy-chain sequence.
        light_variable_aa:
            Modeling light-chain sequence.
        antigen_sequence:
            Cleaned antigen sequence.
        confidence:
            Normalized confidence label.
        args:
            Parsed CLI args.

    Returns:
        Tuple `(keep, reason)`.
    """
    if not heavy_variable_aa:
        return False, "missing_heavy"
    if len(heavy_variable_aa) < args.min_heavy or len(heavy_variable_aa) > args.max_heavy:
        return False, "heavy_length_out_of_range"

    if light_variable_aa:
        if len(light_variable_aa) < args.min_light or len(light_variable_aa) > args.max_light:
            return False, "light_length_out_of_range"

    if not antigen_sequence:
        return False, "missing_antigen"
    if len(antigen_sequence) < args.min_antigen or len(antigen_sequence) > args.max_antigen:
        return False, "antigen_length_out_of_range"

    allowed_confidence = {item.strip().lower() for item in args.allowed_confidence.split(",") if item.strip()}
    if allowed_confidence and confidence not in allowed_confidence:
        return False, "confidence_filtered"

    return True, "kept"


def build_processed_record(
    row: Dict[str, object],
    shard_name: str,
    row_idx: int,
    args: argparse.Namespace,
    identity_index: Optional[TargetIdentityIndex] = None,
) -> tuple[Optional[Dict[str, object]], str]:
    """
    Normalize one parquet row into the processed schema used by later stages.

    Args:
        row:
            One parquet row converted to a dict.
        shard_name:
            Source parquet shard file name.
        row_idx:
            Zero-based row index inside this shard.
        args:
            Parsed CLI args.
        identity_index:
            Finalized index from the first pass. When omitted, the row is
            treated as its own component -- correct for a single row, but it
            cannot see aliases that only appear on other rows.

    Returns:
        Tuple `(record, reason)`. `record` is None when filtering drops the row.
    """
    metadata = normalize_metadata_dict(row.get("metadata"))
    heavy = build_chain_features(row, "heavy")
    light = build_chain_features(row, "light")

    antigen_sequence = clean_aa_sequence(row.get("antigen_sequence"))
    confidence = normalize_confidence(row.get("confidence"))
    affinity_type = clean_text(row.get("affinity_type"))
    affinity_raw = clean_text(row.get("affinity"))
    processed_measurement_raw = clean_text(row.get("processed_measurement"))
    processed_measurement_float = safe_float(row.get("processed_measurement"))
    binder_label = parse_binder_label(affinity_type, row.get("processed_measurement"))
    keep, reason = keep_record(
        heavy_variable_aa=heavy["heavy_variable_aa"],
        light_variable_aa=light["light_variable_aa"],
        antigen_sequence=antigen_sequence,
        confidence=confidence,
        args=args,
    )
    if not keep:
        return None, reason

    kd_metadata = resolve_kd_metadata(row, processed_measurement_float, args)
    kd_molar = affinity_rules.kd_molar_from_record({
        "affinity_type": affinity_type,
        "processed_measurement_float": processed_measurement_float,
        **kd_metadata,
    })
    is_strong_binder = infer_is_strong_binder(
        affinity_type=affinity_type,
        affinity_raw=affinity_raw,
        processed_measurement=row.get("processed_measurement"),
        normalized_kd_molar=kd_molar,
    )

    target_fields = extract_target_fields(metadata)
    # Legacy/audit only. Kept so a corpus can be compared against one written
    # before canonical identity existed; it is no longer what the split follows.
    target_key = build_target_key(metadata, antigen_sequence)
    identity_nodes = extract_target_nodes(metadata, antigen_sequence)
    if identity_index is not None:
        canonical_target_id = identity_index.canonical_id(identity_nodes)
    else:
        canonical_target_id = canonical_target_id_from_nodes(identity_nodes)
    # A row with no identifier and no antigen sequence has no identity to group
    # on; fall back to the legacy key so it still gets a stable, if ungrouped,
    # split rather than an empty hash input.
    if not canonical_target_id:
        canonical_target_id = target_key
    split = deterministic_split(canonical_target_id, val_percent=args.val_percent)

    heavy_variable_aa = str(heavy["heavy_variable_aa"])
    light_variable_aa = str(light["light_variable_aa"])

    return {
        "record_id": f"{shard_name}:{row_idx}",
        "source_file": shard_name,
        "dataset": clean_text(row.get("dataset")),
        "source_url": target_fields["source_url"],
        "target_name": target_fields["target_name"],
        "target_pdb": target_fields["target_pdb"],
        "target_uniprot": target_fields["target_uniprot"],
        "target_key": target_key,
        "canonical_target_id": canonical_target_id,
        "target_identity_nodes": identity_nodes,
        "split": split,
        "sequence": heavy_variable_aa,
        "locus": "PAIRED_ANTIGEN",
        "chain_group": "paired_antigen",
        "length": len(heavy_variable_aa) + len(light_variable_aa),
        "sequence_heavy": heavy_variable_aa,
        "sequence_light": light_variable_aa or None,
        "sequence_antigen": antigen_sequence,
        "heavy_sequence_raw": heavy["heavy_sequence_raw"] or None,
        "light_sequence_raw": light["light_sequence_raw"] or None,
        "heavy_sequence_source": heavy["heavy_sequence_source"],
        "light_sequence_source": light["light_sequence_source"],
        "heavy_locus": "IGH",
        "light_locus": None,
        "is_paired": bool(heavy_variable_aa and light_variable_aa),
        "is_nanobody": bool(normalize_bool(row.get("nanobody"))),
        "scfv": bool(normalize_bool(row.get("scfv"))),
        "confidence": confidence,
        "affinity_type": affinity_type,
        "affinity_raw": affinity_raw or None,
        "processed_measurement_raw": processed_measurement_raw or None,
        "processed_measurement_float": processed_measurement_float,
        "binder_label": binder_label,
        "is_strong_binder": is_strong_binder,
        **kd_metadata,
        "cdr1_aa_heavy": heavy["cdr1_aa_heavy"],
        "cdr2_aa_heavy": heavy["cdr2_aa_heavy"],
        "cdr3_aa": heavy["cdr3_aa_heavy"],
        "cdr3_aa_heavy": heavy["cdr3_aa_heavy"],
        "cdr3_start_aa": heavy["cdr3_start_aa_heavy"],
        "cdr3_end_aa": heavy["cdr3_end_aa_heavy"],
        "cdr3_start_aa_heavy": heavy["cdr3_start_aa_heavy"],
        "cdr3_end_aa_heavy": heavy["cdr3_end_aa_heavy"],
        "cdr1_aa_light": light["cdr1_aa_light"],
        "cdr2_aa_light": light["cdr2_aa_light"],
        "cdr3_aa_light": light["cdr3_aa_light"],
        "cdr3_start_aa_light": light["cdr3_start_aa_light"],
        "cdr3_end_aa_light": light["cdr3_end_aa_light"],
        "heavy_variable_aa": heavy_variable_aa,
        "light_variable_aa": light_variable_aa or None,
        "antigen_length": len(antigen_sequence),
        "metadata": metadata,
    }, "kept"


def refuse_protected_alias(path: Path, protected: Sequence[Path]) -> None:
    """
    Refuse an output path that is one of the files this run reads.

    Two spellings are compared: the resolved paths (``..``/symlinks/case
    followed) and, when both exist, ``samefile``, which also catches a hard link
    under another name. Kept local rather than imported from ``hcdr3_infill`` so
    data preparation does not pull in torch. A source that does not exist cannot
    be overwritten and is only compared by resolved path.

    Raises:
        ValueError: Naming the aliased input.
    """
    for source in protected:
        if path.resolve() == source.resolve() or (
            path.exists() and source.exists() and path.samefile(source)
        ):
            raise ValueError(
                f"refusing to write --output {path}: it is the same file as input "
                f"{source}, which this run reads. Writing the corpus there would destroy it."
            )


class JsonlGzWriter:
    """
    Minimal JSONL writer matching the repository's existing preprocessing
    pattern, with a staged commit. Output is gzip when the final path ends in
    `.gz`, plain UTF-8 text otherwise (the readers pick the same way by suffix).

    Records stream to an exclusively owned sibling stage file made by
    `tempfile.mkstemp` (`<name>.<random>.tmp`); the real output path only appears
    when `commit()` is called. This is the same atomic-write discipline as the
    checkpoint saver in `scripts/mlm_train.py` (`os.replace` is atomic on POSIX
    and Windows), and it exists so that nothing downstream can ever consume a
    half-written or sanity-check-failing corpus: a run that dies mid-write, or
    that fails the `--strict-units` check in the post-write summary, leaves the
    destination untouched rather than poisoned. The stage name is never
    `<name>.tmp`, so a file a user left at that name is neither opened nor
    deleted. Whoever creates the writer calls `discard()` on any failure that
    precedes `commit()`.

    Args:
        path:
            Final output path. Its parent is created if needed.
        protected:
            Files this run reads (shards, the KD-unit JSON). The output may not
            be any of them; checked before staging and again before the replace.
    """

    def __init__(self, path: Path, protected: Sequence[Path] = ()) -> None:
        self.path = path
        self.protected = tuple(protected)
        self.committed = False
        refuse_protected_alias(path, self.protected)
        if path.is_dir():
            raise IsADirectoryError(f"output path is a directory: {path}")
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, stage = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
        self.tmp_path = Path(stage)
        try:
            try:
                self._raw = os.fdopen(fd, "wb")
            except BaseException:
                os.close(fd)
                raise
            try:
                if path.suffix == ".gz":
                    # GzipFile does not close a file object it was handed, so
                    # close() below closes the raw handle itself.
                    self.handle = gzip.open(self._raw, "wt", encoding="utf-8")
                else:
                    self.handle = io.TextIOWrapper(self._raw, encoding="utf-8")
            except BaseException:
                self._raw.close()
                raise
        except BaseException:
            # Only reached before any caller holds the writer, so nobody else can
            # discard this stage. The unlink runs even if closing the raw handle raised.
            self.tmp_path.unlink(missing_ok=True)
            raise

    def write(self, record: Dict[str, object]) -> None:
        self.handle.write(json.dumps(record, default=_json_default) + "\n")

    def close(self) -> None:
        try:
            self.handle.close()
        finally:
            self._raw.close()

    def discard(self) -> None:
        """Close and delete the stage. No-op once committed; safe to call twice."""
        if self.committed:
            return
        try:
            self.close()
        finally:
            self.tmp_path.unlink(missing_ok=True)

    def commit(self) -> Path:
        """
        Promote the staged file onto the real output path.

        Call only once every post-write check has passed. Until then the staged
        data has no claim on `path`. Closing first means a failed flush raises
        here, before anything is replaced.

        Returns:
            The final output path.
        """
        self.close()
        refuse_protected_alias(self.path, self.protected)
        os.replace(self.tmp_path, self.path)
        self.committed = True
        return self.path


def iter_parquet_files(input_path: Path) -> Iterator[Path]:
    """
    Yield parquet shards from either a single file path or a directory.

    Args:
        input_path:
            Input file or directory.

    Yields:
        Parquet file paths in sorted order.
    """
    if input_path.is_file():
        yield input_path
        return
    for path in sorted(input_path.glob("*.parquet")):
        yield path


def supervision_signature(record: Dict[str, object]) -> dict[str, object]:
    """The normalized targets of one modeling triple, excluding provenance.

    Equivalent M/nM values and row/dataset declaration sources may collapse.
    Fuzzy markers use the reader's precedence; raw numeric spelling is not a
    target. Exact KD equality never uses rounded/floored strength scores.
    """
    affinity_type = affinity_rules.normalize_affinity_type(record.get("affinity_type"))
    measurement = record.get("processed_measurement_float")
    if affinity_type == "kd":
        measurement = affinity_rules.kd_molar_decimal_from_record(record)
    elif affinity_type == "bool":
        measurement = record.get("binder_label")
    elif affinity_type == "fuzzy":
        measurement = (clean_text(record.get("processed_measurement_raw"))
                       or clean_text(record.get("affinity_raw"))).lower()
    elif measurement is None:
        measurement = (clean_text(record.get("processed_measurement_raw"))
                       or clean_text(record.get("affinity_raw")))
    signature = {
        "dataset": record.get("dataset"), "affinity_type": affinity_type,
        "measurement": measurement, "binder_label": record.get("binder_label"),
        "is_strong_binder": bool(record.get("is_strong_binder")),
    }
    for field in ("split", "canonical_target_id", "confidence", "is_nanobody", "scfv",
                  "cdr3_aa", "cdr3_start_aa", "cdr3_end_aa",
                  "cdr3_aa_heavy", "cdr3_start_aa_heavy", "cdr3_end_aa_heavy",
                  "cdr3_aa_light", "cdr3_start_aa_light", "cdr3_end_aa_light"):
        signature[field] = record.get(field)
    return signature


def write_record(
    record: Dict[str, object],
    writer: JsonlGzWriter,
    seen: Dict[Tuple[str, str, str], Tuple[object, dict[str, object]]],
    stats: dict,
) -> bool:
    """
    Deduplicate and write one processed record.

    We deduplicate on the exact modeling triple:
    heavy variable region, light variable region, antigen sequence.

    Args:
        record:
            Processed record ready for writing.
        writer:
            Gzip JSONL writer.
        seen:
            Global map from the modeling triple to the kept record ID and
            normalized supervision signature. Conflicts are fatal.
        stats:
            Mutable stats dictionary.

    Returns:
        True when written, else False.
    """
    dedupe_key = (
        str(record.get("sequence_heavy") or ""),
        str(record.get("sequence_light") or ""),
        str(record.get("sequence_antigen") or ""),
    )
    signature = supervision_signature(record)
    if dedupe_key in seen:
        kept_id, kept_signature = seen[dedupe_key]
        if kept_signature != signature:
            stats["label_conflicts"] += 1
            raise affinity_rules.AffinityValidationError(
                "duplicate sequence triple has conflicting supervision: "
                f"record_id={kept_id!r} signature={kept_signature!r}; "
                f"record_id={record.get('record_id')!r} signature={signature!r}"
            )
        stats["duplicates_dropped"] += 1
        return False

    writer.write(record)
    seen[dedupe_key] = (record.get("record_id"), signature)
    if record.get("cdr3_aa_heavy") and record.get("cdr3_start_aa_heavy") is None:
        stats["cdr3_span_unresolved"] += 1

    stats["records_kept"] += 1
    stats["kept_by_split"][record["split"]] += 1
    stats["kept_by_dataset"][record["dataset"]] += 1
    stats["kept_by_confidence"][record["confidence"]] += 1
    affinity_type = str(record.get("affinity_type") or "missing")
    stats["kept_by_affinity_type"][affinity_type] += 1
    stats["kept_by_dataset_affinity_type"][(str(record["dataset"]), affinity_type)] += 1
    if record.get("is_paired"):
        stats["paired_records"] += 1
    else:
        stats["heavy_only_records"] += 1
    if record.get("is_nanobody"):
        stats["nanobody_records"] += 1
    if record.get("binder_label") is not None:
        stats["binder_labelable_rows"] += 1
    if record.get("binder_label") == 1:
        stats["binder_positive_records"] += 1
    elif record.get("binder_label") == 0:
        stats["binder_negative_records"] += 1
    if record.get("processed_measurement_float") is not None:
        stats["numeric_processed_measurement_rows"] += 1
    if str(record.get("affinity_type") or "").strip().lower() == "kd":
        kd_value = record.get("processed_measurement_float")
        if kd_value is not None:
            stats["kd_values_by_dataset"].setdefault(str(record["dataset"]), []).append(kd_value)
            if record.get("is_strong_binder"):
                stats["kd_strong_by_dataset"][str(record["dataset"])] += 1
    return True


def parse_args() -> argparse.Namespace:
    """
    Parse CLI args for parquet preprocessing.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Preprocess antibody-antigen parquet shards into a cleaned, "
            "leakage-aware JSONL(.gz) dataset for later antigen-conditioned stages."
        )
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=PROJECT_ROOT / "data" / "raw" / "asd-antibody-antigen",
        help="Input parquet directory or one parquet file.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "data" / "processed" / "antibody_antigen" / "antibody_antigen.jsonl.gz",
        help="Output processed JSONL(.gz) path.",
    )
    parser.add_argument("--val-percent", type=int, default=10)
    parser.add_argument("--min-heavy", type=int, default=70)
    parser.add_argument("--max-heavy", type=int, default=180)
    parser.add_argument("--min-light", type=int, default=70)
    parser.add_argument("--max-light", type=int, default=170)
    parser.add_argument("--min-antigen", type=int, default=8)
    parser.add_argument("--max-antigen", type=int, default=2048)
    parser.add_argument(
        "--allowed-confidence",
        type=str,
        default="high,very_high",
        help="Comma-separated confidence labels to keep. Empty string keeps all.",
    )
    parser.add_argument(
        "--max-records",
        type=int,
        default=None,
        help="Optional global cap for quick debugging.",
    )
    parser.add_argument(
        "--strict-units",
        action="store_true",
        help=(
            "Require explicit processed-KD units (the default). Kept for CLI "
            "compatibility; incompatible with --legacy-kd-unit-heuristic."
        ),
    )
    parser.add_argument("--kd-units-json", type=Path, default=None,
                        help="JSON object mapping dataset names to processed-KD units M or nM.")
    parser.add_argument("--legacy-kd-unit-heuristic", action="store_true",
                        help="Explicitly allow historical magnitude inference for undeclared KD; "
                             "each inferred row is labelled legacy-magnitude-v1.")
    args = parser.parse_args()
    if args.strict_units and args.legacy_kd_unit_heuristic:
        parser.error("--strict-units cannot be combined with --legacy-kd-unit-heuristic")
    return args


def main() -> None:
    """
    End-to-end parquet preprocessing driver.

    Workflow:
    1. discover parquet shards
    2. identity pass: resolve target aliases into connected components
    3. write pass: read one shard at a time
    4. convert rows into one normalized processed schema
    5. apply conservative filtering
    6. assign deterministic leakage-aware splits from the canonical target id
    7. deduplicate
    8. write JSONL (gzip when --output ends in .gz) to a stage file
    9. report stats, then commit the stage over --output

    Step 2 is why this is two-pass. A row's component is only known once every
    row has been read, so identity cannot be resolved while streaming to the
    writer. The first pass keeps only the identity graph, not the records.
    """
    args = parse_args()
    if not (0 <= args.val_percent <= 100):
        raise ValueError("--val-percent must be in [0, 100]")
    args.kd_units_by_dataset = load_kd_units(args.kd_units_json)

    parquet_files = list(iter_parquet_files(args.input))
    if not parquet_files:
        raise FileNotFoundError(f"No parquet files found under: {args.input}")

    protected = list(parquet_files)
    if args.kd_units_json is not None:
        protected.append(args.kd_units_json)
    writer = JsonlGzWriter(args.output, protected)
    try:
        publish_corpus(args, parquet_files, writer)
    except BaseException:
        # Everything from the identity pass through the commit: the stage never
        # outlives a failed run, and the previous output is not touched.
        writer.discard()
        raise


def publish_corpus(
    args: argparse.Namespace,
    parquet_files: Sequence[Path],
    writer: JsonlGzWriter,
) -> None:
    """
    Identity pass, write pass, summary and commit for one open `writer`.

    Raises on any failure and leaves `writer` for the caller to discard.
    """
    seen: Dict[Tuple[str, str, str], Tuple[object, dict[str, object]]] = {}
    stats = {
        "files_seen": 0,
        "rows_seen": 0,
        "records_kept": 0,
        "duplicates_dropped": 0,
        "paired_records": 0,
        "heavy_only_records": 0,
        "nanobody_records": 0,
        "binder_labelable_rows": 0,
        "binder_positive_records": 0,
        "binder_negative_records": 0,
        "numeric_processed_measurement_rows": 0,
        "cdr3_span_unresolved": 0,
        "label_conflicts": 0,
        "file_errors": 0,
        "row_errors": 0,
        "identity_row_errors": 0,
        "kd_values_by_dataset": {},
        "kd_strong_by_dataset": Counter(),
        "drop_reasons": Counter(),
        "kept_by_split": Counter(),
        "kept_by_dataset": Counter(),
        "kept_by_confidence": Counter(),
        "kept_by_affinity_type": Counter(),
        "kept_by_dataset_affinity_type": Counter(),
    }

    identity_index = build_target_identity_index(parquet_files, stats)
    identity_stats = identity_index.stats()

    try:
        progress = tqdm(parquet_files, desc="parquet_shards")
        for parquet_path in progress:
            stats["files_seen"] += 1
            # Only an unreadable/corrupt SHARD skips the shard. The per-row body
            # gets its own narrow guard below so one bad row (e.g. an array-valued
            # field making pd.isna raise) cannot discard the shard's remainder.
            try:
                df = pd.read_parquet(parquet_path)
            except Exception as exc:
                stats["file_errors"] += 1
                print(f"[warn] skipping unreadable shard {parquet_path.name}: {exc}")
                continue

            for row_idx, (_, row) in enumerate(df.iterrows()):
                stats["rows_seen"] += 1
                try:
                    record, reason = build_processed_record(
                        row=row.to_dict(),
                        shard_name=parquet_path.name,
                        row_idx=row_idx,
                        args=args,
                        identity_index=identity_index,
                    )
                except affinity_rules.AffinityValidationError as exc:
                    raise affinity_rules.AffinityValidationError(
                        f"[affinity-validation] {parquet_path.name}:{row_idx} "
                        f"dataset={row.get('dataset')!r}: {exc}"
                    ) from exc
                except Exception as exc:
                    stats["row_errors"] += 1
                    print(f"[warn] could not process row {parquet_path.name}:{row_idx}: {exc}")
                    continue
                if record is None:
                    stats["drop_reasons"][reason] += 1
                    continue

                # Inside the guard: serialization is part of "the per-row body",
                # and it was the step that actually escaped. `_json_default` now
                # handles the known parquet types, but a genuinely unserializable
                # row must still cost one row, not the whole run plus every shard
                # already processed.
                try:
                    write_record(record, writer, seen, stats)
                except (affinity_rules.AffinityValidationError, OSError):
                    # An OSError here is the output failing (disk full), not a bad
                    # row: counting it as a row error would publish a truncated corpus.
                    raise
                except Exception as exc:
                    stats["row_errors"] += 1
                    print(
                        f"[warn] could not write row {parquet_path.name}:{row_idx}: {exc}"
                    )
                    continue

                if args.max_records is not None and stats["records_kept"] >= args.max_records:
                    if hasattr(progress, "close"):
                        progress.close()
                    raise StopIteration
    except StopIteration:
        pass
    finally:
        writer.close()

    print("\n=== PARQUET PREPROCESS SUMMARY ===")
    print(f"input:               {args.input}")
    print(f"output:              {args.output}")
    print(f"files_seen:          {stats['files_seen']}")
    print(f"rows_seen:           {stats['rows_seen']}")
    print(f"records_kept:        {stats['records_kept']}")
    print(f"duplicates_dropped:  {stats['duplicates_dropped']}")
    print(f"paired_records:      {stats['paired_records']}")
    print(f"heavy_only_records:  {stats['heavy_only_records']}")
    print(f"nanobody_records:    {stats['nanobody_records']}")
    print(f"binder_labelable:    {stats['binder_labelable_rows']}")
    print(f"binder_positive:     {stats['binder_positive_records']}")
    print(f"binder_negative:     {stats['binder_negative_records']}")
    print(f"numeric_measurement_rows: {stats['numeric_processed_measurement_rows']}")
    print(f"cdr3_span_unresolved: {stats['cdr3_span_unresolved']}")
    print(f"label_conflicts:     {stats['label_conflicts']}")
    print(f"file_errors:         {stats['file_errors']}")
    print(f"row_errors:          {stats['row_errors']}")
    print(f"identity_row_errors: {stats['identity_row_errors']}")
    # Target identity (first pass). Printed rather than written to a sidecar
    # because this script has never emitted a stats manifest -- every statistic
    # above goes to stdout too. A manifest here would be the only structured
    # output of the run and would belong in its own change.
    print(f"target_identity_node_count: {identity_stats['target_identity_node_count']}")
    print(f"target_components:   {identity_stats['target_components']}")
    print(f"target_alias_merges: {identity_stats['target_alias_merges']}")
    print(f"target_sequence_merges: {identity_stats['target_sequence_merges']}")
    print(f"target_rows_without_identifier: {identity_stats['target_rows_without_identifier']}")
    print(f"target_rows_without_identity: {identity_stats['target_rows_without_identity']}")
    print(f"kept_by_split:       {dict(stats['kept_by_split'])}")
    print(f"kept_by_confidence:  {dict(stats['kept_by_confidence'])}")
    print(f"kept_by_affinity_type: {dict(stats['kept_by_affinity_type'])}")
    print("kd_measurements (raw values; units and policies recorded per row):")
    for dataset, values in sorted(stats["kd_values_by_dataset"].items()):
        med = statistics.median(values)
        strong = stats["kd_strong_by_dataset"][dataset]
        print(
            f"  {dataset}: n={len(values)} median={med:.3g} "
            f"min={min(values):.3g} max={max(values):.3g} strong={strong}"
        )

    print("top_datasets:")
    for key, value in stats["kept_by_dataset"].most_common(10):
        print(f"  {key}: {value}")
    print("top_dataset_affinity_type_pairs:")
    for (dataset, affinity_type), value in stats["kept_by_dataset_affinity_type"].most_common(15):
        print(f"  {dataset} x {affinity_type}: {value}")
    print("drop_reasons:")
    for key, value in stats["drop_reasons"].most_common():
        print(f"  {key}: {value}")

    if stats["records_kept"] == 0:
        if any(stats[key] for key in ("row_errors", "file_errors", "identity_row_errors")):
            raise affinity_rules.AffinityValidationError(
                "No records produced; processing errors occurred. "
                f"Output NOT written to {args.output}."
            )
        print("empty_output:        inputs were empty or every row was intentionally filtered")

    # Every post-write check above has passed, so the staged corpus may now claim
    # the real output path. Anything that raised earlier leaves args.output
    # untouched -- that is the whole point of staging (see JsonlGzWriter).
    writer.commit()
    print(f"committed:           {args.output}")


if __name__ == "__main__":
    main()
