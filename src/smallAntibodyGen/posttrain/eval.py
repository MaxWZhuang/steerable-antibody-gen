"""Closed-panel and open-space evaluation of steered policies.

``evaluate_closed_panel_boltzmann`` reports exact float64 Boltzmann statistics of a MEASURED panel under one or two requests, with
strict ternary labels (``True`` / ``False`` / ``None``): the confirmed-hit mass is a LOWER BOUND, unresolved mass is reported beside it
and nothing is ever renormalised onto the measured rows. For ``"exact_ar_full"`` at ``T = 1`` the distribution is the AR
distribution restricted to the panel; for ``"masked_pll_edit"`` it is a panel Boltzmann distribution over PLL scores, not a native
decoder distribution.

``evaluate_open_space_samples`` reports diagnostics of unmeasured draws. Every report carries the unconditional stamp
``wet_lab_status="unresolved"``, ``contains_wet_lab_hits=False`` and ``biophysical_diagnostics_not_hits``: nothing here is a hit.

Charge / pI convention (pinned, Bjellqvist constants as in Biopython 1.84 ``IsoelectricPoint``, but with the Expasy terminal pKs
below): for each supplied chain, ``Q(h) = sum_b n_b / (1 + 10^(h - pK_b)) - sum_a n_a / (1 + 10^(pK_a - h))`` with that chain's own
N and C termini (terminal-residue pKs override the generic ones); the sequence charge is the sum over chains and ``pI_seq`` is the
root of ``Q(h) = 0`` found by bisection on ``[0, 14]`` to ``1e-4`` pH units. It need not equal any dataset's ``pI_seq`` column.
"""
from __future__ import annotations

import json
import math
import re
from dataclasses import replace

import torch

from ..experiments.her2_data import CANONICAL
from ..experiments.her2_routes_serial import HEAVY
from ..policies.base import SampledSequences
from ..policies.piggen import SAMPLING_METHOD as PIGGEN_SAMPLING_METHOD, PIgGenPolicy
from .logprob import (
    LogProbBatch, check_antibodies, check_int, check_number, check_policy, check_template, frame_failures, require_common_frame,
    sequence_log_probs,
)
from .sir import SIRResult, effective_sample_size

_INDEX = {residue: index for index, residue in enumerate(CANONICAL)}
_STRATA = (("confirmed_true", True), ("confirmed_false", False), ("unresolved", None))
_MODE_NOTES = {
    "exact_ar_full": ("at T=1 the exact p-IgGen autoregressive distribution restricted to the panel; other temperatures give a tempered "
                      "panel Boltzmann distribution"),
    "exact_ar_edit_tf": "panel Boltzmann distribution over teacher-forced edit-proposal log probabilities",
    "masked_pll_edit": "panel Boltzmann distribution over PLL scores, NOT a native decoder distribution",
}

# Bjellqvist / Biopython 1.84 IsoelectricPoint constants (Expasy terminal values).
_POSITIVE_PKS = {"Nterm": 7.5, "K": 10.0, "R": 12.0, "H": 5.98}
_NEGATIVE_PKS = {"Cterm": 3.55, "D": 4.05, "E": 4.45, "C": 9.0, "Y": 10.0}
_PK_NTERMINAL = {"A": 7.59, "M": 7.0, "S": 6.93, "P": 8.36, "T": 6.82, "V": 7.44, "E": 7.7}
_PK_CTERMINAL = {"D": 4.55, "E": 4.75}
_GLYCOSYLATION = re.compile(r"(?=(N[^P][ST]))")        # zero-width lookahead: overlapping motifs are all counted


# ---------------------------------------------------------------------------------------------------------------------------
# shared helpers
# ---------------------------------------------------------------------------------------------------------------------------

def _frame_failures_ignoring_condition(first, seqs) -> list:
    base = replace(first, condition=None)
    return frame_failures(base, [replace(seq, condition=None) for seq in seqs])


def _site_matrix(sites, seqs) -> torch.Tensor:
    """``(n, |E|)`` canonical residue indices at the edit sites (``seqs`` must share the frame of ``sites``)."""
    rows = [[_INDEX[(seq.heavy if chain == HEAVY else seq.light)[index]] for chain, index in sites] for seq in seqs]
    if not rows:
        return torch.zeros((0, len(sites)), dtype=torch.long)
    return torch.tensor(rows, dtype=torch.long)


def _site_frequencies(matrix: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """``(|E|, 20)`` weighted residue frequencies per site (``weights`` has one float64 entry per row)."""
    sites = matrix.shape[1]
    return torch.zeros(sites, len(CANONICAL), dtype=torch.float64).scatter_add_(
        1, matrix.t().contiguous(), weights.unsqueeze(0).expand(sites, -1).contiguous())


def _check_labels(name: str, labels, size: int) -> list:
    if not isinstance(labels, (list, tuple)):
        raise TypeError(f"{name} is a list of True / False / None, got {type(labels).__name__}")
    if len(labels) != size:
        raise ValueError(f"{name} has {len(labels)} entries for a panel of {size}")
    for index, label in enumerate(labels):
        if label is not True and label is not False and label is not None:
            raise TypeError(f"{name}[{index}] is exactly True, False or None (never coerced), got {label!r}")
    return list(labels)


def _conjunction(left, right):
    """Three-valued AND: both true is a hit, either false a confirmed miss, anything else unresolved."""
    if left is True and right is True:
        return True
    if left is False or right is False:
        return False
    return None


def _mass(q: torch.Tensor, labels: list, value) -> float:
    mask = torch.tensor([label is value for label in labels], dtype=torch.bool)
    return float(q[mask].sum())


def _endpoint(q: torch.Tensor, labels: list) -> dict:
    hit, unresolved, miss = _mass(q, labels, True), _mass(q, labels, None), _mass(q, labels, False)
    return {"confirmed_hit_lower_bound": hit, "unresolved_mass": unresolved, "confirmed_miss_mass": miss,
            "interval": [hit, min(1.0, hit + unresolved)]}


def _contrast(plus: list, minus: list, hits: dict, unresolved: dict) -> dict:
    gained = sum(hits[cell] for cell in plus)
    lost = sum(hits[cell] for cell in minus)
    return {"value": gained - lost,
            "lower_bound": gained - sum(hits[cell] + unresolved[cell] for cell in minus),
            "upper_bound": sum(hits[cell] + unresolved[cell] for cell in plus) - lost}


def _cross_request(endpoints: dict, keys: list):
    """Rows are the generating request, columns the measured endpoint. ``None`` for a single request."""
    if len(keys) != 2:
        return None
    a, b = keys
    hits = {(row, column): endpoints[row][column]["confirmed_hit_lower_bound"] for row in keys for column in keys}
    unresolved = {(row, column): endpoints[row][column]["unresolved_mass"] for row in keys for column in keys}
    cells = {"M_AA": (a, a), "M_BA": (b, a), "M_BB": (b, b), "M_AB": (a, b)}
    return {"request_A": a, "request_B": b,
            "hit_matrix_lower_bound": {name: hits[cell] for name, cell in cells.items()},
            "unresolved_matrix": {name: unresolved[cell] for name, cell in cells.items()},
            "gain_A": _contrast([(a, a)], [(b, a)], hits, unresolved),
            "gain_B": _contrast([(b, b)], [(a, b)], hits, unresolved),
            "diagonal_minus_off_diagonal": _contrast([(a, a), (b, b)], [(b, a), (a, b)], hits, unresolved)}


def _expected_hamming(matrix: torch.Tensor, q: torch.Tensor) -> float:
    """``sum_s (1 - sum_a f_sa^2)`` written as ``sum f (1 - f)`` (equal for normalised ``f``, termwise nonnegative); residues."""
    frequencies = _site_frequencies(matrix, q)
    return float((frequencies * (1.0 - frequencies)).sum())


def _label_counts(labels: list) -> dict:
    return {"true": sum(label is True for label in labels), "false": sum(label is False for label in labels),
            "unresolved": sum(label is None for label in labels)}


def _top_k_counts(prefix: list, labels: list, identities: list) -> dict:
    hits = [index for index in prefix if labels[index] is True]
    return {"hits": len(hits), "unresolved": sum(labels[index] is None for index in prefix),
            "misses": sum(labels[index] is False for index in prefix), "distinct_successes": len({identities[i] for i in hits})}


def _top_k(scores: dict, identities: list, requested: dict, joint: dict, keys: list, top_ks: list) -> dict:
    """One descending sort per generating request (ties by identity), then nested prefixes; ``k`` stays the denominator."""
    report = {}
    for key in keys:
        values = scores[key].tolist()
        order = sorted(range(len(values)), key=lambda index: (-values[index], identities[index]))
        per_budget = {}
        for budget in top_ks:
            prefix = order[:budget]
            per_budget[str(budget)] = {
                "requested_budget": budget, "filled_slots": len(prefix), "unfilled_slots": budget - len(prefix),
                "endpoints": {column: _top_k_counts(prefix, requested[column], identities) for column in keys},
                "joint_endpoints": {column: _top_k_counts(prefix, joint[column], identities) for column in keys}}
        report[key] = per_budget
    return report


# ---------------------------------------------------------------------------------------------------------------------------
# closed panel
# ---------------------------------------------------------------------------------------------------------------------------

def evaluate_closed_panel_boltzmann(
    panel: list,
    policy_scores: dict,
    ref_scores: dict,
    requested_labels: dict,
    *,
    temperatures: list,
    downstream_labels: list | None = None,
    top_ks: tuple = (20, 50, 100),
    assay_metadata: dict | None = None,
) -> dict:
    """Exact Boltzmann statistics of a measured panel ``H`` under one or two requests (see the module docstring).

    ``policy_scores`` / ``ref_scores`` / ``requested_labels`` are keyed by request name (one or two keys, identical everywhere);
    scores are ``LogProbBatch`` rows aligned with ``panel`` and share one objective mode. ``requested_labels[c]`` is the ternary
    endpoint of request ``c``; ``downstream_labels`` is an independent ternary assay (absent means every row unresolved, never an
    automatic pass). Threshold construction, assay units and holdout custody stay with the caller; ``assay_metadata`` is carried."""
    panel = check_antibodies("panel", panel)
    size = len(panel)
    identities = [seq.identity() for seq in panel]
    if len(set(identities)) != size:
        raise ValueError("panel sequence identities are unique")
    if panel[0].edit_spans or not panel[0].edit_sites:
        raise ValueError("the panel names fixed-length edit_sites and no edit_spans")
    if _frame_failures_ignoring_condition(panel[0], panel):
        raise ValueError("the panel rows do not share one edit frame (chain lengths, immutable residues, edit_sites)")
    for name, value in (("policy_scores", policy_scores), ("ref_scores", ref_scores), ("requested_labels", requested_labels)):
        if not isinstance(value, dict):
            raise TypeError(f"{name} is a dict keyed by request name, got {type(value).__name__}")
        for key in value:
            if type(key) is not str or not key:
                raise TypeError(f"{name} keys are nonempty text, got {key!r}")
    keys = sorted(policy_scores)
    if set(ref_scores) != set(keys) or set(requested_labels) != set(keys):
        raise ValueError("policy_scores, ref_scores and requested_labels name the same requests")
    if len(keys) not in (1, 2):
        raise ValueError(f"one or two requests are supported, got {len(keys)}")
    modes, scores = set(), {"policy": {}, "reference": {}}
    for side, source in (("policy", policy_scores), ("reference", ref_scores)):
        for key in keys:
            batch = source[key]
            if not isinstance(batch, LogProbBatch):
                raise TypeError(f"{side} scores for {key!r} are a LogProbBatch, got {type(batch).__name__}")
            if tuple(batch.values.shape) != (size,):
                raise ValueError(f"{side} scores for {key!r} have shape {tuple(batch.values.shape)}, the panel has {size} rows")
            values = batch.values.detach().to("cpu", torch.float64)
            if not bool(torch.isfinite(values).all()):
                raise ValueError(f"{side} scores for {key!r} are finite")
            modes.add(batch.mode)
            scores[side][key] = values
    if len(modes) != 1:
        raise ValueError(f"every score batch shares one objective mode, got {sorted(modes)}")
    mode = modes.pop()
    requested = {key: _check_labels(f"requested_labels[{key!r}]", requested_labels[key], size) for key in keys}
    downstream = [None] * size if downstream_labels is None else _check_labels("downstream_labels", downstream_labels, size)
    joint = {key: [_conjunction(left, right) for left, right in zip(requested[key], downstream)] for key in keys}
    if not isinstance(temperatures, (list, tuple)) or not temperatures:
        raise TypeError("temperatures is a nonempty list of positive numbers")
    temperature_list = [check_number("temperature", value, positive=True) for value in temperatures]
    if not isinstance(top_ks, (list, tuple)):
        raise TypeError(f"top_ks is a tuple of positive ints, got {type(top_ks).__name__}")
    budgets = [check_int("top_k", value) for value in top_ks]
    if assay_metadata is not None and not isinstance(assay_metadata, dict):
        raise TypeError(f"assay_metadata is a dict or None, got {type(assay_metadata).__name__}")
    metadata = None if assay_metadata is None else json.loads(json.dumps(assay_metadata, allow_nan=False))

    matrix = _site_matrix(panel[0].edit_sites, panel)
    by_temperature = []
    for temperature in temperature_list:
        distributions = {side: {key: torch.softmax(scores[side][key] / temperature, dim=0) for key in keys} for side in scores}
        log_partitions = {side: {key: float(torch.logsumexp(scores[side][key] / temperature, dim=0)) for key in keys} for side in scores}
        entry = {"temperature": temperature}
        for side in ("policy", "reference"):
            requests, endpoints, joint_endpoints = {}, {}, {}
            for key in keys:
                q = distributions[side][key]
                endpoints[key] = {column: _endpoint(q, requested[column]) for column in keys}
                joint_endpoints[key] = {}
                for column in keys:
                    block = _endpoint(q, joint[column])
                    block["requested_assay_unresolved_mass"] = _mass(q, requested[column], None)
                    block["downstream_assay_unresolved_mass"] = _mass(q, downstream, None)
                    joint_endpoints[key][column] = block
                requests[key] = {"ess": float(1.0 / (q * q).sum()), "entropy_nats": float(-torch.special.xlogy(q, q).sum()),
                                 "expected_pairwise_edit_site_hamming": _expected_hamming(matrix, q),
                                 "log_partition": log_partitions[side][key],
                                 "endpoints": endpoints[key], "joint_endpoints": joint_endpoints[key]}
            entry[side] = {"requests": requests, "cross_request": _cross_request(endpoints, keys),
                           "cross_request_joint": _cross_request(joint_endpoints, keys)}
        shifts = {}
        for key in keys:
            shift = scores["policy"][key] - scores["reference"][key]               # unnormalised score shift, T independent
            log_ratio = shift / temperature - log_partitions["policy"][key] + log_partitions["reference"][key]
            strata = {}
            for name, value in _STRATA:
                mask = torch.tensor([label is value for label in requested[key]], dtype=torch.bool)
                count = int(mask.sum())
                strata[name] = {"count": count,
                                "mean_score_shift": float(shift[mask].mean()) if count else None,
                                "mean_log_density_ratio": float(log_ratio[mask].mean()) if count else None,
                                "policy_mass": float(distributions["policy"][key][mask].sum()),
                                "reference_mass": float(distributions["reference"][key][mask].sum())}
            shifts[key] = strata
        entry["stratified_shift"] = shifts
        by_temperature.append(entry)
    report = {
        "kind": "closed_panel_boltzmann", "score_mode": mode, "distribution_note": _MODE_NOTES[mode], "panel_size": size,
        "request_keys": keys, "edit_sites": [list(site) for site in panel[0].edit_sites], "temperatures": temperature_list,
        "downstream_available": downstream_labels is not None,
        "label_counts": {"requested": {key: _label_counts(requested[key]) for key in keys}, "downstream": _label_counts(downstream),
                         "joint": {key: _label_counts(joint[key]) for key in keys}},
        "assay_metadata": metadata,
        "score_shift_note": ("score shifts are UNNORMALISED (s_theta - s_ref); the panel log-density ratio is shift / T - log Z_theta "
                             "+ log Z_ref"),
        "by_temperature": by_temperature,
        "top_k": {side: _top_k(scores[side], identities, requested, joint, keys, budgets) for side in ("policy", "reference")},
    }
    return json.loads(json.dumps(report, allow_nan=False))


# ---------------------------------------------------------------------------------------------------------------------------
# biophysical diagnostics (never hits)
# ---------------------------------------------------------------------------------------------------------------------------

def _chains(seq) -> list:
    return [seq.heavy] + ([seq.light] if seq.light else [])


def _chain_charge(chain: str, ph: float) -> float:
    positive, negative = dict(_POSITIVE_PKS), dict(_NEGATIVE_PKS)
    positive["Nterm"] = _PK_NTERMINAL.get(chain[0], positive["Nterm"])
    negative["Cterm"] = _PK_CTERMINAL.get(chain[-1], negative["Cterm"])
    charge = 0.0
    for name, pk in positive.items():
        charge += (1 if name == "Nterm" else chain.count(name)) / (1.0 + 10.0 ** (ph - pk))
    for name, pk in negative.items():
        charge -= (1 if name == "Cterm" else chain.count(name)) / (1.0 + 10.0 ** (pk - ph))
    return charge


def net_charge(seq, ph: float) -> float:
    """Net charge in elementary-charge units: chain charges (each with its own termini) summed."""
    return sum(_chain_charge(chain, ph) for chain in _chains(seq))


def isoelectric_point(seq) -> float:
    """Root of ``Q(h) = 0`` by bisection on ``[0, 14]`` to ``1e-4`` pH units."""
    low, high = 0.0, 14.0
    while high - low > 1e-4:
        middle = (low + high) / 2.0
        if net_charge(seq, middle) > 0.0:
            low = middle
        else:
            high = middle
    return (low + high) / 2.0


def _sequence_biophysics(seq) -> dict:
    chains = _chains(seq)
    return {"pI_seq": isoelectric_point(seq), "charge_pH7_4": net_charge(seq, 7.4),
            "odd_cysteine_count_proxy": any(chain.count("C") % 2 == 1 for chain in chains),
            "n_glycosylation_motif_count": sum(len(_GLYCOSYLATION.findall(chain)) for chain in chains)}


def _biophysics(template, draws: list) -> dict:
    rows = [_sequence_biophysics(seq) for seq in draws]
    parent = _sequence_biophysics(template)
    count = len(rows)
    means = {key: math.fsum(row[key] for row in rows) / count for key in ("pI_seq", "charge_pH7_4")}
    return {
        "convention": {"charge": "Henderson-Hasselbalch per chain with its own N and C termini, summed over chains; pH 7.4; elementary charges",
                       "pI_seq": "root of Q(h)=0 by bisection on [0, 14] to 1e-4 pH units (not any dataset's pI_seq column)",
                       "positive_pKs": dict(_POSITIVE_PKS), "negative_pKs": dict(_NEGATIVE_PKS),
                       "pKnterminal": dict(_PK_NTERMINAL), "pKcterminal": dict(_PK_CTERMINAL),
                       "odd_cysteine_count_proxy": "an odd cysteine count in either chain; true disulfide pairing is not inferable from sequence",
                       "n_glycosylation_motif": "N[^P][ST], overlapping matches counted, each chain scanned separately (none crosses VH/VL)"},
        "draws": count, "per_sequence": rows, "parent": parent, "means": means,
        "mean_minus_parent": {key: means[key] - parent[key] for key in means},
        "odd_cysteine_count_proxy_rate": sum(row["odd_cysteine_count_proxy"] for row in rows) / count,
        "n_glycosylation_motif_rate": sum(row["n_glycosylation_motif_count"] > 0 for row in rows) / count,
    }


# ---------------------------------------------------------------------------------------------------------------------------
# open space
# ---------------------------------------------------------------------------------------------------------------------------

def _pool(obj, name: str) -> tuple:
    """``(draws, proposal ess_cond, SampledSequences, source)``. A ``SIRResult`` evaluates its SELECTED rows (repeats kept) and
    reports its STORED proposal-pool ESS; it is never recomputed on the selected rows."""
    if isinstance(obj, SIRResult):
        return list(obj.selected), obj.ess_cond, obj.sampled, "sir_selected_rows"
    if isinstance(obj, SampledSequences):
        ess = None
        if obj.sampling_method == PIGGEN_SAMPLING_METHOD and obj.log_probs is not None and obj.proposal_log_probs is not None:
            ess = effective_sample_size(torch.tensor(obj.log_probs, dtype=torch.float64)
                                        - torch.tensor(obj.proposal_log_probs, dtype=torch.float64))
        return list(obj.sequences), ess, obj, "raw_proposal_pool"
    raise TypeError(f"{name} is a SampledSequences or a SIRResult, got {type(obj).__name__}")


def _require_matched_generation(samples, sampled, reference_samples, reference_sampled) -> str:
    if sampled.sampling_method != reference_sampled.sampling_method:
        raise ValueError(f"the reference samples came from {reference_sampled.sampling_method!r}, the evaluated samples from "
                         f"{sampled.sampling_method!r}")
    if isinstance(samples, SIRResult) and isinstance(reference_samples, SIRResult):
        for key in ("temperature", "top_p", "steps", "allowed_residues_by_site"):
            if samples.config[key] != reference_samples.config[key]:
                raise ValueError(f"the reference samples used {key}={reference_samples.config[key]!r}, the evaluated samples "
                                 f"{samples.config[key]!r}: generation constraints must match")
        return "verified_equal"
    return "unverified_raw_sample_pool"


def _min_distance(draws: torch.Tensor, train: torch.Tensor) -> torch.Tensor:
    """Per draw, the smallest edit-site Hamming distance to any training row (chunked so memory stays bounded)."""
    step = max(1, 4_000_000 // max(1, train.shape[0] * train.shape[1]))
    return torch.cat([(draws[start:start + step, None, :] != train[None, :, :]).sum(dim=2).min(dim=1).values
                      for start in range(0, draws.shape[0], step)])


def _mean_pairwise_hamming(matrix: torch.Tensor):
    """``2 / (n (n - 1)) sum_{i<j} d_E`` over distinct draw indices (duplicates contribute zero), via per-site residue counts."""
    n = matrix.shape[0]
    if n < 2:
        return None
    unequal = 0
    for site in range(matrix.shape[1]):
        counts = torch.bincount(matrix[:, site], minlength=len(CANONICAL)).tolist()
        unequal += n * n - sum(count * count for count in counts)           # ORDERED pairs (i, j) with unequal residues at this site
    return unequal / (n * (n - 1))


def _rate(count: int, denominator: int):
    return None if denominator == 0 else count / denominator


def evaluate_open_space_samples(
    samples: SampledSequences | SIRResult,
    template,
    *,
    train_sequences: list,
    ref_policy,
    reference_samples: SampledSequences | SIRResult,
    batch_size: int = 32,
) -> dict:
    """Diagnostics of unmeasured draws; the report is stamped unresolved and contains no wet-lab hit, whatever the draws are.

    Law 9, unique fraction and parent copies count ALL draws. Metrics that need the common frame (training memorisation, pairwise
    Hamming, reference-score drift) use only the Law-9-valid rows and state that denominator."""
    check_template(template)
    check_policy("ref_policy", ref_policy)
    batch_size = check_int("batch_size", batch_size)
    draws, ess_cond, sampled, source = _pool(samples, "samples")
    reference_draws, _, reference_sampled, reference_source = _pool(reference_samples, "reference_samples")
    train = check_antibodies("train_sequences", train_sequences, minimum=0)
    if train:
        require_common_frame(template, train, "train_sequences")
    constraint_match = _require_matched_generation(samples, sampled, reference_samples, reference_sampled)

    total = len(draws)
    failing = frame_failures(template, draws)
    failing_set = set(failing)
    valid = [seq for index, seq in enumerate(draws) if index not in failing_set]
    reference_failing = set(frame_failures(template, reference_draws))
    reference_valid = [seq for index, seq in enumerate(reference_draws) if index not in reference_failing]
    identities = [seq.identity() for seq in draws]
    parent_copies = sum(identity == template.identity() for identity in identities)

    valid_matrix = _site_matrix(template.edit_sites, valid)
    if train:
        train_matrix = _site_matrix(template.edit_sites, train)
        distances = _min_distance(valid_matrix, train_matrix) if valid else torch.zeros(0, dtype=torch.long)
        train_identities = {seq.identity() for seq in train}
        exact = sum(seq.identity() in train_identities for seq in valid)
        near = int((distances <= 1).sum())
        memorization = {"defined": True, "training_rows": len(train), "valid_draws": len(valid),
                        "exact_count": exact, "exact_rate": _rate(exact, len(valid)),
                        "within_one_edit_site_count": near, "within_one_edit_site_rate": _rate(near, len(valid))}
    else:
        memorization = {"defined": False, "reason": "the training set is empty: nearest-neighbour diagnostics are undefined",
                        "training_rows": 0, "valid_draws": len(valid), "exact_count": None, "exact_rate": None,
                        "within_one_edit_site_count": None, "within_one_edit_site_rate": None}

    score_mode = "exact_ar_full" if isinstance(ref_policy, PIgGenPolicy) else "masked_pll_edit"
    drift = {"score_mode": score_mode,
             "note": ("exact log p_ref of the complete sequence" if score_mode == "exact_ar_full" else
                      "DPLM masked pseudo-log-likelihood: a surrogate, NOT the exact log p_ref"),
             "generation_constraint_match_status": constraint_match,
             "valid_draws": len(valid), "reference_valid_draws": len(reference_valid), "reference_source": reference_source,
             "mean_ref_score_of_draws": None, "mean_ref_score_of_reference_draws": None, "drift": None}
    if valid and reference_valid:
        with torch.no_grad():
            mine = sequence_log_probs(ref_policy, valid, mode=score_mode, batch_size=batch_size).values
            theirs = sequence_log_probs(ref_policy, reference_valid, mode=score_mode, batch_size=batch_size).values
        drift.update({"mean_ref_score_of_draws": float(mine.mean()), "mean_ref_score_of_reference_draws": float(theirs.mean()),
                      "drift": float(mine.mean() - theirs.mean())})

    report = {
        "kind": "open_space_samples",
        "wet_lab_status": "unresolved",
        "contains_wet_lab_hits": False,
        "biophysical_diagnostics_not_hits": _biophysics(template, draws),
        "pool": {"draws": total, "source": source},
        "law9": {"total": total, "pass_count": total - len(failing), "failing_indices": failing},
        "unique": {"distinct_identities": len(set(identities)), "draws": total, "fraction": len(set(identities)) / total},
        "parent_copy": {"count": parent_copies, "rate": parent_copies / total, "denominator": total},
        "training_memorization": memorization,
        "pairwise_edit_site_hamming": {"mean": _mean_pairwise_hamming(valid_matrix), "valid_draws": len(valid), "unit": "residues"},
        "reference_score_drift": drift,
        "proposal_ess_cond": {"value": ess_cond, "applicable": ess_cond is not None,
                              "source": ("stored SIRResult proposal-pool ESS" if source == "sir_selected_rows" else
                                         "raw proposal pool" if ess_cond is not None else None)},
    }
    return json.loads(json.dumps(report, allow_nan=False))


# ---------------------------------------------------------------------------------------------------------------------------
# request divergence
# ---------------------------------------------------------------------------------------------------------------------------

def compute_request_divergence(pool_a: list, pool_b: list) -> dict:
    """Per-site empirical Jensen-Shannon divergence (nats, ``0 log 0 = 0``, no pseudocounts, ``0 <= JS <= log 2``) and total
    variation (``0 <= TV <= 1``) between two draw pools over their shared ``edit_sites``, plus their means. Marginal
    sequence-distribution separation only: not evidence of functional control."""
    first_pool = check_antibodies("pool_a", pool_a)
    second_pool = check_antibodies("pool_b", pool_b)
    first = first_pool[0]
    if first.edit_spans or not first.edit_sites:
        raise ValueError("the pools name fixed-length edit_sites and no edit_spans")
    if _frame_failures_ignoring_condition(first, first_pool + second_pool):
        raise ValueError("the pools do not share one parent frame (chain lengths, immutable residues, edit_sites)")
    sites = first.edit_sites
    p = _site_frequencies(_site_matrix(sites, first_pool), torch.full((len(first_pool),), 1.0 / len(first_pool), dtype=torch.float64))
    q = _site_frequencies(_site_matrix(sites, second_pool), torch.full((len(second_pool),), 1.0 / len(second_pool), dtype=torch.float64))
    m = (p + q) / 2.0

    def divergence(x: torch.Tensor) -> torch.Tensor:        # D(x || m) with 0 log 0 = 0; m > 0 wherever x > 0
        return (torch.special.xlogy(x, x) - torch.special.xlogy(x, m)).sum(dim=1)

    js = 0.5 * divergence(p) + 0.5 * divergence(q)
    tv = 0.5 * (p - q).abs().sum(dim=1)
    report = {"edit_sites": [list(site) for site in sites], "n_a": len(first_pool), "n_b": len(second_pool),
              "per_site": [{"site": list(site), "js_nats": float(j), "tv": float(t)} for site, j, t in zip(sites, js, tv)],
              "mean_js_nats": float(js.mean()), "mean_tv": float(tv.mean()), "js_upper_bound_nats": math.log(2.0),
              "note": "marginal sequence-distribution separation, not functional control"}
    return json.loads(json.dumps(report, allow_nan=False))
