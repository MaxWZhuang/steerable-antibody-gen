#!/usr/bin/env python
"""Lean Track A Stage A2 generative steering runner (Emibetuzumab & Open AlphaSeq YM_0693).

Runs the pre-registered Stage A2 comparison across `p-IgGen` (22.1M, exact AR full/top-K)
and `DPLM-150M` / `DPLM-650M` (single_eos LoRA), comparing:
  - zeroshot: frozen pretrained prior
  - sir: inference-time Boltzmann-tilted SIR over fresh `ref_policy.sample()` draws
         (with exact `p-IgGen` conditional correction log p - log q when applicable)
  - dpo: mode-seeking weight-space DPO (`fkl_weight = 0`)
  - dpo_fkl: support-preserving DPO + exact fresh-draw Forward KL on `ref_policy.sample()`
  - dpo_fkl_sir: inference-time SIR on top of the `dpo_fkl` steered policy
  - rwr_fkl: KL-regularized global-softmax Reward-Weighted MLE + fresh-draw Forward KL
  - dpo_fkl_shuffled: negative control with permuted local training labels

Every arm is evaluated strictly with Neon's two-tier evaluator (`smallAntibodyGen.posttrain.eval`):
  - Tier 1 (`evaluate_closed_panel_boltzmann`): exact wet-lab outcomes on held-out panels
    (Emibetuzumab 643 held-out variants with OVA 100% hidden during training; YM_0693 331
    held-out variants with two-request 2x2 contrast and explicit `downstream_labels=None`).
  - Tier 2 (`evaluate_open_space_samples` + `compute_request_divergence`): unconstrained
    `sample()` diagnostics unconditionally stamped `wet_lab_status="unresolved"`.

Works identically on a local GPU (e.g. GTX 1650 SUPER for p-IgGen) and Google Colab A100
(for DPLM-150M / DPLM-650M LoRA). Never downloads weights automatically; point `--weights-dir`
to verified local pinned weights.
"""
from __future__ import annotations

import argparse
import copy
import gc
import hashlib
import json
import math
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, RidgeCV
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from smallAntibodyGen.experiments import her2_routes_dplm_pins as dplm_pins  # noqa: E402
from smallAntibodyGen.models import dplm_policy as dplm_mod  # noqa: E402
from smallAntibodyGen.policies import AntibodySequence, ModelLineage, build_policy  # noqa: E402
from smallAntibodyGen.policies.dplm import DPLMPolicy  # noqa: E402
from smallAntibodyGen.policies.piggen import PIgGenPolicy  # noqa: E402
from smallAntibodyGen.posttrain import (  # noqa: E402
    LogProbBatch,
    compute_request_divergence,
    evaluate_closed_panel_boltzmann,
    evaluate_open_space_samples,
    sequence_log_probs,
    sir_sample,
    train_steered_policy,
)

YM0693_SHA256 = "6b82f9bb39c835ec160ca192ef0e1ba165a0d6651c520791081e800c485c907b"
YM0693_LINKER = "GGGGSGGGGSGGGGS"
YM0693_HCDR3_LO, YM0693_HCDR3_HI = 96, 113
YM0693_HUMAN_COL = "TIGIT_22-137_POI-AGA2"
YM0693_MOUSE_COL = "TIGIT_Mouse"

EMI_SITES_VH = (32, 49, 54, 55, 56, 98, 100, 103)
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

ALL_METHODS = ("zeroshot", "sir", "dpo", "dpo_fkl", "dpo_fkl_sir", "rwr_fkl", "dpo_fkl_shuffled")


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------
# Dataset loading (portable across local PC and Google Colab)
# ------------------------------------------------------------------------------------------------


def build_emibetuzumab_panel_json(
    *,
    split_manifest_csv: Path,
    emi_binding_csv: Path,
    iso_binding_csv: Path,
    binding_xlsx: Path,
    output_json: Path,
) -> Path:
    """Export one portable ~400 KB Emibetuzumab JSON panel (for Colab / Drive staging)."""
    iso = pd.read_csv(iso_binding_csv)
    parent_vh = str(iso.loc[iso["Sample"].eq("WT"), "VH Sequence"].item())

    fixed_vl = None
    with ZipFile(binding_xlsx) as zf:
        strings: list[str] = []
        with zf.open("xl/sharedStrings.xml") as stream:
            for _, elem in ET.iterparse(stream):
                if elem.tag == XLSX_NS + "si":
                    strings.append("".join(elem.itertext()))
                    elem.clear()
        with zf.open("xl/worksheets/sheet1.xml") as stream:
            for _, elem in ET.iterparse(stream):
                if elem.tag != XLSX_NS + "row":
                    continue
                row: dict[str, str] = {}
                for cell in elem.findall(XLSX_NS + "c"):
                    val = cell.findtext(XLSX_NS + "v")
                    if val is not None:
                        col = cell.attrib["r"].rstrip("0123456789")
                        row[col] = strings[int(val)] if cell.get("t") == "s" else val
                elem.clear()
                if row.get("A") == "emibetuzumab":
                    if row.get("C") != parent_vh:
                        raise RuntimeError("WT VH mismatch between Binding_data.xlsx and iso_binding.csv")
                    fixed_vl = row["B"]
                    break
    if fixed_vl is None:
        raise RuntimeError("emibetuzumab row not found in Binding_data.xlsx")

    manifest = pd.read_csv(split_manifest_csv)
    sub = manifest.loc[manifest["split"].eq("three_site_groups")].reset_index(drop=True)
    emi = pd.read_csv(emi_binding_csv)
    merged = sub.merge(emi, left_on="vh_sequence", right_on="VH Sequence", how="inner")
    if len(merged) != 3945 or not merged["vh_sequence"].is_unique:
        raise RuntimeError(f"Expected 3,945 unique Emibetuzumab rows, got {len(merged)}")
    diff_sites = sorted({i for vh in merged["vh_sequence"] for i, (a, b) in enumerate(zip(parent_vh, vh)) if a != b})
    if tuple(diff_sites) != EMI_SITES_VH:
        raise RuntimeError(f"Unexpected mutated sites: {diff_sites} != {list(EMI_SITES_VH)}")

    rows = [
        {
            "sequence_id": str(r["sequence_id"]),
            "role": str(r["role"]),
            "vh_sequence": str(r["vh_sequence"]),
            "ant_binding": int(r["ANT Binding"]),
            "ova_binding": int(r["OVA Binding"]),
            "pI_seq": float(r["pI_seq"]),
        }
        for _, r in merged.sort_values(["role", "sequence_id"]).iterrows()
    ]
    payload = {
        "schema": "emibetuzumab-portable-panel/1",
        "split": "three_site_groups",
        "parent_vh": parent_vh,
        "fixed_vl": fixed_vl,
        "edit_sites_vh": list(EMI_SITES_VH),
        "n_total": len(rows),
        "n_train": sum(r["role"] == "train" for r in rows),
        "n_test": sum(r["role"] == "test" for r in rows),
        "rows": rows,
    }
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=None) + "\n", encoding="utf-8")
    return output_json


def load_emibetuzumab_panel(panel_json: Path) -> dict[str, Any]:
    data = json.loads(panel_json.read_text(encoding="utf-8"))
    sites = tuple(("H", int(i)) for i in data["edit_sites_vh"])
    parent_vh = str(data["parent_vh"])
    fixed_vl = str(data["fixed_vl"])
    template = AntibodySequence(heavy=parent_vh, light=fixed_vl, edit_sites=sites)

    train_rows = [r for r in data["rows"] if r["role"] == "train"]
    test_rows = [r for r in data["rows"] if r["role"] == "test"]
    if len(train_rows) != 3302 or len(test_rows) != 643:
        raise RuntimeError(f"Unexpected Emibetuzumab train/test counts: {len(train_rows)}/{len(test_rows)}")

    train_seqs = [AntibodySequence(heavy=r["vh_sequence"], light=fixed_vl, edit_sites=sites) for r in train_rows]
    test_seqs = [AntibodySequence(heavy=r["vh_sequence"], light=fixed_vl, edit_sites=sites) for r in test_rows]

    return {
        "name": "emibetuzumab",
        "template": template,
        "sites": sites,
        "train_seqs": train_seqs,
        "train_ant": np.array([int(r["ant_binding"]) for r in train_rows], dtype=np.int64),
        "test_seqs": test_seqs,
        "test_ids": [str(r["sequence_id"]) for r in test_rows],
        "test_requested": [bool(int(r["ant_binding"]) == 1) for r in test_rows],
        "test_downstream": [bool(int(r["ova_binding"]) == 0) for r in test_rows],
        "panel_sha256": sha256_file(panel_json),
        "assay_metadata": {
            "panel": "Emibetuzumab retrospective held-out three_site_groups test panel (643 variants, 25 joint positives)",
            "requested_endpoint": "ANT Binding == 1 (high c-MET binary yeast-display class)",
            "downstream_endpoint": "OVA Binding == 0 (low nonspecificity binary yeast-display class; 100% hidden during training)",
            "retrospective": True,
        },
    }


def load_ym0693_panel(parquet_path: Path) -> dict[str, Any]:
    obs_sha = sha256_file(parquet_path)
    if obs_sha != YM0693_SHA256:
        raise RuntimeError(f"YM_0693 SHA-256 mismatch: {obs_sha} != {YM0693_SHA256}")
    df = pd.read_parquet(parquet_path)
    wt = df[df["mata_description"].str.startswith("wt_")]["mata_sequence"].dropna().unique()
    if len(wt) != 1:
        raise RuntimeError(f"Expected 1 WT scFv in YM_0693, found {len(wt)}")
    parent = str(wt[0])
    if len(parent) != 247 or parent[125:140] != YM0693_LINKER:
        raise RuntimeError("Unexpected YM_0693 parent scFv structure")
    parent_vh, parent_vl = parent[:125], parent[140:]
    sites = tuple(("H", i) for i in range(YM0693_HCDR3_LO, YM0693_HCDR3_HI + 1))
    template = AntibodySequence(heavy=parent_vh, light=parent_vl, edit_sites=sites)

    binders = df.dropna(subset=["mata_sequence"])[["mata_description", "mata_sequence"]].drop_duplicates("mata_description")
    same = binders[binders["mata_sequence"].str.len() == len(parent)]
    cohort = same[
        same["mata_sequence"].map(
            lambda s: all(a == b or YM0693_HCDR3_LO <= i <= YM0693_HCDR3_HI for i, (a, b) in enumerate(zip(s, parent)))
        )
        & (same["mata_sequence"] != parent)
    ].copy()
    if len(cohort) != 935:
        raise RuntimeError(f"Expected 935 YM_0693 cohort IDs, got {len(cohort)}")

    # Pull usable human & mouse log10 Kd (nM) per mata_description
    def usable_map(col_target: str) -> dict[str, float]:
        sub = df[df["matalpha_description"].eq(col_target)].copy()
        ok = (
            sub["above_background"].eq(True)
            & sub["sufficient_replicate_observations"].eq(True)
            & sub["alphaseq_affinity"].notna()
        )
        sub = sub.loc[ok]
        return sub.groupby("mata_description")["alphaseq_affinity"].mean().to_dict()

    h_map = usable_map(YM0693_HUMAN_COL)
    m_map = usable_map(YM0693_MOUSE_COL)

    # Deduplicate exact scFv sequences (935 -> 930 unique), keeping dual-usable rows (587)
    records = []
    for seq_str, grp in cohort.groupby("mata_sequence", sort=True):
        ids = sorted(grp["mata_description"].astype(str).tolist())
        h_vals = [h_map[i] for i in ids if i in h_map]
        m_vals = [m_map[i] for i in ids if i in m_map]
        if h_vals and m_vals:
            h_kd = float(np.mean(h_vals))
            m_kd = float(np.mean(m_vals))
            delta = m_kd - h_kd  # positive = weaker mouse -> human-selective
            req_a = bool(h_kd <= 1.0 and delta >= 0.8)  # human-selective (51/587)
            req_b = bool(h_kd <= 1.0 and m_kd <= 1.0 and delta <= 0.4)  # cross-reactive (59/587)
            records.append(
                {
                    "sequence_id": ids[0],
                    "vh": seq_str[:125],
                    "vl": seq_str[140:],
                    "human_kd": h_kd,
                    "mouse_kd": m_kd,
                    "delta": delta,
                    "human_selective": req_a,
                    "cross_reactive": req_b,
                }
            )
    records.sort(key=lambda r: r["sequence_id"])
    if len(records) != 587:
        raise RuntimeError(f"Expected 587 dual-usable unique YM_0693 scFvs, got {len(records)}")

    seqs = [AntibodySequence(heavy=r["vh"], light=r["vl"], edit_sites=sites) for r in records]
    return {
        "name": "ym0693",
        "template": template,
        "sites": sites,
        "seqs": seqs,
        "ids": [r["sequence_id"] for r in records],
        "human_kd": np.array([r["human_kd"] for r in records], dtype=np.float64),
        "mouse_kd": np.array([r["mouse_kd"] for r in records], dtype=np.float64),
        "delta": np.array([r["delta"] for r in records], dtype=np.float64),
        "human_selective": [r["human_selective"] for r in records],
        "cross_reactive": [r["cross_reactive"] for r in records],
        "panel_sha256": obs_sha,
        "assay_metadata": {
            "panel": "Open AlphaSeq TIGIT YM_0693 (587 dual-usable unique paired scFvs; dev_control, 0 wet-lab downstream columns)",
            "request_A_human_selective": "log10 Kd_human <= 1.0 AND (log10 Kd_mouse - log10 Kd_human) >= 0.8 (51/587)",
            "request_B_cross_reactive": "log10 Kd_human <= 1.0 AND log10 Kd_mouse <= 1.0 AND (log10 Kd_mouse - log10 Kd_human) <= 0.4 (59/587)",
            "affinity_units": "log10 estimated Kd (nM), lower is tighter",
            "downstream_status": "not_established",
        },
    }


# ------------------------------------------------------------------------------------------------
# Policy loading, fast reset between arms, and frozen Stage A1 probe scorer for SIR
# ------------------------------------------------------------------------------------------------


def load_trainable_policy(
    backbone: str,
    weights_dir: Path,
    *,
    device: str,
    lora_rank: int,
    score_batch_size: int,
    pins_path: Path,
) -> tuple[PIgGenPolicy | DPLMPolicy, PIgGenPolicy | DPLMPolicy, dict[str, torch.Tensor]]:
    """Build `(policy, ref_policy, reset_state_cpu)` for Stage A2 without reloading weights between arms."""
    if backbone == "piggen":
        policy = build_policy(
            "piggen",
            weights_dir=str(weights_dir),
            device=device,
            lineage=ModelLineage(stage="posttrained", adapter_kind="full"),
            score_batch_size=score_batch_size,
        )
        ref_policy = policy.frozen_reference()
        reset_state = {k: v.detach().cpu().clone() for k, v in policy.model.state_dict().items()}
        return policy, ref_policy, reset_state

    if backbone in ("dplm_150m", "dplm_650m"):
        pins_doc = dplm_pins.load_pins(pins_path)
        native = dplm_mod.load_pinned_dplm(str(weights_dir), pins=pins_doc, variant=backbone, device=device)
        lora_cfg = dplm_mod.LoraSettings(rank=lora_rank, alpha=2.0 * float(lora_rank), dropout=0.0)
        model = dplm_mod.ConditionedDPLM(native, None, lora=lora_cfg, token_layout="single_eos")
        policy = DPLMPolicy(
            model,
            name=backbone,
            lineage=ModelLineage(stage="posttrained", adapter_kind="lora"),
            score_batch_size=score_batch_size,
        )
        ref_policy = policy.frozen_reference()
        # Only snapshot LoRA parameters (~few MB) since frozen base never changes
        reset_state = {
            name: param.detach().cpu().clone()
            for name, param in policy.model.named_parameters()
            if "lora_" in name
        }
        return policy, ref_policy, reset_state

    raise ValueError(f"Unsupported Stage A2 backbone {backbone!r}; expected piggen, dplm_150m, or dplm_650m")


def reset_policy_weights(policy: PIgGenPolicy | DPLMPolicy, reset_state: dict[str, torch.Tensor]) -> None:
    if isinstance(policy, PIgGenPolicy):
        policy.model.load_state_dict(reset_state, strict=True)
    else:
        with torch.no_grad():
            named = dict(policy.model.named_parameters())
            for name, saved in reset_state.items():
                named[name].copy_(saved.to(named[name].device, dtype=named[name].dtype))


def extract_edit_site_features(
    ref_policy: PIgGenPolicy | DPLMPolicy,
    seqs: list[AntibodySequence],
    *,
    batch_size: int = 32,
) -> np.ndarray:
    """Concatenated per-residue representations at `edit_sites` from the frozen base policy."""
    feats = []
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start : start + batch_size]
        rows = ref_policy.representation(chunk, per_residue=True)
        for seq, mat in zip(chunk, rows):
            mat_np = mat.detach().cpu().to(torch.float32).numpy()
            vh_len = len(seq.heavy)
            idxs = [idx if chain == "H" else vh_len + idx for chain, idx in seq.edit_sites]
            feats.append(mat_np[idxs].reshape(-1))
    return np.stack(feats, axis=0).astype(np.float32)


def fit_binary_probe_scorer(
    ref_policy: PIgGenPolicy | DPLMPolicy,
    train_seqs: list[AntibodySequence],
    train_y: np.ndarray,
    *,
    seed: int,
    batch_size: int = 32,
):
    """Non-transductive L2 LogisticRegression on frozen base edit-site features (inner CV for C)."""
    X = extract_edit_site_features(ref_policy, train_seqs, batch_size=batch_size)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)

    # Inner stratified CV over C grid (strictly on the k local labels)
    n_pos = int(train_y.sum())
    n_neg = int(len(train_y) - n_pos)
    n_splits = max(2, min(5, n_pos, n_neg))
    c_grid = [0.01, 0.1, 1.0, 10.0]
    best_c, best_ll = 1.0, -float("inf")
    if n_pos >= 2 and n_neg >= 2:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
        for c_val in c_grid:
            scores = []
            for tr, va in skf.split(Xs, train_y):
                clf = LogisticRegression(C=c_val, max_iter=1000, solver="lbfgs")
                clf.fit(Xs[tr], train_y[tr])
                p = np.clip(clf.predict_proba(Xs[va])[:, 1], 1e-6, 1.0 - 1e-6)
                ll = float(np.mean(train_y[va] * np.log(p) + (1 - train_y[va]) * np.log(1 - p)))
                scores.append(ll)
            if float(np.mean(scores)) > best_ll:
                best_ll, best_c = float(np.mean(scores)), c_val

    clf = LogisticRegression(C=best_c, max_iter=1000, solver="lbfgs").fit(Xs, train_y)
    # Standardize decision logits using ONLY training mean/std (strictly non-transductive!)
    tr_logits = clf.decision_function(Xs)
    mu, sd = float(np.mean(tr_logits)), float(max(np.std(tr_logits), 1e-6))

    def scorer(batch: list[AntibodySequence]) -> list[float]:
        Xb = scaler.transform(extract_edit_site_features(ref_policy, batch, batch_size=batch_size))
        logits = clf.decision_function(Xb)
        return [float((v - mu) / sd) for v in logits]

    return scorer, {"best_C": best_c, "train_logit_mean": mu, "train_logit_std": sd}


def fit_ym0693_probe_scorers(
    ref_policy: PIgGenPolicy | DPLMPolicy,
    train_seqs: list[AntibodySequence],
    train_h: np.ndarray,
    train_m: np.ndarray,
    *,
    batch_size: int = 32,
):
    """Non-transductive RidgeCV probes for Request A (human-selective) & Request B (cross-reactive)."""
    X = extract_edit_site_features(ref_policy, train_seqs, batch_size=batch_size)
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    alphas = np.logspace(-2, 4, 13)
    ridge_h = RidgeCV(alphas=alphas).fit(Xs, train_h)
    ridge_m = RidgeCV(alphas=alphas).fit(Xs, train_m)

    # Standardize training utilities strictly on the k local rows
    tr_delta = train_m - train_h
    h_mu, h_sd = float(np.mean(train_h)), float(max(np.std(train_h), 1e-6))
    m_mu, m_sd = float(np.mean(train_m)), float(max(np.std(train_m), 1e-6))
    d_mu, d_sd = float(np.mean(tr_delta)), float(max(np.std(tr_delta), 1e-6))

    def raw_utilities(h_pred: np.ndarray, m_pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        d_pred = m_pred - h_pred
        # Request A: tight human binding (-h) + strong human selectivity (+delta)
        u_a = -((h_pred - h_mu) / h_sd) + ((d_pred - d_mu) / d_sd)
        # Request B: tight binding to both species (-h - m) with small species gap
        u_b = -0.5 * ((h_pred - h_mu) / h_sd) - 0.5 * ((m_pred - m_mu) / m_sd) - 0.5 * np.abs((d_pred - d_mu) / d_sd)
        return u_a, u_b

    tr_ua, tr_ub = raw_utilities(train_h, train_m)
    ua_mu, ua_sd = float(np.mean(tr_ua)), float(max(np.std(tr_ua), 1e-6))
    ub_mu, ub_sd = float(np.mean(tr_ub)), float(max(np.std(tr_ub), 1e-6))

    def make_scorer(which: str):
        def scorer(batch: list[AntibodySequence]) -> list[float]:
            Xb = scaler.transform(extract_edit_site_features(ref_policy, batch, batch_size=batch_size))
            hp = ridge_h.predict(Xb)
            mp = ridge_m.predict(Xb)
            ua, ub = raw_utilities(hp, mp)
            if which == "human_selective":
                return [float((v - ua_mu) / ua_sd) for v in ua]
            return [float((v - ub_mu) / ub_sd) for v in ub]

        return scorer

    return (
        make_scorer("human_selective"),
        make_scorer("cross_reactive"),
        ((tr_ua - ua_mu) / ua_sd).astype(np.float64),
        ((tr_ub - ub_mu) / ub_sd).astype(np.float64),
        {"ridge_alpha_human": float(ridge_h.alpha_), "ridge_alpha_mouse": float(ridge_m.alpha_)},
    )


def sample_balanced_binary_pairs(y: np.ndarray, *, max_pairs: int, seed: int) -> list[tuple[int, int]]:
    rng = np.random.default_rng(seed)
    pos = np.where(y == 1)[0]
    neg = np.where(y == 0)[0]
    if len(pos) == 0 or len(neg) == 0:
        raise RuntimeError("Training draw lacks at least one positive and one negative example")
    all_pairs = [(int(p), int(n)) for p in pos for n in neg]
    if len(all_pairs) <= max_pairs:
        return all_pairs
    chosen = rng.choice(len(all_pairs), size=max_pairs, replace=False)
    return [all_pairs[int(i)] for i in sorted(chosen)]


def sample_continuous_utility_pairs(u: np.ndarray, *, max_pairs: int, seed: int) -> list[tuple[int, int]]:
    """Form clean preference pairs from continuous training utilities (top-35% vs bottom-50%)."""
    rng = np.random.default_rng(seed)
    order = np.argsort(u)
    n = len(u)
    n_hi = max(2, int(round(0.35 * n)))
    n_lo = max(2, int(round(0.50 * n)))
    hi = order[-n_hi:]
    lo = order[:n_lo]
    all_pairs = [(int(p), int(q)) for p in hi for q in lo if u[p] > u[q]]
    if not all_pairs:
        raise RuntimeError("Could not construct valid preference pairs from continuous utilities")
    if len(all_pairs) <= max_pairs:
        return all_pairs
    chosen = rng.choice(len(all_pairs), size=max_pairs, replace=False)
    return [all_pairs[int(i)] for i in sorted(chosen)]


def score_panel_detached(
    policy: PIgGenPolicy | DPLMPolicy,
    seqs: list[AntibodySequence],
    *,
    mode: str,
    batch_size: int,
) -> LogProbBatch:
    with torch.no_grad():
        batch = sequence_log_probs(policy, seqs, mode=mode, batch_size=batch_size)
        return LogProbBatch(values=batch.values.detach().cpu(), mode=batch.mode)


# ------------------------------------------------------------------------------------------------
# Emibetuzumab & YM_0693 Stage A2 execution
# ------------------------------------------------------------------------------------------------


def compact_closed_panel(report: dict[str, Any], *, is_two_request: bool) -> dict[str, Any]:
    """Extract clean, high-signal metrics while preserving full exact intervals and top-k counts."""
    out: dict[str, Any] = {
        "panel_size": report["panel_size"],
        "score_mode": report["score_mode"],
        "top_k": report["top_k"]["policy"],
        "temperatures": {},
    }
    for t_block in report["by_temperature"]:
        t_key = str(t_block["temperature"])
        pol_block = t_block["policy"]
        entry: dict[str, Any] = {}
        for req_key, req_data in pol_block["requests"].items():
            entry[req_key] = {
                "ess": round(req_data["ess"], 4),
                "entropy_nats": round(req_data["entropy_nats"], 4),
                "expected_pairwise_hamming": round(req_data["expected_pairwise_edit_site_hamming"], 4),
                "requested_endpoint": req_data["endpoints"][req_key],
                "joint_endpoint": req_data["joint_endpoints"][req_key],
                "stratified_shift": t_block["stratified_shift"][req_key],
            }
        if is_two_request and pol_block.get("cross_request") is not None:
            entry["cross_request"] = pol_block["cross_request"]
        out["temperatures"][t_key] = entry
    return out


def compact_open_space(report: dict[str, Any]) -> dict[str, Any]:
    bio = report["biophysical_diagnostics_not_hits"]
    return {
        "wet_lab_status": report["wet_lab_status"],
        "contains_wet_lab_hits": report["contains_wet_lab_hits"],
        "draws": report["pool"]["draws"],
        "source": report["pool"]["source"],
        "law9_pass": report["law9"]["pass_count"],
        "law9_total": report["law9"]["total"],
        "unique_fraction": round(report["unique"]["fraction"], 4),
        "parent_copy_rate": round(report["parent_copy"]["rate"], 4),
        "train_exact_mem_rate": report["training_memorization"]["exact_rate"],
        "train_d_le_1_mem_rate": report["training_memorization"]["within_one_edit_site_rate"],
        "pairwise_hamming_mean": report["pairwise_edit_site_hamming"]["mean"],
        "reference_score_drift": report["reference_score_drift"],
        "proposal_ess_cond": report["proposal_ess_cond"],
        "biophysical_means": bio["means"],
        "biophysical_mean_minus_parent": bio["mean_minus_parent"],
        "odd_cys_rate": bio["odd_cysteine_count_proxy_rate"],
        "n_glyc_rate": bio["n_glycosylation_motif_rate"],
    }


def run_emibetuzumab(args, policy, ref_policy, reset_state, out_dir: Path) -> dict[str, Any]:
    data = load_emibetuzumab_panel(Path(args.emi_panel_json))
    template = data["template"]
    test_seqs = data["test_seqs"]
    mode = args.objective_mode
    sample_steps = args.dplm_sample_steps if isinstance(policy, DPLMPolicy) else None
    temps = [float(t) for t in args.temperatures]

    # Reference closed-panel scores & reference open-space samples (computed ONCE!)
    ref_test_scores = score_panel_detached(ref_policy, test_seqs, mode=mode, batch_size=args.eval_batch_size)
    ref_open = ref_policy.sample(
        template,
        n_samples=args.n_open_samples,
        temperature=1.0,
        top_p=1.0,
        seed=9001,
        steps=sample_steps,
        batch_size=args.eval_batch_size,
    )

    # Zero-shot baseline (independent of k/seed)
    zeroshot_closed = evaluate_closed_panel_boltzmann(
        test_seqs,
        {"cmet": ref_test_scores},
        {"cmet": ref_test_scores},
        {"cmet": data["test_requested"]},
        temperatures=temps,
        downstream_labels=data["test_downstream"],
        top_ks=(20, 50, 100),
        assay_metadata=data["assay_metadata"],
    )
    zeroshot_open = evaluate_open_space_samples(
        ref_open,
        template,
        train_sequences=[],
        ref_policy=ref_policy,
        reference_samples=ref_open,
        batch_size=args.eval_batch_size,
    )

    runs_by_budget: dict[str, Any] = {}
    for k in args.budgets:
        runs_by_budget[str(k)] = {}
        for seed in args.seeds:
            t_seed = time.perf_counter()
            rng = np.random.default_rng(10000 + 97 * seed + k)
            idx = rng.choice(len(data["train_seqs"]), size=k, replace=False)
            train_seqs = [data["train_seqs"][int(i)] for i in idx]
            train_y = data["train_ant"][idx].copy()
            # Ensure both classes present
            if train_y.sum() == 0 or train_y.sum() == len(train_y):
                raise RuntimeError(f"Degenerate Emibetuzumab k={k} seed={seed} draw")

            pairs = sample_balanced_binary_pairs(train_y, max_pairs=args.max_pairs, seed=seed + 11)
            shuf_y = rng.permutation(train_y)
            shuf_pairs = sample_balanced_binary_pairs(shuf_y, max_pairs=args.max_pairs, seed=seed + 29)
            rewards = torch.tensor(train_y, dtype=torch.float64)

            # Non-transductive Stage A1 probe on frozen base embeddings (strictly k local c-MET labels, 0 OVA!)
            scorer, probe_meta = fit_binary_probe_scorer(
                ref_policy, train_seqs, train_y, seed=seed, batch_size=args.eval_batch_size
            )
            # Pre-score held-out test panel with the Stage A1 probe for closed-panel SIR tilt reference
            probe_test_scores = torch.tensor(scorer(test_seqs), dtype=torch.float64)

            seed_out: dict[str, Any] = {"probe_meta": probe_meta, "methods": {}}

            # 1. Inference-time SIR on frozen ref_policy
            if "sir" in args.methods:
                sir_res = sir_sample(
                    ref_policy,
                    template,
                    scorer,
                    n_proposals=args.n_proposals,
                    n_select=args.n_select,
                    reward_beta=args.sir_reward_beta,
                    temperature=1.0,
                    top_p=1.0,
                    steps=sample_steps,
                    include_piggen_cond_correction=isinstance(ref_policy, PIgGenPolicy),
                    resample_mode="systematic",
                    seed=2000 + seed,
                    batch_size=args.eval_batch_size,
                )
                # Closed-panel exact Boltzmann tilt of ref_policy by probe_test_scores / sir_reward_beta
                tilted_scores = LogProbBatch(
                    values=ref_test_scores.values + probe_test_scores / args.sir_reward_beta,
                    mode=mode,
                )
                cp_sir = evaluate_closed_panel_boltzmann(
                    test_seqs,
                    {"cmet": tilted_scores},
                    {"cmet": ref_test_scores},
                    {"cmet": data["test_requested"]},
                    temperatures=temps,
                    downstream_labels=data["test_downstream"],
                    top_ks=(20, 50, 100),
                    assay_metadata=data["assay_metadata"],
                )
                os_sir = evaluate_open_space_samples(
                    sir_res,
                    template,
                    train_sequences=train_seqs,
                    ref_policy=ref_policy,
                    reference_samples=ref_open,
                    batch_size=args.eval_batch_size,
                )
                seed_out["methods"]["sir"] = {
                    "sir_summary": {
                        "n_proposals": args.n_proposals,
                        "n_select": args.n_select,
                        "scorer_calls": sir_res.scorer_calls,
                        "ess_cond": sir_res.ess_cond,
                        "ess_total": sir_res.ess_total,
                        "ess_fraction": sir_res.ess_fraction,
                        "full_support": sir_res.full_support,
                    },
                    "closed_panel": compact_closed_panel(cp_sir, is_two_request=False),
                    "open_space": compact_open_space(os_sir),
                }

            # 2. Weight-space methods: dpo, dpo_fkl (+ dpo_fkl_sir), rwr_fkl, dpo_fkl_shuffled
            trained_specs = [
                ("dpo", "dpo", pairs, None, 0.0),
                ("dpo_fkl", "dpo_fkl", pairs, None, args.fkl_weight),
                ("rwr_fkl", "rwr_fkl", None, rewards, args.fkl_weight),
                ("dpo_fkl_shuffled", "dpo_fkl", shuf_pairs, None, args.fkl_weight),
            ]
            for label, method_name, use_pairs, use_rewards, use_fkl in trained_specs:
                if label not in args.methods and not (label == "dpo_fkl" and "dpo_fkl_sir" in args.methods):
                    continue
                reset_policy_weights(policy, reset_state)
                t0 = time.perf_counter()
                tr_res = train_steered_policy(
                    policy,
                    ref_policy,
                    template,
                    train_seqs,
                    method=method_name,
                    mode=mode,
                    pairs=use_pairs,
                    rewards=use_rewards,
                    piggen_top_k=args.piggen_top_k if isinstance(policy, PIgGenPolicy) else None,
                    train_steps=args.train_steps,
                    lr=args.lr,
                    beta=args.dpo_beta,
                    temperature=args.rwr_temperature,
                    fkl_weight=use_fkl,
                    fkl_samples=args.fkl_samples,
                    reference_steps=sample_steps,
                    batch_size=args.train_batch_size,
                    forward_batch_size=args.forward_batch_size,
                    max_grad_norm=args.max_grad_norm,
                    seed=3000 + 31 * seed + k,
                )
                pol_scores = score_panel_detached(policy, test_seqs, mode=mode, batch_size=args.eval_batch_size)
                cp = evaluate_closed_panel_boltzmann(
                    test_seqs,
                    {"cmet": pol_scores},
                    {"cmet": ref_test_scores},
                    {"cmet": data["test_requested"]},
                    temperatures=temps,
                    downstream_labels=data["test_downstream"],
                    top_ks=(20, 50, 100),
                    assay_metadata=data["assay_metadata"],
                )
                open_draws = policy.sample(
                    template,
                    n_samples=args.n_open_samples,
                    temperature=1.0,
                    top_p=1.0,
                    seed=4000 + seed,
                    steps=sample_steps,
                    batch_size=args.eval_batch_size,
                )
                os_rep = evaluate_open_space_samples(
                    open_draws,
                    template,
                    train_sequences=train_seqs,
                    ref_policy=ref_policy,
                    reference_samples=ref_open,
                    batch_size=args.eval_batch_size,
                )
                if label in args.methods:
                    tr_doc = tr_res.document()
                    seed_out["methods"][label] = {
                        "elapsed_seconds": round(time.perf_counter() - t0, 2),
                        "train_summary": {
                            "completed_steps": tr_doc["completed_steps"],
                            "updated_steps": tr_doc["movement"]["updated_steps"],
                            "selected_elements": tr_doc["selected_elements"],
                            "final_step": tr_doc["history"][-1] if tr_doc["history"] else None,
                        },
                        "closed_panel": compact_closed_panel(cp, is_two_request=False),
                        "open_space": compact_open_space(os_rep),
                    }
                if label == "dpo_fkl" and "dpo_fkl_sir" in args.methods:
                    sir_post = sir_sample(
                        policy,
                        template,
                        scorer,
                        n_proposals=args.n_proposals,
                        n_select=args.n_select,
                        reward_beta=args.sir_reward_beta,
                        temperature=1.0,
                        top_p=1.0,
                        steps=sample_steps,
                        include_piggen_cond_correction=isinstance(policy, PIgGenPolicy),
                        resample_mode="systematic",
                        seed=5000 + seed,
                        batch_size=args.eval_batch_size,
                    )
                    tilted_post = LogProbBatch(
                        values=pol_scores.values + probe_test_scores / args.sir_reward_beta,
                        mode=mode,
                    )
                    cp_post = evaluate_closed_panel_boltzmann(
                        test_seqs,
                        {"cmet": tilted_post},
                        {"cmet": ref_test_scores},
                        {"cmet": data["test_requested"]},
                        temperatures=temps,
                        downstream_labels=data["test_downstream"],
                        top_ks=(20, 50, 100),
                        assay_metadata=data["assay_metadata"],
                    )
                    os_post = evaluate_open_space_samples(
                        sir_post,
                        template,
                        train_sequences=train_seqs,
                        ref_policy=ref_policy,
                        reference_samples=ref_open,
                        batch_size=args.eval_batch_size,
                    )
                    seed_out["methods"]["dpo_fkl_sir"] = {
                        "sir_summary": {
                            "n_proposals": args.n_proposals,
                            "n_select": args.n_select,
                            "scorer_calls": sir_post.scorer_calls,
                            "ess_cond": sir_post.ess_cond,
                            "ess_total": sir_post.ess_total,
                            "ess_fraction": sir_post.ess_fraction,
                            "full_support": sir_post.full_support,
                        },
                        "closed_panel": compact_closed_panel(cp_post, is_two_request=False),
                        "open_space": compact_open_space(os_post),
                    }

            seed_out["elapsed_seconds"] = round(time.perf_counter() - t_seed, 2)
            runs_by_budget[str(k)][str(seed)] = seed_out
            print(f"[Emibetuzumab | {args.backbone} | k={k} | seed={seed}] done in {seed_out['elapsed_seconds']}s", flush=True)
            # Incremental savepoint after every seed
            (out_dir / f"emi_k{k}_seed{seed}.json").write_text(
                json.dumps(seed_out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

    return {
        "benchmark": "emibetuzumab",
        "panel_sha256": data["panel_sha256"],
        "zeroshot": {
            "closed_panel": compact_closed_panel(zeroshot_closed, is_two_request=False),
            "open_space": compact_open_space(zeroshot_open),
        },
        "runs_by_budget": runs_by_budget,
    }


def run_ym0693(args, policy, ref_policy, reset_state, out_dir: Path) -> dict[str, Any]:
    data = load_ym0693_panel(Path(args.ym0693_parquet))
    template = data["template"]
    all_seqs = data["seqs"]
    mode = args.objective_mode
    sample_steps = args.dplm_sample_steps if isinstance(policy, DPLMPolicy) else None
    temps = [float(t) for t in args.temperatures]

    # Pre-score all 587 dual-usable scFvs under ref_policy ONCE
    ref_all_scores = score_panel_detached(ref_policy, all_seqs, mode=mode, batch_size=args.eval_batch_size)
    ref_open = ref_policy.sample(
        template,
        n_samples=args.n_open_samples,
        temperature=1.0,
        top_p=1.0,
        seed=9101,
        steps=sample_steps,
        batch_size=args.eval_batch_size,
    )

    runs_by_budget: dict[str, Any] = {}
    for k in args.budgets:
        runs_by_budget[str(k)] = {}
        for seed in args.seeds:
            t_seed = time.perf_counter()
            rng = np.random.default_rng(20000 + 131 * seed)
            perm = rng.permutation(len(all_seqs))
            train_pool_idx = perm[:256]
            test_idx = sorted(perm[256:].tolist())
            train_idx = train_pool_idx[:k]

            train_seqs = [all_seqs[int(i)] for i in train_idx]
            test_seqs = [all_seqs[int(i)] for i in test_idx]
            req_labels = {
                "human_selective": [data["human_selective"][int(i)] for i in test_idx],
                "cross_reactive": [data["cross_reactive"][int(i)] for i in test_idx],
            }
            ref_test = LogProbBatch(values=ref_all_scores.values[test_idx], mode=mode)
            ref_scores_pair = {"human_selective": ref_test, "cross_reactive": ref_test}

            train_h = data["human_kd"][train_idx].copy()
            train_m = data["mouse_kd"][train_idx].copy()
            scorer_a, scorer_b, u_a, u_b, probe_meta = fit_ym0693_probe_scorers(
                ref_policy, train_seqs, train_h, train_m, batch_size=args.eval_batch_size
            )
            probe_test_a = torch.tensor(scorer_a(test_seqs), dtype=torch.float64)
            probe_test_b = torch.tensor(scorer_b(test_seqs), dtype=torch.float64)

            pairs_a = sample_continuous_utility_pairs(u_a, max_pairs=args.max_pairs, seed=seed + 17)
            pairs_b = sample_continuous_utility_pairs(u_b, max_pairs=args.max_pairs, seed=seed + 23)
            shuf_order = rng.permutation(len(train_seqs))
            shuf_pairs_a = sample_continuous_utility_pairs(u_a[shuf_order], max_pairs=args.max_pairs, seed=seed + 37)
            shuf_pairs_b = sample_continuous_utility_pairs(u_b[shuf_order], max_pairs=args.max_pairs, seed=seed + 41)
            rew_a = torch.tensor(u_a, dtype=torch.float64)
            rew_b = torch.tensor(u_b, dtype=torch.float64)

            seed_out: dict[str, Any] = {"probe_meta": probe_meta, "methods": {}}

            # Zero-shot (request-blind control on this exact split)
            if "zeroshot" in args.methods:
                cp_zs = evaluate_closed_panel_boltzmann(
                    test_seqs,
                    ref_scores_pair,
                    ref_scores_pair,
                    req_labels,
                    temperatures=temps,
                    downstream_labels=None,
                    top_ks=(20, 50, 100),
                    assay_metadata=data["assay_metadata"],
                )
                seed_out["methods"]["zeroshot"] = {
                    "closed_panel": compact_closed_panel(cp_zs, is_two_request=True),
                }

            # SIR on frozen ref_policy (Request A and Request B separately)
            if "sir" in args.methods:
                sir_a = sir_sample(
                    ref_policy,
                    template,
                    scorer_a,
                    n_proposals=args.n_proposals,
                    n_select=args.n_select,
                    reward_beta=args.sir_reward_beta,
                    temperature=1.0,
                    top_p=1.0,
                    steps=sample_steps,
                    include_piggen_cond_correction=isinstance(ref_policy, PIgGenPolicy),
                    resample_mode="systematic",
                    seed=6000 + seed,
                    batch_size=args.eval_batch_size,
                )
                sir_b = sir_sample(
                    ref_policy,
                    template,
                    scorer_b,
                    n_proposals=args.n_proposals,
                    n_select=args.n_select,
                    reward_beta=args.sir_reward_beta,
                    temperature=1.0,
                    top_p=1.0,
                    steps=sample_steps,
                    include_piggen_cond_correction=isinstance(ref_policy, PIgGenPolicy),
                    resample_mode="systematic",
                    seed=6500 + seed,
                    batch_size=args.eval_batch_size,
                )
                cp_sir = evaluate_closed_panel_boltzmann(
                    test_seqs,
                    {
                        "human_selective": LogProbBatch(values=ref_test.values + probe_test_a / args.sir_reward_beta, mode=mode),
                        "cross_reactive": LogProbBatch(values=ref_test.values + probe_test_b / args.sir_reward_beta, mode=mode),
                    },
                    ref_scores_pair,
                    req_labels,
                    temperatures=temps,
                    downstream_labels=None,
                    top_ks=(20, 50, 100),
                    assay_metadata=data["assay_metadata"],
                )
                div_sir = compute_request_divergence(list(sir_a.selected), list(sir_b.selected))
                seed_out["methods"]["sir"] = {
                    "sir_ess_total": {"human_selective": sir_a.ess_total, "cross_reactive": sir_b.ess_total},
                    "sir_ess_cond": {"human_selective": sir_a.ess_cond, "cross_reactive": sir_b.ess_cond},
                    "closed_panel": compact_closed_panel(cp_sir, is_two_request=True),
                    "request_divergence": {
                        "mean_js_nats": round(div_sir["mean_js_nats"], 5),
                        "mean_tv": round(div_sir["mean_tv"], 5),
                    },
                }

            # Weight-space methods (train Policy A and Policy B separately from same ref_policy!)
            trained_specs = [
                ("dpo", "dpo", pairs_a, pairs_b, None, None, 0.0),
                ("dpo_fkl", "dpo_fkl", pairs_a, pairs_b, None, None, args.fkl_weight),
                ("rwr_fkl", "rwr_fkl", None, None, rew_a, rew_b, args.fkl_weight),
                ("dpo_fkl_shuffled", "dpo_fkl", shuf_pairs_a, shuf_pairs_b, None, None, args.fkl_weight),
            ]
            for label, method_name, p_a, p_b, r_a, r_b, use_fkl in trained_specs:
                if label not in args.methods and not (label == "dpo_fkl" and "dpo_fkl_sir" in args.methods):
                    continue
                t0 = time.perf_counter()
                pol_scores_map: dict[str, LogProbBatch] = {}
                open_pools: dict[str, Any] = {}
                open_reports: dict[str, Any] = {}
                train_summaries: dict[str, Any] = {}
                sir_post_map: dict[str, Any] = {}

                for req_name, u_pairs, u_rews, req_offset, req_scorer in (
                    ("human_selective", p_a, r_a, 0, scorer_a),
                    ("cross_reactive", p_b, r_b, 500, scorer_b),
                ):
                    reset_policy_weights(policy, reset_state)
                    tr_res = train_steered_policy(
                        policy,
                        ref_policy,
                        template,
                        train_seqs,
                        method=method_name,
                        mode=mode,
                        pairs=u_pairs,
                        rewards=u_rews,
                        piggen_top_k=args.piggen_top_k if isinstance(policy, PIgGenPolicy) else None,
                        train_steps=args.train_steps,
                        lr=args.lr,
                        beta=args.dpo_beta,
                        temperature=args.rwr_temperature,
                        fkl_weight=use_fkl,
                        fkl_samples=args.fkl_samples,
                        reference_steps=sample_steps,
                        batch_size=args.train_batch_size,
                        forward_batch_size=args.forward_batch_size,
                        max_grad_norm=args.max_grad_norm,
                        seed=7000 + req_offset + 31 * seed + k,
                    )
                    pol_scores_map[req_name] = score_panel_detached(
                        policy, test_seqs, mode=mode, batch_size=args.eval_batch_size
                    )
                    draws = policy.sample(
                        template,
                        n_samples=args.n_open_samples,
                        temperature=1.0,
                        top_p=1.0,
                        seed=8000 + req_offset + seed,
                        steps=sample_steps,
                        batch_size=args.eval_batch_size,
                    )
                    open_pools[req_name] = draws
                    open_reports[req_name] = compact_open_space(
                        evaluate_open_space_samples(
                            draws,
                            template,
                            train_sequences=train_seqs,
                            ref_policy=ref_policy,
                            reference_samples=ref_open,
                            batch_size=args.eval_batch_size,
                        )
                    )
                    tr_doc = tr_res.document()
                    train_summaries[req_name] = {
                        "updated_steps": tr_doc["movement"]["updated_steps"],
                        "selected_elements": tr_doc["selected_elements"],
                        "final_step": tr_doc["history"][-1] if tr_doc["history"] else None,
                    }
                    if label == "dpo_fkl" and "dpo_fkl_sir" in args.methods:
                        sir_post_map[req_name] = sir_sample(
                            policy,
                            template,
                            req_scorer,
                            n_proposals=args.n_proposals,
                            n_select=args.n_select,
                            reward_beta=args.sir_reward_beta,
                            temperature=1.0,
                            top_p=1.0,
                            steps=sample_steps,
                            include_piggen_cond_correction=isinstance(policy, PIgGenPolicy),
                            resample_mode="systematic",
                            seed=8500 + req_offset + seed,
                            batch_size=args.eval_batch_size,
                        )

                cp = evaluate_closed_panel_boltzmann(
                    test_seqs,
                    pol_scores_map,
                    ref_scores_pair,
                    req_labels,
                    temperatures=temps,
                    downstream_labels=None,
                    top_ks=(20, 50, 100),
                    assay_metadata=data["assay_metadata"],
                )
                div = compute_request_divergence(
                    list(open_pools["human_selective"].sequences),
                    list(open_pools["cross_reactive"].sequences),
                )
                if label in args.methods:
                    seed_out["methods"][label] = {
                        "elapsed_seconds": round(time.perf_counter() - t0, 2),
                        "train_summaries": train_summaries,
                        "closed_panel": compact_closed_panel(cp, is_two_request=True),
                        "open_space": open_reports,
                        "request_divergence": {
                            "mean_js_nats": round(div["mean_js_nats"], 5),
                            "mean_tv": round(div["mean_tv"], 5),
                        },
                    }
                if label == "dpo_fkl" and "dpo_fkl_sir" in args.methods:
                    cp_post = evaluate_closed_panel_boltzmann(
                        test_seqs,
                        {
                            "human_selective": LogProbBatch(
                                values=pol_scores_map["human_selective"].values + probe_test_a / args.sir_reward_beta,
                                mode=mode,
                            ),
                            "cross_reactive": LogProbBatch(
                                values=pol_scores_map["cross_reactive"].values + probe_test_b / args.sir_reward_beta,
                                mode=mode,
                            ),
                        },
                        ref_scores_pair,
                        req_labels,
                        temperatures=temps,
                        downstream_labels=None,
                        top_ks=(20, 50, 100),
                        assay_metadata=data["assay_metadata"],
                    )
                    div_post = compute_request_divergence(
                        list(sir_post_map["human_selective"].selected),
                        list(sir_post_map["cross_reactive"].selected),
                    )
                    seed_out["methods"]["dpo_fkl_sir"] = {
                        "closed_panel": compact_closed_panel(cp_post, is_two_request=True),
                        "request_divergence": {
                            "mean_js_nats": round(div_post["mean_js_nats"], 5),
                            "mean_tv": round(div_post["mean_tv"], 5),
                        },
                    }

            seed_out["elapsed_seconds"] = round(time.perf_counter() - t_seed, 2)
            runs_by_budget[str(k)][str(seed)] = seed_out
            print(f"[YM_0693 | {args.backbone} | k={k} | seed={seed}] done in {seed_out['elapsed_seconds']}s", flush=True)
            (out_dir / f"ym0693_k{k}_seed{seed}.json").write_text(
                json.dumps(seed_out, indent=2, allow_nan=False) + "\n", encoding="utf-8"
            )

    return {
        "benchmark": "ym0693",
        "panel_sha256": data["panel_sha256"],
        "runs_by_budget": runs_by_budget,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)

    exp = sub.add_parser("export-emi-panel", help="Build portable Emibetuzumab panel JSON from local source files")
    exp.add_argument("--split-manifest-csv", required=True)
    exp.add_argument("--emi-binding-csv", required=True)
    exp.add_argument("--iso-binding-csv", required=True)
    exp.add_argument("--binding-xlsx", required=True)
    exp.add_argument("--output-json", required=True)

    run = sub.add_parser("run", help="Run Stage A2 generative steering matrix")
    run.add_argument("--benchmark", required=True, choices=("emibetuzumab", "ym0693"))
    run.add_argument("--backbone", required=True, choices=("piggen", "dplm_150m", "dplm_650m"))
    run.add_argument("--weights-dir", required=True)
    run.add_argument("--pins-path", default=str(ROOT / "configs/experiments/dplm_pins.json"))
    run.add_argument("--emi-panel-json", default=None)
    run.add_argument("--ym0693-parquet", default=None)
    run.add_argument("--output-dir", required=True)
    run.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    run.add_argument("--objective-mode", default=None, choices=("exact_ar_full", "exact_ar_edit_tf", "masked_pll_edit"))
    run.add_argument("--methods", nargs="+", default=list(ALL_METHODS), choices=ALL_METHODS)
    run.add_argument("--budgets", nargs="+", type=int, default=[64, 256])
    run.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2])
    run.add_argument("--temperatures", nargs="+", type=float, default=[0.5, 1.0])
    run.add_argument("--piggen-top-k", type=int, default=4, help="Last K transformer blocks + embed_out for p-IgGen (0 = all)")
    run.add_argument("--dplm-lora-rank", type=int, default=16)
    run.add_argument("--dplm-sample-steps", type=int, default=4)
    run.add_argument("--train-steps", type=int, default=40)
    run.add_argument("--lr", type=float, default=1e-4)
    run.add_argument("--dpo-beta", type=float, default=0.1)
    run.add_argument("--rwr-temperature", type=float, default=0.5)
    run.add_argument("--fkl-weight", type=float, default=0.5)
    run.add_argument("--fkl-samples", type=int, default=8)
    run.add_argument("--max-pairs", type=int, default=256)
    run.add_argument("--train-batch-size", type=int, default=32)
    run.add_argument("--forward-batch-size", type=int, default=16)
    run.add_argument("--eval-batch-size", type=int, default=32)
    run.add_argument("--max-grad-norm", type=float, default=1.0)
    run.add_argument("--n-proposals", type=int, default=128)
    run.add_argument("--n-select", type=int, default=32)
    run.add_argument("--sir-reward-beta", type=float, default=0.5)
    run.add_argument("--n-open-samples", type=int, default=64)
    return p


def main() -> None:
    args = build_parser().parse_args()
    if args.command == "export-emi-panel":
        out = build_emibetuzumab_panel_json(
            split_manifest_csv=Path(args.split_manifest_csv),
            emi_binding_csv=Path(args.emi_binding_csv),
            iso_binding_csv=Path(args.iso_binding_csv),
            binding_xlsx=Path(args.binding_xlsx),
            output_json=Path(args.output_json),
        )
        print(f"Exported portable Emibetuzumab panel JSON to {out} ({out.stat().st_size} bytes)")
        return

    if args.objective_mode is None:
        args.objective_mode = "exact_ar_full" if args.backbone == "piggen" else "masked_pll_edit"
    if args.piggen_top_k == 0:
        args.piggen_top_k = None

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    policy, ref_policy, reset_state = load_trainable_policy(
        args.backbone,
        Path(args.weights_dir),
        device=args.device,
        lora_rank=args.dplm_lora_rank,
        score_batch_size=args.eval_batch_size,
        pins_path=Path(args.pins_path),
    )

    if args.benchmark == "emibetuzumab":
        if not args.emi_panel_json:
            raise ValueError("--emi-panel-json is required for --benchmark emibetuzumab")
        result = run_emibetuzumab(args, policy, ref_policy, reset_state, out_dir)
    else:
        if not args.ym0693_parquet:
            raise ValueError("--ym0693-parquet is required for --benchmark ym0693")
        result = run_ym0693(args, policy, ref_policy, reset_state, out_dir)

    summary = {
        "schema": "stage-a2-generative-steering/1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": round(time.perf_counter() - t_start, 2),
        "hardware": {
            "device": args.device,
            "gpu_name": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else "cpu",
            "torch_version": torch.__version__,
        },
        "config": {
            "benchmark": args.benchmark,
            "backbone": args.backbone,
            "objective_mode": args.objective_mode,
            "methods": args.methods,
            "budgets": args.budgets,
            "seeds": args.seeds,
            "temperatures": args.temperatures,
            "piggen_top_k": args.piggen_top_k,
            "dplm_lora_rank": args.dplm_lora_rank,
            "dplm_sample_steps": args.dplm_sample_steps,
            "train_steps": args.train_steps,
            "lr": args.lr,
            "dpo_beta": args.dpo_beta,
            "rwr_temperature": args.rwr_temperature,
            "fkl_weight": args.fkl_weight,
            "fkl_samples": args.fkl_samples,
            "max_pairs": args.max_pairs,
            "train_batch_size": args.train_batch_size,
            "forward_batch_size": args.forward_batch_size,
            "sir_reward_beta": args.sir_reward_beta,
            "n_proposals": args.n_proposals,
            "n_select": args.n_select,
            "n_open_samples": args.n_open_samples,
        },
        "result": result,
    }
    summary_path = out_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote Stage A2 summary to {summary_path} ({summary['elapsed_seconds']}s total)")

    del policy, ref_policy, reset_state
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
