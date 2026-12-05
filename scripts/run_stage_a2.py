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

Works identically on a local GPU (e.g. GTX 1650 SUPER for p-IgGen) and Google Colab (L4 or A100,
for DPLM-150M / DPLM-650M LoRA). Never downloads weights automatically; point `--weights-dir`
to verified local pinned weights. The runner knows nothing about Colab or Drive: it only imports the
stdlib-only persistence utilities of `colab_stage_a2_helpers.py`.

Custody and resume (`--resume`):
  * Before any model is loaded the runner validates its arguments, loads the panel and computes a
    `scientific_fingerprint` (SHA-256 over the exact source bytes, panel, pinned weights and every
    scientific/training/sampling knob). Every persisted document is sealed and bound to it.
  * Results are committed atomically after each independent method group (`zeroshot`, `sir`, `dpo`,
    `dpo_fkl` together with `dpo_fkl_sir`, `rwr_fkl`, `dpo_fkl_shuffled`). A resumed run reuses every
    validated group, recomputes only what is missing, and never relabels the execution metadata of a
    reused unit. A directory with committed work is refused without `--resume`; legacy, unbound,
    corrupt or mismatched files are refused loudly (use a fresh `--output-dir`).
  * When everything requested is already complete, `--resume` rebuilds `summary.json` from the
    validated savepoints and returns without loading a model.
"""
from __future__ import annotations

import argparse
import copy
import datetime
import json
import math
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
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
SCRIPTS_DIR = Path(__file__).resolve().parent
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from colab_stage_a2_helpers import (  # noqa: E402  (stdlib-only persistence utilities; no Colab/torch import happens here)
    atomic_json,
    canonical_sha256,
    classify_gpu_tier,
    has_valid_seal,
    release_cuda_memory,
    seal_document,
    sha256_file,
    strict_json_loads,
    utc_now,
)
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
from smallAntibodyGen.posttrain.logprob import DPLM_MODES, PIGGEN_MODES  # noqa: E402

YM0693_SHA256 = "6b82f9bb39c835ec160ca192ef0e1ba165a0d6651c520791081e800c485c907b"
YM0693_LINKER = "GGGGSGGGGSGGGGS"
YM0693_HCDR3_LO, YM0693_HCDR3_HI = 96, 113
YM0693_HUMAN_COL = "TIGIT_22-137_POI-AGA2"
YM0693_MOUSE_COL = "TIGIT_Mouse"

EMI_SITES_VH = (32, 49, 54, 55, 56, 98, 100, 103)
XLSX_NS = "{http://schemas.openxmlformats.org/spreadsheetml/2006/main}"

ALL_METHODS = ("zeroshot", "sir", "dpo", "dpo_fkl", "dpo_fkl_sir", "rwr_fkl", "dpo_fkl_shuffled")

#: Seed of the scoped RNG context that wraps model/adapter construction. LoRA `kaiming_uniform_` therefore draws the same
#: initial adapter on every run, however many ambient RNG draws happened earlier in the process. Every per-method training
#: and sampling seed below is a separate, verbatim formula and is unaffected.
MODEL_INIT_SEED = 0

#: `perm[:256]` below: the YM_0693 training pool cannot supply more than this many labelled rows per seed.
YM0693_TRAIN_POOL = 256
PIGGEN_REPO = "ollieturnbull/p-IgGen"
PIGGEN_MANIFEST_PATH = ROOT / "specs" / "benchmarks" / "piggen_backbone.json"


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
    atomic_json(output_json, payload, indent=None)  # temp sibling + fsync + os.replace: a failed export keeps any earlier panel intact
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
    """Build `(policy, ref_policy, reset_state_cpu)` for Stage A2 without reloading weights between arms.

    Construction runs inside `torch.random.fork_rng` seeded with `MODEL_INIT_SEED` (CPU and, for a CUDA target, every CUDA
    device), so the LoRA `kaiming_uniform_` initialisation is identical on every run regardless of earlier ambient RNG draws,
    and the caller's RNG state is restored afterwards. The reset state returned here is that initial adapter.
    """
    target = torch.device(device)
    cuda_target = target.type == "cuda"
    fork_devices = list(range(torch.cuda.device_count())) if cuda_target else []
    with torch.random.fork_rng(devices=fork_devices):
        torch.manual_seed(MODEL_INIT_SEED)
        if cuda_target:
            torch.cuda.manual_seed_all(MODEL_INIT_SEED)
        return _construct_policy(
            backbone,
            weights_dir,
            device=device,
            lora_rank=lora_rank,
            score_batch_size=score_batch_size,
            pins_path=pins_path,
        )


def _construct_policy(
    backbone: str,
    weights_dir: Path,
    *,
    device: str,
    lora_rank: int,
    score_batch_size: int,
    pins_path: Path,
) -> tuple[PIgGenPolicy | DPLMPolicy, PIgGenPolicy | DPLMPolicy, dict[str, torch.Tensor]]:
    """Unseeded construction body of `load_trainable_policy` (call it only through that wrapper)."""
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


# ------------------------------------------------------------------------------------------------
# Custody: scientific fingerprint, sealed savepoints, resume validation and summary reconstruction
# ------------------------------------------------------------------------------------------------

FINGERPRINT_CONTRACT = "stage-a2-fingerprint/1"
MANIFEST_SCHEMA = "stage-a2-run-manifest/1"
SAVEPOINT_SCHEMA = "stage-a2-seed-savepoint/1"
EMI_ZEROSHOT_SCHEMA = "stage-a2-emi-zeroshot/1"
SUMMARY_SCHEMA = "stage-a2-generative-steering/1"

MANIFEST_NAME = "run_manifest.json"
EMI_ZEROSHOT_NAME = "emi_zeroshot.json"
SUMMARY_NAME = "summary.json"
_RUN_FILES = (MANIFEST_NAME, EMI_ZEROSHOT_NAME, SUMMARY_NAME)
_SAVEPOINT_NAME = re.compile(r"^(emi|ym0693)_k([0-9]+)_seed([0-9]+)\.json$")
_UNIT_PREFIX = {"emibetuzumab": "emi", "ym0693": "ym0693"}

#: Independent method groups, in execution order. `dpo_fkl` also yields `dpo_fkl_sir` (one training run feeds both) and the two are
#: committed together in ONE savepoint update. `zeroshot` is a per-seed group for YM_0693 only; the Emibetuzumab zero-shot baseline is
#: one global document (`emi_zeroshot.json`).
GROUP_ORDER = ("zeroshot", "sir", "dpo", "dpo_fkl", "rwr_fkl", "dpo_fkl_shuffled")
_GROUP_METHODS = {
    "zeroshot": ("zeroshot",),
    "sir": ("sir",),
    "dpo": ("dpo",),
    "dpo_fkl": ("dpo_fkl", "dpo_fkl_sir"),
    "rwr_fkl": ("rwr_fkl",),
    "dpo_fkl_shuffled": ("dpo_fkl_shuffled",),
}
_PROBE_SELECTION_KEYS = ("best_C", "ridge_alpha_human", "ridge_alpha_mouse")
_REQUESTS = ("human_selective", "cross_reactive")
_LEGACY_HINT = "legacy, unbound, edited or corrupt files are never adopted; use a fresh --output-dir"

#: Config keys echoed from the fingerprint payload into `summary["config"]`.
_CONFIG_KEYS = (
    "benchmark", "backbone", "objective_mode", "token_layout", "methods", "budgets", "seeds", "temperatures", "piggen_top_k",
    "dplm_lora_rank", "dplm_sample_steps", "train_steps", "lr", "dpo_beta", "rwr_temperature", "fkl_weight", "fkl_samples",
    "max_pairs", "train_batch_size", "forward_batch_size", "eval_batch_size", "max_grad_norm", "sir_reward_beta", "n_proposals",
    "n_select", "n_open_samples", "model_init_seed",
)


def group_method_names(group: str, methods) -> list[str]:
    """The requested methods that `group` yields (`dpo_fkl` yields `dpo_fkl_sir` too when both were requested)."""
    return [name for name in _GROUP_METHODS[group] if name in methods]


def requested_groups(benchmark: str, methods) -> list[str]:
    """Canonically ordered groups a run must complete per `(k, seed)`; empty groups (nothing requested) are dropped."""
    groups = [group for group in GROUP_ORDER if group_method_names(group, methods)]
    if benchmark == "emibetuzumab":
        groups = [group for group in groups if group != "zeroshot"]  # the global baseline is its own document
    return groups


def _require_int(name: str, value: Any, minimum: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"--{name.replace('_', '-')} must be an integer >= {minimum}, got {value!r}")
    return value


def _require_float(name: str, value: Any, *, strictly_positive: bool = True) -> float:
    bad = isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value)
    if not bad:
        bad = value <= 0 if strictly_positive else value < 0
    if bad:
        raise ValueError(f"--{name.replace('_', '-')} must be a finite number {'> 0' if strictly_positive else '>= 0'}, got {value!r}")
    return float(value)


def normalize_args(args: argparse.Namespace) -> argparse.Namespace:
    """Validate the `run` arguments and resolve their defaults IN PLACE. Idempotent and pure: no file, model or CUDA access.

    `objective_mode` defaults per backbone, `--piggen-top-k 0` means every block (`None`), `methods` becomes canonical
    (`ALL_METHODS` order, deduplicated); budgets/seeds/temperatures keep the caller's order but must not repeat.
    """
    piggen = args.backbone == "piggen"
    if args.objective_mode is None:
        args.objective_mode = "exact_ar_full" if piggen else "masked_pll_edit"
    allowed = PIGGEN_MODES if piggen else DPLM_MODES
    if args.objective_mode not in allowed:
        raise ValueError(f"objective mode {args.objective_mode!r} is not valid for backbone {args.backbone!r}; expected one of {sorted(allowed)}")
    if args.piggen_top_k == 0:  # CLI convention: 0 = every transformer block
        args.piggen_top_k = None
    if args.piggen_top_k is not None:
        _require_int("piggen_top_k", args.piggen_top_k, 1)

    requested = list(args.methods)
    unknown = sorted(set(requested) - set(ALL_METHODS))
    if unknown or not requested:
        raise ValueError(f"--methods must be a non-empty subset of {list(ALL_METHODS)}, got {requested!r}")
    args.methods = [method for method in ALL_METHODS if method in set(requested)]

    args.budgets = [_require_int("budgets", k, 1) for k in args.budgets]
    args.seeds = [_require_int("seeds", seed, 0) for seed in args.seeds]
    args.temperatures = [_require_float("temperatures", t) for t in args.temperatures]
    for name, values in (("budgets", args.budgets), ("seeds", args.seeds), ("temperatures", args.temperatures)):
        if not values or len(set(values)) != len(values):
            raise ValueError(f"--{name} must be a non-empty list without repeats, got {values!r}")
    if args.benchmark == "ym0693" and max(args.budgets) > YM0693_TRAIN_POOL:
        raise ValueError(f"YM_0693 trains on at most {YM0693_TRAIN_POOL} labelled rows per seed; got budget {max(args.budgets)}")

    for name, minimum in (
        ("train_steps", 1), ("max_pairs", 1), ("train_batch_size", 1), ("forward_batch_size", 1), ("eval_batch_size", 1),
        ("n_proposals", 1), ("n_select", 1), ("n_open_samples", 1), ("fkl_samples", 0), ("dplm_lora_rank", 1),
        ("dplm_sample_steps", 1),
    ):
        _require_int(name, getattr(args, name), minimum)
    for name in ("lr", "dpo_beta", "rwr_temperature", "max_grad_norm", "sir_reward_beta"):
        _require_float(name, getattr(args, name))
    _require_float("fkl_weight", args.fkl_weight, strictly_positive=False)
    return args


def code_revision() -> dict[str, Any]:
    """`{"commit", "dirty"}` of the checkout (metadata only: the fingerprint binds the exact code bytes). `None` values if git is absent."""

    def git(*arguments: str) -> str | None:
        try:
            done = subprocess.run(["git", *arguments], cwd=ROOT, capture_output=True, text=True, timeout=30, check=False)
        except (OSError, subprocess.SubprocessError):
            return None
        return done.stdout.strip() if done.returncode == 0 else None

    commit = git("rev-parse", "HEAD")
    status = git("status", "--porcelain", "--untracked-files=no")
    return {"commit": commit, "dirty": None if status is None else bool(status)}


def source_digests() -> dict[str, str]:
    """SHA-256 of this script and of every non-test `.py` file of the package, keyed by sorted repo-relative POSIX path."""
    digests = {"scripts/run_stage_a2.py": sha256_file(Path(__file__).resolve())}
    entries = []
    for path in (ROOT / "src" / "smallAntibodyGen").rglob("*.py"):
        relative = path.relative_to(ROOT)
        if "tests" in relative.parts or "__pycache__" in relative.parts:
            continue
        entries.append((relative.as_posix(), path))
    for name, path in sorted(entries, key=lambda entry: entry[0]):
        digests[name] = sha256_file(path)
    return digests


def pinned_weights_identity(args: argparse.Namespace) -> dict[str, Any]:
    """Repo, revision and per-file byte size + SHA-256 of the pinned weights: from `dplm_pins.json` or the p-IgGen manifest."""
    if args.backbone == "piggen":
        manifest = json.loads(PIGGEN_MANIFEST_PATH.read_text(encoding="utf-8"))
        files = {
            entry["relative_path"]: {"bytes": int(entry["size_bytes"]), "sha256": entry["sha256"]}
            for entry in sorted(manifest["files"], key=lambda item: item["relative_path"])
        }
        return {"repo": PIGGEN_REPO, "revision": manifest["release_version"], "files": files}
    pins = dplm_pins.load_pins(Path(args.pins_path))
    entry = pins["variants"].get(args.backbone)
    if not isinstance(entry, dict):
        raise ValueError(f"the pins file pins no {args.backbone!r} variant")
    files = {name: {"bytes": int(block["bytes"]), "sha256": block["sha256"]} for name, block in sorted(entry["files"].items())}
    return {"repo": entry["repo"], "revision": entry["revision"], "files": files}


def build_fingerprint_payload(args: argparse.Namespace, panel_sha256: str) -> dict[str, Any]:
    """Everything that decides a result, computed BEFORE any model loads.

    `forward_batch_size` and `eval_batch_size` are deliberately part of it: `DPLMPolicy.sample()` and `sir_sample` chunk their RNG
    draws by batch size, so a different chunking is a different seeded execution and a resume must not silently change it. Knobs
    that do not apply to the backbone (`piggen_top_k` for DPLM, LoRA rank / sample steps for p-IgGen) are `None`, so an irrelevant
    default never changes the fingerprint. Device and paths are excluded: a resume may move between GPUs and directories.
    """
    piggen = args.backbone == "piggen"
    return {
        "contract_version": FINGERPRINT_CONTRACT,
        "source_digests": source_digests(),
        "benchmark": args.benchmark,
        "panel_sha256": panel_sha256,
        "backbone": args.backbone,
        "pinned_weights": pinned_weights_identity(args),
        "objective_mode": args.objective_mode,
        "token_layout": "1+VH+VL+2" if piggen else "single_eos",
        "dplm_lora_rank": None if piggen else int(args.dplm_lora_rank),
        "piggen_top_k": int(args.piggen_top_k) if piggen and args.piggen_top_k is not None else None,
        "model_init_seed": MODEL_INIT_SEED,
        "methods": list(args.methods),
        "budgets": [int(k) for k in args.budgets],
        "seeds": [int(seed) for seed in args.seeds],
        "temperatures": [float(t) for t in args.temperatures],
        "dplm_sample_steps": None if piggen else int(args.dplm_sample_steps),
        "train_steps": int(args.train_steps),
        "lr": float(args.lr),
        "dpo_beta": float(args.dpo_beta),
        "rwr_temperature": float(args.rwr_temperature),
        "fkl_weight": float(args.fkl_weight),
        "fkl_samples": int(args.fkl_samples),
        "max_pairs": int(args.max_pairs),
        "train_batch_size": int(args.train_batch_size),
        "max_grad_norm": float(args.max_grad_norm),
        "n_proposals": int(args.n_proposals),
        "n_select": int(args.n_select),
        "sir_reward_beta": float(args.sir_reward_beta),
        "n_open_samples": int(args.n_open_samples),
        "forward_batch_size": int(args.forward_batch_size),
        "eval_batch_size": int(args.eval_batch_size),
    }


def hardware_metadata(device: str) -> dict[str, Any]:
    """Device, GPU name, tier, memory and torch version of THIS process. Never a path, a credential or an environment dump.

    ``gpu_tier`` is the helpers' classification of the name and capacity (``cpu`` off CUDA); ``total_memory_bytes`` is the device's
    total memory, ``None`` on CPU.
    """
    target = torch.device(device)
    on_cuda = target.type == "cuda" and torch.cuda.is_available()
    gpu_name, total_memory = "cpu", None
    if on_cuda:
        gpu_name = str(torch.cuda.get_device_name(target))
        total_memory = int(torch.cuda.get_device_properties(target).total_memory)
    return {
        "device": str(device),
        "gpu_name": gpu_name,
        "gpu_tier": classify_gpu_tier(on_cuda, gpu_name if on_cuda else None, total_memory),
        "total_memory_bytes": total_memory,
        "torch_version": str(torch.__version__),
    }


def execution_block(args: argparse.Namespace, *, started_utc: str, group_seconds: float, setup_seconds: float) -> dict[str, Any]:
    """Execution metadata of one completed unit. Written once, when the unit completes; a resume never rewrites it."""
    return {
        **hardware_metadata(args.device),
        "started_utc": started_utc,
        "completed_utc": utc_now(),
        "elapsed_seconds": round(float(group_seconds), 2),
        "setup_seconds": round(float(setup_seconds), 2),
    }


def unit_elapsed_seconds(executions: dict[str, Any]) -> float:
    """Compute seconds of a unit: its groups' own time plus the setup time charged to them (canonical order, so it is reproducible)."""
    return round(
        sum(float(executions[group]["elapsed_seconds"]) + float(executions[group]["setup_seconds"]) for group in GROUP_ORDER if group in executions),
        2,
    )


class GroupClock:
    """Times one `(k, seed)` unit. Setup (draw, probe fit, preference pairs) is charged to the first group this session commits;
    each group is timed from the previous commit, so savepoint I/O is never charged to the next group."""

    def __init__(self) -> None:
        self._unit_started = time.perf_counter()
        self._mark = self._unit_started
        self._setup = 0.0
        self._started_utc = utc_now()

    def setup_done(self) -> None:
        self._mark = time.perf_counter()
        self._setup = self._mark - self._unit_started
        self._started_utc = utc_now()

    def lap(self) -> dict[str, Any]:
        timing = {"started_utc": self._started_utc, "group_seconds": time.perf_counter() - self._mark, "setup_seconds": self._setup}
        self._setup = 0.0
        return timing

    def restart(self) -> None:
        self._mark = time.perf_counter()
        self._started_utc = utc_now()


@dataclass
class RunPlan:
    """Everything `prepare_run` established before any model exists: validated arguments, the panel, the fingerprint and the
    validated contents of `--output-dir`. `pending_work` and the benchmark runners work from it."""

    args: argparse.Namespace
    out_dir: Path
    data: dict[str, Any]
    panel_sha256: str
    fingerprint: str
    fingerprint_payload: dict[str, Any]
    requested_groups: list[str]
    manifest: dict[str, Any] | None = None
    emi_zeroshot: dict[str, Any] | None = None
    savepoints: dict[tuple[int, int], dict[str, Any]] = field(default_factory=dict)


def _unit_filename(benchmark: str, k: int, seed: int) -> str:
    return f"{_UNIT_PREFIX[benchmark]}_k{k}_seed{seed}.json"


def _read_bound_document(path: Path, schema: str, fingerprint: str) -> dict[str, Any]:
    """A committed document that is strict JSON, of the expected schema, validly sealed and bound to THIS fingerprint."""
    try:
        document = strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:  # JSONDecodeError and UnicodeDecodeError are ValueErrors
        raise ValueError(f"{path.name} cannot be read as strict JSON ({type(error).__name__}); {_LEGACY_HINT}") from error
    if not isinstance(document, dict) or document.get("schema") != schema:
        found = document.get("schema") if isinstance(document, dict) else type(document).__name__
        raise ValueError(f"{path.name} has schema {found!r}, expected {schema!r}; {_LEGACY_HINT}")
    if not has_valid_seal(document):
        raise ValueError(f"{path.name} is not validly sealed; {_LEGACY_HINT}")
    if document.get("scientific_fingerprint") != fingerprint:
        raise ValueError(
            f"{path.name} is bound to scientific fingerprint {document.get('scientific_fingerprint')!r}, not the current "
            f"{fingerprint!r} (different code, panel, weights or settings); use a fresh --output-dir"
        )
    return document


def _require_mapping(owner: str, container: Any, key: str) -> dict[str, Any]:
    value = container.get(key) if isinstance(container, dict) else None
    if not isinstance(value, dict) or not value:
        raise ValueError(f"{owner}: {key!r} is missing or empty")
    return value


def _require_number(owner: str, container: Any, key: str) -> float:
    value = container.get(key) if isinstance(container, dict) else None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{owner}: {key!r} is missing or not a finite number")
    return float(value)


def _require_requests(owner: str, container: Any, key: str) -> dict[str, Any]:
    block = _require_mapping(owner, container, key)
    if sorted(block) != sorted(_REQUESTS) or any(value is None or value == {} for value in block.values()):
        raise ValueError(f"{owner}: {key!r} must hold a non-empty result for each of {list(_REQUESTS)}")
    return block


_FIELD_CHECKS = {"map": _require_mapping, "number": _require_number, "requests": _require_requests}
_EMI_TRAINED = (("elapsed_seconds", "number"), ("train_summary", "map"), ("closed_panel", "map"), ("open_space", "map"))
_YM_TRAINED = (
    ("elapsed_seconds", "number"), ("train_summaries", "requests"), ("closed_panel", "map"), ("open_space", "requests"),
    ("request_divergence", "map"),
)
#: Result fields a completed method must carry, per benchmark. A savepoint missing any of them is refused, not trusted.
_METHOD_FIELDS = {
    "emibetuzumab": {
        "sir": (("sir_summary", "map"), ("closed_panel", "map"), ("open_space", "map")),
        "dpo": _EMI_TRAINED,
        "dpo_fkl": _EMI_TRAINED,
        "rwr_fkl": _EMI_TRAINED,
        "dpo_fkl_shuffled": _EMI_TRAINED,
        "dpo_fkl_sir": (("sir_summary", "map"), ("closed_panel", "map"), ("open_space", "map")),
    },
    "ym0693": {
        "zeroshot": (("closed_panel", "map"),),
        "sir": (("sir_ess_total", "requests"), ("sir_ess_cond", "requests"), ("closed_panel", "map"), ("request_divergence", "map")),
        "dpo": _YM_TRAINED,
        "dpo_fkl": _YM_TRAINED,
        "rwr_fkl": _YM_TRAINED,
        "dpo_fkl_shuffled": _YM_TRAINED,
        "dpo_fkl_sir": (("closed_panel", "map"), ("request_divergence", "map")),
    },
}


def _check_method(owner: str, benchmark: str, name: str, block: Any) -> None:
    spec = _METHOD_FIELDS[benchmark].get(name)
    if spec is None:
        raise ValueError(f"{owner}: unknown method {name!r}")
    for key, kind in spec:
        _FIELD_CHECKS[kind](f"{owner}: method {name!r}", block, key)


def _check_execution(owner: str, block: Any) -> None:
    if not isinstance(block, dict):
        raise ValueError(f"{owner}: execution metadata is missing")
    for key in ("device", "gpu_name", "gpu_tier", "torch_version", "started_utc", "completed_utc"):
        if not isinstance(block.get(key), str) or not block[key]:
            raise ValueError(f"{owner}: execution metadata lacks {key!r}")
    if "total_memory_bytes" not in block:
        raise ValueError(f"{owner}: execution metadata lacks 'total_memory_bytes'")
    memory = block["total_memory_bytes"]
    if memory is not None and (type(memory) is not int or memory < 0):
        raise ValueError(f"{owner}: execution metadata 'total_memory_bytes' must be a non-negative integer or null, not {memory!r}")
    try:
        completed = datetime.datetime.fromisoformat(block["completed_utc"])
    except ValueError:
        completed = None
    if completed is None or completed.tzinfo is None:  # the summary timestamp is the latest of these: they must be comparable
        raise ValueError(f"{owner}: execution metadata 'completed_utc' is not a timezone-aware ISO-8601 timestamp")
    for key in ("elapsed_seconds", "setup_seconds"):
        if _require_number(owner, block, key) < 0:
            raise ValueError(f"{owner}: execution metadata {key!r} is negative")


def _check_identity(owner: str, document: dict[str, Any], expected: dict[str, Any]) -> None:
    for key, value in expected.items():
        if document.get(key) != value:
            raise ValueError(f"{owner}: {key!r} is {document.get(key)!r}, expected {value!r}; {_LEGACY_HINT}")


def _validate_manifest(manifest: dict[str, Any], args: argparse.Namespace, panel_sha256: str) -> None:
    _check_identity(MANIFEST_NAME, manifest, {"benchmark": args.benchmark, "backbone": args.backbone, "panel_sha256": panel_sha256})
    payload = manifest.get("scientific_fingerprint_payload")
    if not isinstance(payload, dict) or canonical_sha256(payload) != manifest.get("scientific_fingerprint"):
        raise ValueError(f"{MANIFEST_NAME}: the recorded fingerprint payload does not reproduce its fingerprint; {_LEGACY_HINT}")
    for key in ("code_revision", "execution_metadata"):
        if not isinstance(manifest.get(key), dict):
            raise ValueError(f"{MANIFEST_NAME}: {key!r} is missing")


def _validate_emi_zeroshot(document: dict[str, Any], args: argparse.Namespace, panel_sha256: str) -> None:
    _check_identity(EMI_ZEROSHOT_NAME, document, {"benchmark": "emibetuzumab", "backbone": args.backbone, "panel_sha256": panel_sha256})
    zeroshot = _require_mapping(EMI_ZEROSHOT_NAME, document, "zeroshot")
    _require_mapping(EMI_ZEROSHOT_NAME, zeroshot, "closed_panel")
    _require_mapping(EMI_ZEROSHOT_NAME, zeroshot, "open_space")
    _check_execution(EMI_ZEROSHOT_NAME, document.get("execution_metadata"))


def _validate_unit(
    document: dict[str, Any], *, args: argparse.Namespace, panel_sha256: str, groups: list[str], k: int, seed: int
) -> None:
    owner = _unit_filename(args.benchmark, k, seed)
    _check_identity(
        owner, document,
        {"benchmark": args.benchmark, "backbone": args.backbone, "k": k, "seed": seed, "panel_sha256": panel_sha256,
         "requested_groups": groups},
    )
    completed = document.get("completed_groups")
    if not isinstance(completed, list) or not completed or completed != [g for g in groups if g in completed]:
        raise ValueError(f"{owner}: 'completed_groups' must be a non-empty, canonically ordered subset of {groups}")
    if document.get("complete") != (completed == groups):
        raise ValueError(f"{owner}: 'complete' contradicts 'completed_groups'")
    executions = document.get("execution_metadata")
    if not isinstance(executions, dict) or sorted(executions) != sorted(completed):
        raise ValueError(f"{owner}: 'execution_metadata' must describe exactly the completed groups")
    for group in completed:
        _check_execution(f"{owner}: group {group!r}", executions[group])
    methods = document.get("methods")
    expected_methods = {name for group in completed for name in group_method_names(group, args.methods)}
    if not isinstance(methods, dict) or set(methods) != expected_methods:
        raise ValueError(f"{owner}: 'methods' must hold exactly {sorted(expected_methods)}")
    for name in sorted(expected_methods):
        _check_method(owner, args.benchmark, name, methods[name])
    _require_mapping(owner, document, "probe_meta")
    if _require_number(owner, document, "elapsed_seconds") != unit_elapsed_seconds(executions):
        raise ValueError(f"{owner}: 'elapsed_seconds' does not equal the sum of its groups' recorded times")


def inspect_output_dir(
    args: argparse.Namespace, *, out_dir: Path, fingerprint: str, panel_sha256: str, groups: list[str], resume: bool
) -> tuple[dict[str, Any] | None, dict[str, Any] | None, dict[tuple[int, int], dict[str, Any]]]:
    """Validate what is committed under `out_dir` against THIS run. Read-only. Returns `(manifest, emi_zeroshot, savepoints)`.

    Without `--resume` any committed file is an error (committed work is never clobbered). With `--resume` every committed file must be
    strict JSON, sealed, bound to this fingerprint, shaped as expected and part of this run's matrix; anything else is refused.
    """
    if out_dir.exists() and not out_dir.is_dir():
        raise ValueError(f"--output-dir {out_dir.name!r} exists and is not a directory")
    present = []
    if out_dir.is_dir():
        present = sorted(
            (path for path in out_dir.iterdir() if path.is_file() and (path.name in _RUN_FILES or _SAVEPOINT_NAME.match(path.name))),
            key=lambda path: path.name,
        )
    if not present:
        return None, None, {}
    if not resume:
        listed = ", ".join(path.name for path in present[:5]) + (" ..." if len(present) > 5 else "")
        raise ValueError(
            f"--output-dir already holds committed Stage A2 work ({listed}); pass --resume to continue it or use a fresh "
            "--output-dir (committed work is never overwritten and unbound files are never accepted)"
        )
    names = {path.name for path in present}
    if MANIFEST_NAME not in names:
        raise ValueError(f"--output-dir holds Stage A2 files but no {MANIFEST_NAME}; {_LEGACY_HINT}")
    manifest = _read_bound_document(out_dir / MANIFEST_NAME, MANIFEST_SCHEMA, fingerprint)
    _validate_manifest(manifest, args, panel_sha256)

    emi_zeroshot = None
    if EMI_ZEROSHOT_NAME in names:
        if args.benchmark != "emibetuzumab":
            raise ValueError(f"{EMI_ZEROSHOT_NAME} does not belong to a {args.benchmark} run; {_LEGACY_HINT}")
        emi_zeroshot = _read_bound_document(out_dir / EMI_ZEROSHOT_NAME, EMI_ZEROSHOT_SCHEMA, fingerprint)
        _validate_emi_zeroshot(emi_zeroshot, args, panel_sha256)

    matrix = {(k, seed) for k in args.budgets for seed in args.seeds}
    savepoints: dict[tuple[int, int], dict[str, Any]] = {}
    for path in present:
        match = _SAVEPOINT_NAME.match(path.name)
        if match is None:
            continue
        prefix, k, seed = match.group(1), int(match.group(2)), int(match.group(3))
        if prefix != _UNIT_PREFIX[args.benchmark] or (k, seed) not in matrix or path.name != _unit_filename(args.benchmark, k, seed):
            raise ValueError(
                f"{path.name} is not part of this run's matrix ({args.benchmark}, budgets {args.budgets}, seeds {args.seeds}); {_LEGACY_HINT}"
            )
        document = _read_bound_document(path, SAVEPOINT_SCHEMA, fingerprint)
        _validate_unit(document, args=args, panel_sha256=panel_sha256, groups=groups, k=k, seed=seed)
        savepoints[(k, seed)] = document

    if SUMMARY_NAME in names:  # a valid summary is simply rebuilt; an unbound or corrupt one marks a legacy directory
        _read_bound_document(out_dir / SUMMARY_NAME, SUMMARY_SCHEMA, fingerprint)
    return manifest, emi_zeroshot, savepoints


def prepare_run(args: argparse.Namespace) -> RunPlan:
    """All pre-model validation, read-only: arguments, panel, fingerprint, and the committed contents of `--output-dir`.

    Nothing here loads a model, touches CUDA or writes a file, so a refusal costs nothing and a preflight can call it freely.
    """
    normalize_args(args)
    if args.benchmark == "emibetuzumab":
        if not args.emi_panel_json:
            raise ValueError("--emi-panel-json is required for --benchmark emibetuzumab")
        data = load_emibetuzumab_panel(Path(args.emi_panel_json))
        capacity = len(data["train_seqs"])
    else:
        if not args.ym0693_parquet:
            raise ValueError("--ym0693-parquet is required for --benchmark ym0693")
        data = load_ym0693_panel(Path(args.ym0693_parquet))
        capacity = YM0693_TRAIN_POOL
    if max(args.budgets) > capacity:
        raise ValueError(f"budget {max(args.budgets)} exceeds the {capacity} training rows available for {args.benchmark}")
    payload = build_fingerprint_payload(args, data["panel_sha256"])
    fingerprint = canonical_sha256(payload)
    groups = requested_groups(args.benchmark, args.methods)
    out_dir = Path(args.output_dir)
    manifest, emi_zeroshot, savepoints = inspect_output_dir(
        args, out_dir=out_dir, fingerprint=fingerprint, panel_sha256=data["panel_sha256"], groups=groups, resume=bool(getattr(args, "resume", False))
    )
    return RunPlan(
        args=args, out_dir=out_dir, data=data, panel_sha256=data["panel_sha256"], fingerprint=fingerprint,
        fingerprint_payload=payload, requested_groups=groups, manifest=manifest, emi_zeroshot=emi_zeroshot, savepoints=savepoints,
    )


def pending_work(plan: RunPlan) -> dict[str, Any]:
    """What is still to compute: `units` maps each incomplete `(k, seed)` to its missing groups (budgets x seeds order);
    `zeroshot` is True while the global Emibetuzumab baseline is missing."""
    units: dict[tuple[int, int], list[str]] = {}
    for k in plan.args.budgets:
        for seed in plan.args.seeds:
            saved = plan.savepoints.get((k, seed))
            done = set(saved["completed_groups"]) if saved else set()
            missing = [group for group in plan.requested_groups if group not in done]
            if missing:
                units[(k, seed)] = missing
    return {"units": units, "zeroshot": plan.args.benchmark == "emibetuzumab" and plan.emi_zeroshot is None}


def _write_sealed(path: Path, body: dict[str, Any]) -> dict[str, Any]:
    """Normalise through strict JSON (tuples to lists, numpy floats to floats), seal, and publish atomically.

    Returns the sealed document exactly as a later reader will see it, so an in-memory copy and a reloaded copy never differ.
    """
    normalized = strict_json_loads(json.dumps(body, allow_nan=False, sort_keys=True))
    sealed = seal_document(normalized)
    atomic_json(path, sealed)
    return sealed


def write_manifest(plan: RunPlan) -> None:
    """Create `run_manifest.json` once (a resumed run never rewrites it, so the first session's metadata is never relabelled)."""
    plan.manifest = _write_sealed(
        plan.out_dir / MANIFEST_NAME,
        {
            "schema": MANIFEST_SCHEMA,
            "scientific_fingerprint": plan.fingerprint,
            "scientific_fingerprint_payload": plan.fingerprint_payload,
            "benchmark": plan.args.benchmark,
            "backbone": plan.args.backbone,
            "panel_sha256": plan.panel_sha256,
            "code_revision": code_revision(),
            "created_utc": utc_now(),
            "execution_metadata": hardware_metadata(plan.args.device),
        },
    )


def commit_emi_zeroshot(plan: RunPlan, zeroshot: dict[str, Any], *, started_utc: str, seconds: float) -> None:
    plan.emi_zeroshot = _write_sealed(
        plan.out_dir / EMI_ZEROSHOT_NAME,
        {
            "schema": EMI_ZEROSHOT_SCHEMA,
            "scientific_fingerprint": plan.fingerprint,
            "benchmark": plan.args.benchmark,
            "backbone": plan.args.backbone,
            "panel_sha256": plan.panel_sha256,
            "zeroshot": zeroshot,
            "execution_metadata": execution_block(plan.args, started_utc=started_utc, group_seconds=seconds, setup_seconds=0.0),
        },
    )
    release_cuda_memory()


def check_probe_consistency(plan: RunPlan, k: int, seed: int, probe_meta: dict[str, Any]) -> None:
    """A resumed unit refits its probe (the scorer is not serialisable). The discrete selections (`best_C`, ridge alphas) must match
    what the unit's first session recorded; otherwise groups of one unit would be steered by different probes."""
    saved = plan.savepoints.get((k, seed))
    if saved is None:
        return
    for key in _PROBE_SELECTION_KEYS:
        if key in saved["probe_meta"] and saved["probe_meta"][key] != probe_meta.get(key):
            raise RuntimeError(
                f"k={k} seed={seed}: the refitted probe selected {key}={probe_meta.get(key)!r} but the committed unit recorded "
                f"{saved['probe_meta'][key]!r}; refusing to mix groups steered by different probes (use a fresh --output-dir)"
            )


def commit_group(
    plan: RunPlan, k: int, seed: int, group: str, produced: dict[str, Any], probe_meta: dict[str, Any], clock: GroupClock
) -> None:
    """Atomically add one finished method group to the `(k, seed)` savepoint.

    `produced` is the session's `methods` dict; exactly the methods this group yields are taken from it, so a group whose code path
    forgot one fails loudly here instead of committing a hole. A reused unit keeps its original `probe_meta` and group metadata.
    """
    args = plan.args
    names = group_method_names(group, args.methods)
    missing = [name for name in names if name not in produced]
    if missing:
        raise RuntimeError(f"group {group!r} did not produce {missing}")
    timing = clock.lap()
    execution = execution_block(
        args, started_utc=timing["started_utc"], group_seconds=timing["group_seconds"], setup_seconds=timing["setup_seconds"]
    )
    saved = plan.savepoints.get((k, seed))
    if saved is None:
        unit: dict[str, Any] = {
            "schema": SAVEPOINT_SCHEMA,
            "scientific_fingerprint": plan.fingerprint,
            "benchmark": args.benchmark,
            "backbone": args.backbone,
            "k": k,
            "seed": seed,
            "panel_sha256": plan.panel_sha256,
            "requested_groups": list(plan.requested_groups),
            "probe_meta": probe_meta,
            "methods": {},
            "execution_metadata": {},
        }
    else:
        unit = copy.deepcopy({key: value for key, value in saved.items() if key != "sha256"})
    unit["methods"].update({name: produced[name] for name in names})
    unit["execution_metadata"][group] = execution
    unit["completed_groups"] = [g for g in plan.requested_groups if g in unit["execution_metadata"]]
    unit["complete"] = unit["completed_groups"] == unit["requested_groups"]
    unit["elapsed_seconds"] = unit_elapsed_seconds(unit["execution_metadata"])
    plan.savepoints[(k, seed)] = _write_sealed(plan.out_dir / _unit_filename(args.benchmark, k, seed), unit)
    clock.restart()
    release_cuda_memory()  # between method groups, never inside a training step


def build_summary(plan: RunPlan, *, session_elapsed_seconds: float) -> dict[str, Any]:
    """`summary.json` rebuilt purely from the validated savepoints, in stable order (budgets, seeds, canonical methods).

    Per-unit execution metadata is carried over verbatim, so a unit reused on another GPU keeps the hardware it really ran on.
    `elapsed_seconds` is the compute recorded by the completed units; `session_elapsed_seconds` is only this process's wall clock.

    `generated_utc` is DERIVED, not read from the clock: it is the latest `completed_utc` among the committed unit and zero-shot
    execution blocks, so rebuilding the summary from the same savepoints yields the same document (and the same seal) whenever the
    only thing that differs is `session_elapsed_seconds`.
    """
    args = plan.args
    runs_by_budget: dict[str, Any] = {}
    environments: set[str] = set()
    completed_utcs: list[str] = []
    compute_seconds = 0.0
    zeroshot_block = None
    if args.benchmark == "emibetuzumab":
        if plan.emi_zeroshot is None:
            raise RuntimeError("cannot summarise: the Emibetuzumab zero-shot baseline is not complete")
        zeroshot_block = plan.emi_zeroshot
        compute_seconds += float(zeroshot_block["execution_metadata"]["elapsed_seconds"])
        environments.add(_environment_key(zeroshot_block["execution_metadata"]))
        completed_utcs.append(zeroshot_block["execution_metadata"]["completed_utc"])
    for k in args.budgets:
        runs_by_budget[str(k)] = {}
        for seed in args.seeds:
            unit = plan.savepoints.get((k, seed))
            if unit is None:
                if plan.requested_groups:
                    raise RuntimeError(f"cannot summarise: k={k} seed={seed} has no committed savepoint")
                continue
            if not unit["complete"]:
                raise RuntimeError(f"cannot summarise: k={k} seed={seed} is incomplete ({unit['completed_groups']} of {unit['requested_groups']})")
            runs_by_budget[str(k)][str(seed)] = {
                "probe_meta": unit["probe_meta"],
                "methods": {name: unit["methods"][name] for name in ALL_METHODS if name in unit["methods"]},
                "elapsed_seconds": unit["elapsed_seconds"],
                "execution_metadata": {
                    group: unit["execution_metadata"][group] for group in GROUP_ORDER if group in unit["execution_metadata"]
                },
            }
            compute_seconds += float(unit["elapsed_seconds"])
            environments.update(_environment_key(block) for block in unit["execution_metadata"].values())
            completed_utcs.extend(block["completed_utc"] for block in unit["execution_metadata"].values())

    result: dict[str, Any] = {"benchmark": args.benchmark, "panel_sha256": plan.panel_sha256}
    if zeroshot_block is not None:
        result["zeroshot"] = zeroshot_block["zeroshot"]
    result["runs_by_budget"] = runs_by_budget

    listed = [json.loads(key) for key in sorted(environments)]
    only = listed[0] if len(listed) == 1 else {key: "mixed" for key in _ENVIRONMENT_KEYS}
    if completed_utcs:
        generated_utc = max(completed_utcs, key=datetime.datetime.fromisoformat)  # validated tz-aware by _check_execution
    else:  # nothing was computed at all: fall back to the manifest's creation time, and only then to the clock
        generated_utc = (plan.manifest or {}).get("created_utc") or utc_now()
    summary: dict[str, Any] = {
        "schema": SUMMARY_SCHEMA,
        "scientific_fingerprint": plan.fingerprint,
        "generated_utc": generated_utc,
        "elapsed_seconds": round(compute_seconds, 2),
        "session_elapsed_seconds": round(float(session_elapsed_seconds), 2),
        "code_revision": (plan.manifest or {}).get("code_revision") or code_revision(),
        "hardware": {**only, "environments": listed},
        "config": {**{key: copy.deepcopy(plan.fingerprint_payload[key]) for key in _CONFIG_KEYS}, "scientific_fingerprint": plan.fingerprint},
        "result": result,
    }
    if zeroshot_block is not None:
        summary["zeroshot_execution_metadata"] = zeroshot_block["execution_metadata"]
    return summary


#: What identifies an execution environment in `summary.json`: the same fields `hardware_metadata` records and `_check_execution` requires.
_ENVIRONMENT_KEYS = ("device", "gpu_name", "gpu_tier", "total_memory_bytes", "torch_version")


def _environment_key(execution: dict[str, Any]) -> str:
    return json.dumps({key: execution[key] for key in _ENVIRONMENT_KEYS}, sort_keys=True)


def write_summary(plan: RunPlan, *, session_elapsed_seconds: float) -> dict[str, Any]:
    sealed = _write_sealed(plan.out_dir / SUMMARY_NAME, build_summary(plan, session_elapsed_seconds=session_elapsed_seconds))
    print(
        f"Wrote Stage A2 summary to {plan.out_dir / SUMMARY_NAME} "
        f"({sealed['elapsed_seconds']}s of recorded compute, {sealed['session_elapsed_seconds']}s this session)",
        flush=True,
    )
    return sealed


# ------------------------------------------------------------------------------------------------
# Emibetuzumab & YM_0693 Stage A2 execution (one method group at a time, committed atomically)
# ------------------------------------------------------------------------------------------------


def run_emibetuzumab(plan: RunPlan, pending: dict[str, Any], policy, ref_policy, reset_state) -> None:
    args, data = plan.args, plan.data
    template = data["template"]
    test_seqs = data["test_seqs"]
    mode = args.objective_mode
    sample_steps = args.dplm_sample_steps if isinstance(policy, DPLMPolicy) else None
    temps = [float(t) for t in args.temperatures]

    # Reference closed-panel scores & reference open-space samples (computed ONCE per session; every unit needs them)
    t_reference = time.perf_counter()
    reference_started_utc = utc_now()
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

    # Zero-shot baseline (independent of k/seed): committed once as its own document, never recomputed over a verified one
    if pending["zeroshot"]:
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
        commit_emi_zeroshot(
            plan,
            {
                "closed_panel": compact_closed_panel(zeroshot_closed, is_two_request=False),
                "open_space": compact_open_space(zeroshot_open),
            },
            started_utc=reference_started_utc,
            seconds=time.perf_counter() - t_reference,
        )

    for k in args.budgets:
        for seed in args.seeds:
            groups = pending["units"].get((k, seed))
            if not groups:
                continue  # fully committed in an earlier session: reused as-is
            clock = GroupClock()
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

            check_probe_consistency(plan, k, seed, probe_meta)
            seed_out: dict[str, Any] = {"probe_meta": probe_meta, "methods": {}}
            clock.setup_done()

            # 1. Inference-time SIR on frozen ref_policy
            if "sir" in groups:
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
                commit_group(plan, k, seed, "sir", seed_out["methods"], probe_meta, clock)

            # 2. Weight-space methods: dpo, dpo_fkl (+ dpo_fkl_sir), rwr_fkl, dpo_fkl_shuffled
            trained_specs = [
                ("dpo", "dpo", pairs, None, 0.0),
                ("dpo_fkl", "dpo_fkl", pairs, None, args.fkl_weight),
                ("rwr_fkl", "rwr_fkl", None, rewards, args.fkl_weight),
                ("dpo_fkl_shuffled", "dpo_fkl", shuf_pairs, None, args.fkl_weight),
            ]
            for label, method_name, use_pairs, use_rewards, use_fkl in trained_specs:
                if label not in groups:  # not requested, or already committed by an earlier session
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
                # One atomic savepoint update: `dpo_fkl` and `dpo_fkl_sir` (when requested) commit together
                commit_group(plan, k, seed, label, seed_out["methods"], probe_meta, clock)

            print(
                f"[Emibetuzumab | {args.backbone} | k={k} | seed={seed}] done in {round(time.perf_counter() - t_seed, 2)}s",
                flush=True,
            )
            release_cuda_memory()


def run_ym0693(plan: RunPlan, pending: dict[str, Any], policy, ref_policy, reset_state) -> None:
    args, data = plan.args, plan.data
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

    for k in args.budgets:
        for seed in args.seeds:
            groups = pending["units"].get((k, seed))
            if not groups:
                continue  # fully committed in an earlier session: reused as-is
            clock = GroupClock()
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

            check_probe_consistency(plan, k, seed, probe_meta)
            seed_out: dict[str, Any] = {"probe_meta": probe_meta, "methods": {}}
            clock.setup_done()

            # Zero-shot (request-blind control on this exact split)
            if "zeroshot" in groups:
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
                commit_group(plan, k, seed, "zeroshot", seed_out["methods"], probe_meta, clock)

            # SIR on frozen ref_policy (Request A and Request B separately)
            if "sir" in groups:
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
                commit_group(plan, k, seed, "sir", seed_out["methods"], probe_meta, clock)

            # Weight-space methods (train Policy A and Policy B separately from same ref_policy!)
            trained_specs = [
                ("dpo", "dpo", pairs_a, pairs_b, None, None, 0.0),
                ("dpo_fkl", "dpo_fkl", pairs_a, pairs_b, None, None, args.fkl_weight),
                ("rwr_fkl", "rwr_fkl", None, None, rew_a, rew_b, args.fkl_weight),
                ("dpo_fkl_shuffled", "dpo_fkl", shuf_pairs_a, shuf_pairs_b, None, None, args.fkl_weight),
            ]
            for label, method_name, p_a, p_b, r_a, r_b, use_fkl in trained_specs:
                if label not in groups:  # not requested, or already committed by an earlier session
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
                # Committed only after BOTH requests, the combined closed panel and the request divergence are complete;
                # `dpo_fkl` and `dpo_fkl_sir` (when requested) land together in ONE atomic savepoint update.
                commit_group(plan, k, seed, label, seed_out["methods"], probe_meta, clock)

            print(
                f"[YM_0693 | {args.backbone} | k={k} | seed={seed}] done in {round(time.perf_counter() - t_seed, 2)}s",
                flush=True,
            )
            release_cuda_memory()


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
    run.add_argument(
        "--resume",
        action="store_true",
        help="continue a directory this exact scientific configuration already committed to (every file is verified; "
        "without it a directory holding committed work is refused)",
    )
    return p


def execute_run(args: argparse.Namespace) -> int:
    """Validate everything (no model yet), then compute only what `--output-dir` does not already hold, then write `summary.json`."""
    t_start = time.perf_counter()
    plan = prepare_run(args)
    pending = pending_work(plan)
    if not pending["units"] and not pending["zeroshot"]:
        print("Every requested Stage A2 unit is already committed and verified; rebuilding summary.json without loading a model.", flush=True)
        write_summary(plan, session_elapsed_seconds=time.perf_counter() - t_start)
        return 0

    plan.out_dir.mkdir(parents=True, exist_ok=True)
    policy = ref_policy = reset_state = None
    try:
        policy, ref_policy, reset_state = load_trainable_policy(
            args.backbone,
            Path(args.weights_dir),
            device=args.device,
            lora_rank=args.dplm_lora_rank,
            score_batch_size=args.eval_batch_size,
            pins_path=Path(args.pins_path),
        )
        if plan.manifest is None:
            write_manifest(plan)
        if args.benchmark == "emibetuzumab":
            run_emibetuzumab(plan, pending, policy, ref_policy, reset_state)
        else:
            run_ym0693(plan, pending, policy, ref_policy, reset_state)
    finally:
        policy = ref_policy = reset_state = None
        release_cuda_memory()

    write_summary(plan, session_elapsed_seconds=time.perf_counter() - t_start)
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "export-emi-panel":
        out = build_emibetuzumab_panel_json(
            split_manifest_csv=Path(args.split_manifest_csv),
            emi_binding_csv=Path(args.emi_binding_csv),
            iso_binding_csv=Path(args.iso_binding_csv),
            binding_xlsx=Path(args.binding_xlsx),
            output_json=Path(args.output_json),
        )
        print(f"Exported portable Emibetuzumab panel JSON to {out} ({out.stat().st_size} bytes)")
        return 0
    return execute_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
