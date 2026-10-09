"""Lab dataset loader, gating, deduplication, and leakage-free splitting.

Loads verified lab traffic runs (from data/lab_v2), enforces the bidirectional
flow gate, performs exact deduplication, applies round-robin signature capping,
and splits by run ID into run-disjoint train and holdout partitions.
"""
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import BASE_DIR, CLASS_ORDER, FEATURE_ORDER

DEFAULT_LAB_DIR = os.path.join(BASE_DIR, "data", "lab_v2")
if not os.path.exists(DEFAULT_LAB_DIR) and os.path.exists(os.path.join(BASE_DIR, "data", "lab")):
    DEFAULT_LAB_DIR = os.path.join(BASE_DIR, "data", "lab")

# Flow gate parameters
GATE_MIN_FWD = 1
GATE_MIN_BWD = 1

DURATION_EDGES_US = (1e3, 1e4, 1e5, 1e6)
BYTE_EDGES = (64, 256, 1024, 4096)
PKT_CAP = 8


def _bucket(value, edges):
    if not value or value <= 0:
        return 0
    for i, e in enumerate(edges):
        if value <= e:
            return i + 1
    return len(edges) + 1


def flow_signature(label, proto, feats):
    """Coarse grouping key to group repetitive probes while preserving flow types."""
    return (
        label,
        int(proto),
        int(feats.get("SYN Flag Count", 0) > 0),
        int(feats.get("ACK Flag Count", 0) > 0),
        int(feats.get("RST Flag Count", 0) > 0),
        int(feats.get("FIN Flag Count", 0) > 0),
        int(feats.get("PSH Flag Count", 0) > 0),
        int(feats.get("URG Flag Count", 0) > 0),
        min(int(feats.get("Total Fwd Packets", 0)), PKT_CAP),
        min(int(feats.get("Total Backward Packets", 0)), PKT_CAP),
        _bucket(feats.get("Flow Duration", 0), DURATION_EDGES_US),
        _bucket(feats.get("Total Length of Fwd Packets", 0), BYTE_EDGES),
        _bucket(feats.get("Total Length of Bwd Packets", 0), BYTE_EDGES),
    )


def load_raw_lab_records(lab_dir=None):
    """Load raw JSONL flow records from lab directory."""
    if lab_dir is None:
        lab_dir = DEFAULT_LAB_DIR

    raw_glob = os.path.join(lab_dir, "raw", "*", "*.jsonl")
    files = sorted(glob.glob(raw_glob))
    if not files:
        raise FileNotFoundError(f"No lab JSONL files found under {raw_glob}")

    rows = []
    for path in files:
        rel = os.path.relpath(path, BASE_DIR).replace("\\", "/")
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                line = line.strip()
                if not line:
                    continue
                rec = json.loads(line)
                rec["_file"] = rel
                rec["_line"] = lineno
                rows.append(rec)

    # Build DataFrame and feature matrix
    feature_matrix = np.empty((len(rows), len(FEATURE_ORDER)), dtype=np.float32)
    feature_keys = []
    for i, r in enumerate(rows):
        f = r["features"]
        vals = [float(f[n]) for n in FEATURE_ORDER]
        arr = np.asarray(vals, dtype=np.float32)
        feature_matrix[i] = arr
        feature_keys.append(tuple(round(float(v), 6) for v in arr))

    df = pd.DataFrame({
        "run_id": [r.get("run_id") for r in rows],
        "scenario": [r.get("scenario") for r in rows],
        "label": [r.get("label") for r in rows],
        "proto": [r.get("proto", 6) for r in rows],
        "n_fwd": [r.get("n_fwd", 1) for r in rows],
        "n_bwd": [r.get("n_bwd", 1) for r in rows],
        "file": [r["_file"] for r in rows],
    })
    return df, feature_matrix, feature_keys, rows


def round_robin_cap(df, cap=200):
    """Cap each signature, sampling round-robin across runs."""
    df = df.copy()
    kept_idx = []
    for sig, grp in df.groupby("_signature", sort=True):
        if len(grp) <= cap:
            kept_idx.extend(grp.index.tolist())
            continue
        by_run = [g.index.tolist() for _r, g in grp.groupby("run_id", sort=True)]
        picked = []
        round_no = 0
        while len(picked) < cap and any(round_no < len(b) for b in by_run):
            for b in by_run:
                if round_no < len(b) and len(picked) < cap:
                    picked.append(b[round_no])
            round_no += 1
        kept_idx.extend(picked)
    return df.loc[sorted(kept_idx)].copy()


def load_lab_splits(lab_dir=None, cap=200, holdout_frac=0.20):
    """Load lab dataset with gating, deduplication, capping, and run-disjoint split.

    Returns:
        (train_dict, holdout_dict) where each dict has:
          'X': np.ndarray (float32, N x 69)
          'y': np.ndarray (int64, encoded per CLASS_ORDER)
          'runs': list of run_ids
          'df': pd.DataFrame with metadata
    """
    df, X_raw, feature_keys, rows = load_raw_lab_records(lab_dir)

    # 1. Bidirectional gate
    gate = (df["n_fwd"] >= GATE_MIN_FWD) & (df["n_bwd"] >= GATE_MIN_BWD)
    gate_mask = gate.to_numpy()

    # 2. Exact deduplication
    seen = {}
    keep_dedup = np.zeros(len(feature_keys), dtype=bool)
    labels = df["label"].tolist()
    for i, key in enumerate(feature_keys):
        if not gate_mask[i]:
            continue
        if key in seen:
            continue
        seen[key] = i
        keep_dedup[i] = True

    # 3. Signature computation
    df["_signature"] = [
        flow_signature(df["label"][i], df["proto"][i], dict(zip(FEATURE_ORDER, X_raw[i])))
        for i in range(len(df))
    ]

    dedup_df = df[keep_dedup].copy()

    # 4. Signature capping
    capped_df = round_robin_cap(dedup_df, cap=cap)

    # 5. Deterministic, stratified run-disjoint split
    runs_by_label = {}
    for run_id, grp in capped_df.groupby("run_id"):
        primary_label = grp["label"].mode().iloc[0]
        runs_by_label.setdefault(primary_label, []).append(run_id)

    holdout_runs = set()
    for lab, rs in sorted(runs_by_label.items()):
        rs = sorted(rs)
        n = max(1, int(round(len(rs) * holdout_frac)))
        holdout_runs.update(rs[-n:])

    train_runs = sorted(r for r in capped_df["run_id"].unique() if r not in holdout_runs)
    holdout_runs = sorted(holdout_runs)

    tr_mask = capped_df["run_id"].isin(train_runs)
    ho_mask = capped_df["run_id"].isin(holdout_runs)

    tr_df = capped_df[tr_mask].copy()
    ho_df = capped_df[ho_mask].copy()

    tr_indices = tr_df.index.to_numpy()
    ho_indices = ho_df.index.to_numpy()

    X_tr = X_raw[tr_indices]
    y_tr = np.array([CLASS_ORDER.index(lbl) for lbl in tr_df["label"]], dtype=np.int64)

    X_ho = X_raw[ho_indices]
    y_ho = np.array([CLASS_ORDER.index(lbl) for lbl in ho_df["label"]], dtype=np.int64)

    # Verification: check for run overlap and feature vector leakage
    assert len(set(train_runs) & set(holdout_runs)) == 0, "Leakage: overlapping run IDs!"

    keys_tr = {tuple(round(float(v), 6) for v in row) for row in X_tr}
    keys_ho = {tuple(round(float(v), 6) for v in row) for row in X_ho}
    shared_vectors = keys_tr & keys_ho
    assert len(shared_vectors) == 0, f"Leakage: {len(shared_vectors)} shared feature vectors!"

    train_dict = {
        "X": X_tr,
        "y": y_tr,
        "runs": train_runs,
        "df": tr_df,
    }
    holdout_dict = {
        "X": X_ho,
        "y": y_ho,
        "runs": holdout_runs,
        "df": ho_df,
    }
    return train_dict, holdout_dict
