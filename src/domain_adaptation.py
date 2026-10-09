"""Stage 14 - Domain adaptation & lab-aware retraining.

Trains a unified balanced HistGradientBoosting detector on the combined
CIC-IDS2017 training sample (300k rows) and verified lab traffic (data/lab_v2),
enabling live detection of real on-wire TCP scans while preserving full
multiclass detection capability across all CIC attack classes.
"""
import argparse
import json
import os
import sys
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from joblib import dump

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from sklearn.ensemble import HistGradientBoostingClassifier

from src.config import (CLASS_ORDER, FEATURE_ORDER, METRICS_DIR, MODELS_DIR,
                        MODEL_SAMPLE_SIZE, PLOTS_DIR, RANDOM_STATE)
from src.common import load_test, load_train, rare_aware_sample
from src.evaluation import (compute_metrics, plot_confusion_matrix,
                            print_table, save_experiment_metrics)
from src.lab_dataset import load_lab_splits

DEFAULT_LAB_WEIGHT = 5.0


def train_adapted_model(lab_dir=None, lab_weight=DEFAULT_LAB_WEIGHT,
                        evaluate_full_cic=True):
    """Train adapted HGB detector on CIC sample + Lab train split."""
    t0 = time.time()
    print("=" * 70)
    print("  NIDAI — Domain Adaptation & Lab Retraining")
    print("=" * 70)

    # 1. Load lab splits
    print("[*] Loading verified lab dataset...")
    tr_lab, ho_lab = load_lab_splits(lab_dir=lab_dir)
    X_lab_tr, y_lab_tr = tr_lab["X"], tr_lab["y"]
    X_lab_ho, y_lab_ho = ho_lab["X"], ho_lab["y"]
    print(f"    Lab train rows:   {len(X_lab_tr)} (runs: {len(tr_lab['runs'])})")
    print(f"    Lab holdout rows: {len(X_lab_ho)} (runs: {len(ho_lab['runs'])})")

    # 2. Load CIC-IDS2017 training sample
    print("[*] Loading CIC-IDS2017 training set and sampling 300k...")
    X_cic_full, y_cic_full, _ = load_train()
    idx = rare_aware_sample(
        pd.DataFrame(y_cic_full).assign(LabelGroup=y_cic_full),
        MODEL_SAMPLE_SIZE,
    ).index.to_numpy()
    X_cic = X_cic_full[idx]
    y_cic = y_cic_full[idx]
    del X_cic_full, y_cic_full
    print(f"    CIC train sample: {len(X_cic)} rows")

    # 3. Combine training data with sample weights
    X_train = np.vstack([X_cic, X_lab_tr])
    y_train = np.concatenate([y_cic, y_lab_tr])

    weights = np.ones(len(y_train), dtype=np.float32)
    weights[len(X_cic):] = float(lab_weight)

    print(f"[*] Total training rows: {len(X_train)} (Lab weight multiplier: {lab_weight:.1f}x)")

    # 4. Train balanced HistGradientBoostingClassifier
    print("[*] Training balanced HistGradientBoostingClassifier...")
    clf = HistGradientBoostingClassifier(
        max_iter=200,
        learning_rate=0.1,
        max_leaf_nodes=31,
        min_samples_leaf=20,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )
    t_fit_start = time.time()
    clf.fit(X_train, y_train, sample_weight=weights)
    print(f"[+] Fitting completed in {time.time() - t_fit_start:.1f}s")

    # 5. Evaluate on Lab Holdout Set
    print("\n" + "=" * 70)
    print("  EVALUATION 1: RUN-DISJOINT LAB HOLDOUT (257 flows)")
    print("=" * 70)
    preds_lab_ho = clf.predict(X_lab_ho)
    lab_metrics = compute_metrics(y_lab_ho, preds_lab_ho)
    print_table(lab_metrics)

    ps_code = CLASS_ORDER.index("PortScan")
    bg_code = CLASS_ORDER.index("BENIGN")
    ps_rec = lab_metrics["per_class"][ps_code]["recall"]
    bg_rec = lab_metrics["per_class"][bg_code]["recall"]
    bg_fpr = lab_metrics["per_class"][bg_code]["fpr"]

    print(f"  [+] Lab PortScan Recall:     {ps_rec * 100:.1f}%")
    print(f"  [+] Lab Benign Recall:       {bg_rec * 100:.1f}%")
    print(f"  [+] Lab Benign False Alarm:  {bg_fpr * 100:.2f}%")

    # 6. Evaluate on Full CIC-IDS2017 Test Set
    cic_metrics = None
    if evaluate_full_cic:
        print("\n" + "=" * 70)
        print("  EVALUATION 2: FULL HELD-OUT CIC-IDS2017 TEST SET (514,853 flows)")
        print("=" * 70)
        X_te, y_te, _ = load_test()
        preds_cic = clf.predict(X_te)
        cic_metrics = compute_metrics(y_te, preds_cic)
        print_table(cic_metrics)

    # 7. Save model artifact
    os.makedirs(MODELS_DIR, exist_ok=True)
    out_model_path = os.path.join(MODELS_DIR, "adapted_hgbt.joblib")
    dump(clf, out_model_path)
    print(f"\n[+] Saved adapted model to: {out_model_path}")

    # 8. Save metrics and plots
    os.makedirs(METRICS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    metrics_record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": "HistGradientBoostingClassifier(class_weight='balanced')",
        "training": {
            "cic_sample_rows": int(len(X_cic)),
            "lab_train_rows": int(len(X_lab_tr)),
            "lab_weight_multiplier": float(lab_weight),
            "total_rows": int(len(X_train)),
        },
        "lab_holdout_evaluation": {
            "rows": int(len(X_lab_ho)),
            "portscan_recall": float(ps_rec),
            "benign_recall": float(bg_rec),
            "benign_fpr": float(bg_fpr),
            "metrics": lab_metrics,
        },
    }
    if cic_metrics:
        metrics_record["cic_test_evaluation"] = {
            "rows": int(len(y_te)),
            "accuracy": cic_metrics["accuracy"],
            "macro_f1": cic_metrics["macro"]["f1"],
            "weighted_f1": cic_metrics["weighted"]["f1"],
            "metrics": cic_metrics,
        }
        plot_confusion_matrix("adapted_hgbt_cic",
                              np.asarray(cic_metrics["confusion_matrix"]),
                              CLASS_ORDER)

    out_metrics_path = os.path.join(METRICS_DIR, "adapted_hgbt.json")
    with open(out_metrics_path, "w", encoding="utf-8") as fh:
        json.dump(metrics_record, fh, indent=2, default=str)
    print(f"[+] Saved evaluation metrics to: {out_metrics_path}")

    print(f"\n[+] Total adaptation pipeline finished in {time.time() - t0:.1f}s")
    return clf, metrics_record


def main():
    parser = argparse.ArgumentParser(description="NIDAI Domain Adaptation Retraining")
    parser.add_argument("--lab-dir", type=str, default=None,
                        help="Path to lab dataset directory (default: data/lab_v2)")
    parser.add_argument("--lab-weight", type=float, default=DEFAULT_LAB_WEIGHT,
                        help=f"Sample weight multiplier for lab records (default: {DEFAULT_LAB_WEIGHT})")
    parser.add_argument("--skip-cic-test", action="store_true",
                        help="Skip evaluation on the 514k-row CIC test set for speed")
    args = parser.parse_args()

    train_adapted_model(
        lab_dir=args.lab_dir,
        lab_weight=args.lab_weight,
        evaluate_full_cic=not args.skip_cic_test,
    )


if __name__ == "__main__":
    main()
