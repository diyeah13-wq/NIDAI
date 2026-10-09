# NIDAI — PROJECT RECOVERY & AUDIT REPORT

**Date:** October 9, 2026
**Repository Working Directory:** `C:\Users\Lenovo\Desktop\PBL\NIDAI`
**Current Git State:** Branch `master`, base commit `78f5c6f` (+ uncommitted Stage 14 work).

> **Correction notice.** The original version of this report was written at the
> start of the recovery session and stated that `src/lab_dataset.py`,
> `src/domain_adaptation.py` and `models/adapted_hgbt.joblib` were **ABSENT** and
> that Phase 2–6 work had not started. That was true at the time but is now
> **outdated**. The work below has since been completed and verified. This file
> has been rewritten to match the current code and test results.

---

## 1. Executive Summary

The NIDAI pipeline — real packet capture, bidirectional flow reconstruction,
69-feature CICFlowMeter-compatible extraction, multi-class classification and a
live SOC dashboard — is **operational and fully tested (66/66 tests pass)**.

The former **"all-BENIGN" live failure is resolved.** Real, authorized TCP
connect-scans of the isolated lab VM are now classified `PortScan` with
99.9–100% confidence, while concurrent benign HTTP traffic stays `BENIGN`.

**Root cause (confirmed):** CIC-IDS2017 PortScan rows carry a legacy
CICFlowMeter artifact — `SYN Flag Count = 0`, `RST Flag Count = 0`,
`PSH Flag Count = 1` in ~100% of rows — whereas real wire scans send SYN and
receive RST/ACK. A CIC-only tree model therefore routed every genuine probe into
a `BENIGN` leaf.

**Fix (Stage 14):** domain adaptation in `src/domain_adaptation.py` retrains a
balanced HistGradientBoosting detector on the CIC-IDS2017 sample plus verified,
run-disjoint real lab flows (collected only from the authorized host-only lab).

---

## 2. Model Artifacts

| Artifact Path | Architecture | Role |
|---|---|---|
| `models/adapted_hgbt.joblib` | Balanced HGB, CIC + lab-adapted | **Default live detection engine** |
| `models/rare_hgbt.joblib` | Balanced HGB (CIC-only) | Research baseline (0% live PortScan recall) |
| `models/random_forest.joblib` | Balanced RF | Fallback baseline |
| `models/rare_amp_rf.joblib` | Oversampled RF | Experimental baseline |
| `models/fusion/group_models.joblib` | 5 per-group RFs | 5-technique explanation layer |
| `models/fusion/stacked_fusion.joblib` | Stacked meta-RF | Experimental late-fusion |

Stage 14 code (previously reported absent; now present and tested):
`src/lab_dataset.py`, `src/domain_adaptation.py`, `tests/test_domain_adaptation.py`.

---

## 3. Root-Cause Analysis (retained)

| Feature | CIC PortScan (median) | Real Lab PortScan (median) | Cause |
|---|---|---|---|
| `SYN Flag Count` | 0.0 | 1.0 | CICFlowMeter jnetpcap flag artifact |
| `RST Flag Count` | 0.0 | 1.0 | Scans against closed ports elicit RST/ACK |
| `PSH Flag Count` | 1.0 | 0.0 | Artifact set PSH=1 on probe packets |
| `ACK Flag Count` | 0.0 | 1.0 | RST/ACK and completed handshakes |
| `Min Packet Length` | 0.0 | 20.0 | Header bytes omitted in CIC zero-payload rows |

Because the benchmark taught the trees that `SYN>0`, `RST>0`, `PSH==0` are
exclusively benign, real probes were called `BENIGN` at >99% confidence.

---

## 4. Verified Results

- **Real lab holdout (257 flows, run-disjoint):** PortScan recall 98.9%,
  benign recall 100%, benign false-alarm rate 1.08%.
- **CIC-IDS2017 test set (514,853 flows):** accuracy 0.9983, macro F1 0.8882,
  WebAttack recall 85.9%, Botnet recall 99.5%.
- **Live on-wire check:** 18/18 scan flows → `PortScan`; 6/6 benign HTTP flows →
  `BENIGN`.
- Metrics: `results/metrics/adapted_hgbt.json`.

---

## 5. Completion Checklist

- [x] **Phase 1 — Recovery & state audit** (baseline preserved).
- [x] **Phase 2 — Schema verification** (`flow_features.py` ↔ `config.py` ↔ models, 69 features).
- [x] **Phase 3 — Domain adaptation** (`src/lab_dataset.py`, `src/domain_adaptation.py`, `models/adapted_hgbt.joblib`).
- [x] **Phase 4 — Lab validation** (run-disjoint holdout; CIC performance preserved).
- [x] **Phase 5 — Live integration & usability** (`live_detection.py` and `dashboard/live.py` load the adapted model; live port scan confirmed).
- [x] **Phase 6 — Documentation** (`README.md`, `docs/experiments.md` Stage 14, `NEXT_STEPS.md`).

See `NEXT_STEPS.md` for the remaining, genuinely open work (live validation of
the non-PortScan attack classes and cross-domain generalization).
