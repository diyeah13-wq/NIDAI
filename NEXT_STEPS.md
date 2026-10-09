# NIDAI — Operational Playbook & Remaining Work

NIDAI is a live network intrusion detection system: it captures real packets,
reconstructs bidirectional flows, extracts the 69 CIC-IDS2017 features, and
classifies each flow with a domain-adapted HistGradientBoosting detector. This
file lists how to verify and operate it, and — honestly — what is still open.

> Status note: an earlier `PROJECT_RECOVERY_REPORT.md` claimed the adapted model
> and domain-adaptation code did not exist. That is outdated; they are present
> and passing tests. This file reflects the current code.

---

## 1. Verification Commands

### 1.1 Full Unit Test Suite
```bash
python -m unittest discover -s tests -v
```
- **Expected:** all tests pass (currently 66: flow features, TCP mapping,
  capture layer, live detector, controller, lab dataset, adapted model, plain
  layer, and the dashboard AppTest smoke test).

### 1.2 Lab Dataset Integrity
```bash
python scripts/verify_lab_dataset.py --lab-dir data/lab_v2
```
- **Expected:** `NO PROBLEMS FOUND - dataset is internally consistent` (PASS).

### 1.3 Offline PCAP Replay
```bash
python live_detection.py --pcap results/demo_live.pcap
```
- **Expected:** 322 packets processed, 24 flows evaluated, 0 exceptions. Most
  flows are BENIGN (the demo pcap is a coarse aggregate->packet reconstruction).

---

## 2. Live Capture & Detection

### 2.1 Enumerate Interfaces
```bash
python live_detection.py --list-ifaces
```

### 2.2 Live Sniffing
```bash
python live_detection.py --iface "Ethernet 2" --explain
python live_detection.py --iface "Wi-Fi" --quiet-benign --log-alerts results/alerts.json
```

### 2.3 SOC Dashboard
```bash
streamlit run dashboard/live.py
```
- Browser at `http://localhost:8501`. Run Streamlit as **Administrator**.
- Select the interface in the top control bar, press **Start Capture**, generate
  traffic, press **Stop**. Press **DEMO replay** if there is no live traffic.

---

## 3. Authorized Lab Validation (VirtualBox host-only)

### 3.1 Start the lab VM
```powershell
& "C:\Program Files\Oracle\VirtualBox\VBoxManage.exe" startvm "Metasploitable" --type headless
```
- Target: `192.168.56.101` on host-only adapter `Ethernet 2` (`192.168.56.1`).

### 3.2 Run a controlled probe while NIDAI is capturing
```bash
# terminal 1
python live_detection.py --iface "Ethernet 2" --quiet-benign
# terminal 2
python scripts/simulate_portscan.py 192.168.56.101
```
- **Verified result:** scan flows are reported as `[PORTSCAN]` (MEDIUM,
  99.9–100% confidence); concurrent benign HTTP browsing stays `BENIGN`.

### 3.3 Stop the VM
```powershell
& "C:\Program Files\Oracle\VirtualBox\VBoxManage.exe" controlvm "Metasploitable" acpipowerbutton
```

---

## 4. Domain Adaptation (retraining)

If new lab scenarios are collected:
```bash
python scripts/collect_lab.py --iface "Ethernet 2" --target 192.168.56.101 --scenario all --runs 2
python scripts/verify_lab_dataset.py --lab-dir data/lab_v2
python src/domain_adaptation.py
```

---

## 5. Remaining (Genuinely Unfinished) Work

1. **Live validation of non-PortScan attack classes.** Only `PortScan` has been
   validated against real on-wire traffic. DoS, DDoS, BruteForce, WebAttack and
   Botnet are still learned from CIC-IDS2017 alone, which has domain shift
   (Stage 9). To close this: extend `scripts/collect_lab.py` with controlled
   scenarios for those classes and re-run `src/domain_adaptation.py`.
2. **Cross-domain generalization.** In-domain AUC ~0.99 collapses to ~0.55
   cross-dataset (CIC vs UNSW-NB15). Any fix should go through lab collection,
   not dataset experiments.
3. **Flow-completion edge cases.** Very short one-way flows are intentionally
   dropped (`--min-bwd-pkts`); flows captured mid-connection may under-count
   flags. Acceptable for PortScan, worth revisiting before trusting the other
   classes live.
4. **Packaging.** No installer/tray app; requires Python + Npcap + Admin.

---

## 6. Acceptance Checklist

- [x] Reproducible startup documented in `README.md` and `NEXT_STEPS.md`.
- [x] Verified live packet capture on Windows using Npcap/Scapy.
- [x] 69-feature CICFlowMeter-compatible flow extraction with bidirectional gating.
- [x] All-`BENIGN` live failure resolved (real PortScan recall 18/18 live; 98.9% lab holdout).
- [x] CIC-IDS2017 multi-class performance preserved (accuracy 0.9983, macro F1 0.8882).
- [x] Connected, modern SOC dashboard with real runtime data and DEMO-labelled replay.
- [x] Automated tests pass.
- [ ] Live validation of the remaining attack classes (see Section 5.1).
