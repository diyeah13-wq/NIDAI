# NIDAI — Real-Time Network Intrusion Detection System

NIDAI is a machine-learning-based Network Intrusion Detection System (NIDS) trained on the **CIC-IDS2017** benchmark dataset. It provides **real-time packet capture, bidirectional flow construction, 69-feature extraction, multi-class threat classification, and AI-driven attack attribution**.

---

## Architecture

```text
[Live Network Traffic (Ethernet/Wi-Fi)]
                    │
                    ▼
          [Packet Capture Layer]           (Scapy / Npcap)
                    │
                    ▼
          [Bidirectional Flow Engine]      (5-tuple tracking, TCP teardown)
                    │
                    ▼
          [69-Feature Extraction]          (CIC-IDS2017 feature schema)
                    │
                    ▼
          [Trained AI Detection Engine]    (Balanced HistGradientBoosting)
                    │
                    ▼
          ┌─────────────────────┐
          │  ✔ Normal (BENIGN)  │
          │  🚨 Intrusion Alert │
          └─────────────────────┘
                    │
                    ▼
     ┌─────────────────────────────┐
     ▼                             ▼
[Terminal Live Monitor]     [Interactive SOC Dashboard]
  python live_detection.py    streamlit run dashboard/live.py
```

The dashboard reads from `src/live/controller.py`, a thread-safe capture
controller: the sniffer callback and an idle-flow heartbeat run on background
threads and publish a locked snapshot (packets, flows, alerts, rates) that the
UI polls, so rendering never blocks packet capture.

---

## Features & Attack Classes

NIDAI detects and classifies network traffic into **7 distinct categories**:
- `BENIGN` — Normal legitimate network traffic (SAFE)
- `PortScan` — Host/port reconnaissance probes (MEDIUM)
- `DoS` — Denial-of-Service attacks (Hulk, GoldenEye, Slowloris) (HIGH)
- `BruteForce` — Authentication attacks (FTP/SSH Patator) (HIGH)
- `WebAttack` — Web vulnerabilities (SQL Injection, XSS) (HIGH)
- `Botnet` — Automated command-and-control communication (CRITICAL)
- `DDoS` — Distributed Denial-of-Service saturation floods (CRITICAL)

### The 69 Flow Features across 5 Logical Groups

1. **`A_Flow_Volume` (15 features):** Flow Duration, Packet/Byte counts (Fwd/Bwd), Throughput rates (Flow Bytes/s, Flow Packets/s), Header Lengths, Subflow rates.
2. **`B_Packet_Statistics` (16 features):** Packet length extremes, means, variances, standard deviations (Fwd, Bwd, and Total).
3. **`C_Timing_IAT` (22 features):** Inter-arrival times (Mean, Std, Max, Min across Flow, Fwd, and Bwd), Active/Idle burst timings.
4. **`D_TCP_Flags_Connection` (11 features):** TCP flags (SYN, ACK, FIN, RST, PSH, URG, CWE, ECE), Down/Up ratio.
5. **`E_Endpoint_Window` (5 features):** Destination Port, TCP Initial Window Sizes (Fwd/Bwd), Active Data Packets, Minimum Segment Size.

---

## Quick Start

### 1. Requirements & Prerequisites
Ensure dependencies are installed:
```bash
pip install -r requirements.txt
```
*Note for Windows:* Ensure **Npcap** or WinPcap is installed (with "WinPcap API-compatible mode" enabled) to allow raw packet sniffing.

---

### 2. Live Detection CLI

Run real-time traffic detection directly in your terminal:
```bash
python live_detection.py
```
*NIDAI will automatically bind to your active network adapter, sniff packets, build flows, and print predictions.*

#### CLI Options:
```bash
# List available network interfaces
python live_detection.py --list-ifaces

# Bind to a specific interface (e.g. Wi-Fi or Ethernet)
python live_detection.py --iface Wi-Fi

# Attach the 5-technique AI explanation to flagged attacks
python live_detection.py --explain

# Show attack alerts only (suppress benign traffic)
python live_detection.py --quiet-benign

# Log all alerts to a JSON file
python live_detection.py --log-alerts results/alerts.json

# Replay an offline PCAP file
python live_detection.py --pcap results/demo_live.pcap
```

---

### 3. Interactive Cybersecurity SOC Dashboard

Launch the Streamlit monitoring interface (run as **Administrator** so Npcap can
open the adapter):
```bash
streamlit run dashboard/live.py
```
Then open `http://localhost:8501`.

The dashboard is a dark SOC console wired to the **real** capture pipeline
(`src/live/controller.py` -> scapy/Npcap -> flow engine -> detector). Every
number, chart and table comes from traffic that was actually captured and
scored — there are no hardcoded demo values.

- **Top navigation:** NIDAI branding, live/idle/error status pill, capture mode and selected interface, plus **Start** / **Stop** and a clearly-labelled **DEMO replay** control.
- **KPI cards:** packets captured, active flows, total predictions, suspicious flows, and high/critical alerts — all live.
- **Traffic visualisation:** packets/flows/attacks per second (last 3 min), protocol distribution, and benign-vs-intrusion split.
- **Live flow table:** timestamp, 5-tuple, protocol, duration, packet/byte counts, prediction, confidence bar and severity, with search, protocol/prediction filters and sortable columns. Click a row to inspect it.
- **Alert centre:** suspicious flows grouped by 5-tuple/class (no flooding), with severity, timestamps and a note that alerts are *model predictions*, not independently verified intrusions.
- **Flow inspection:** per-flow class probabilities, the optional 5-technique explanation, and the full 69-feature breakdown grouped by technique.
- **System status:** capture backend, interfaces detected, model load status, capture state and processing errors.
- **Empty / error states:** a getting-started panel before capture, real activity while running, and explicit messages when there is no traffic or when capture fails.

### How to select an interface and start monitoring

1. Choose an adapter in the **Network Interface** selector (e.g. `Ethernet 2` for
   the VirtualBox host-only lab, or `Wi-Fi`).
2. Press **▶ Start Capture**. The status pill turns green and KPIs begin updating.
3. Generate traffic, or run the authorized lab probes (Section 4).
4. Press **■ Stop** to stop capture cleanly and flush remaining flows.

#### DEMO mode (when there is no live traffic)

If you have no live traffic to capture, press **▶ DEMO replay**. This replays a
synthetic pcap (rebuilt from real CIC-IDS2017 rows) through the *real* capture
and flow pipeline. The dashboard labels this as **DEMO MODE** — it is not live
network traffic.

#### Headless capture (CLI)

```bash
python live_detection.py --list-ifaces                       # list adapters
python live_detection.py --iface "Ethernet 2" --explain      # live + attribution
python live_detection.py --iface "Wi-Fi" --quiet-benign      # alerts only
python live_detection.py --pcap results/demo_live.pcap       # offline replay
```

---

### 4. Controlled Testing & Validation in the Lab

#### Test Normal Traffic:
While NIDAI is running, perform typical web activities:
```bash
nslookup google.com
curl https://httpbin.org/get
```
*Result:* NIDAI evaluates the flows and outputs `[OK] BENIGN` (>99% confidence).

#### Test Port Scanning:
Run the provided non-destructive local probe generator against a lab target or local interface:
```bash
python scripts/simulate_portscan.py 192.168.56.101
```

---

## Machine Learning Models

| Model | File | Macro F1 (CIC) | PortScan Recall (Live Lab) | WebAttack Recall | Botnet Recall | Role |
|---|---|---|---|---|---|---|
| **Domain-Adapted HGB** *(Recommended)* | `models/adapted_hgbt.joblib` | **0.888** | **98.9%** | **85.9%** | **99.5%** | **Primary Real-Time Detection Engine** |
| Balanced HGB (CIC-only) | `models/rare_hgbt.joblib` | 0.891 | 0.0% (CIC artifact) | 91.1% | 99.0% | CIC Benchmark Research Baseline |
| Random Forest (All 69) | `models/random_forest.joblib` | 0.887 | 0.0% (CIC artifact) | 50.4% | 96.4% | Fallback Baseline Detector |
| Group Models (5 Forests) | `models/fusion/group_models.joblib` | — | — | — | — | **5-Technique Attribution Layer** |

---

## Lab Dataset Verification & Domain Adaptation

To train or verify the domain adaptation pipeline:
```bash
# Verify the lab dataset integrity and zero-leakage run split
python scripts/verify_lab_dataset.py --lab-dir data/lab_v2

# Train the adapted model on CIC-IDS2017 + Lab data
python src/domain_adaptation.py

# Run all automated unit tests
python -m unittest discover -s tests
```

---

## What is Verified Working (live)

Measured on this machine, not from unit tests alone:

- **Live capture:** scapy/Npcap captures on `Wi-Fi` and `Ethernet 2`; packets
  increment and flows are built and scored in real time.
- **Real attack detection:** a controlled, authorized TCP connect scan of the
  isolated lab VM (`192.168.56.101` on the host-only adapter) produced 18 scan
  flows, **all 18 classified `PortScan`** (severity MEDIUM, 99.9–100% confidence).
- **Low false positives:** concurrent benign HTTP browsing of the lab web server
  produced 6 flows, **all classified `BENIGN`**. On the run-disjoint lab holdout
  the adapted model reaches **PortScan recall 98.9%** and **benign false-alarm
  rate 1.1%** (`results/metrics/adapted_hgbt.json`).
- **CIC-IDS2017 performance preserved:** accuracy 0.9983, macro F1 0.8882 on the
  full 514,853-row held-out test set.
- **Dashboard:** the Streamlit SOC console starts, serves, and renders with zero
  runtime exceptions; its DEMO replay drives the real pipeline end-to-end.

### Why the earlier "all-BENIGN" live failure no longer happens

CIC-IDS2017's PortScan rows carry an artifact flag signature (`SYN=0, RST=0,
PSH=1` in ~99.9% of rows), while real wire scans send `SYN` and receive
`RST/ACK`. A model trained on CIC alone therefore routed every real probe into a
`BENIGN` leaf. The fix was **domain adaptation** (`src/domain_adaptation.py`):
a balanced HistGradientBoosting detector trained on the CIC sample plus
verified, run-disjoint real lab flows (collected only from the authorized lab).
See `docs/experiments.md`.

---

## Limitations & Known Detection Gaps

- The adapted detector reliably recognizes **TCP port-scan probes** (its
  lab-training class). Live DoS/DDoS/BruteForce/WebAttack/Botnet detection has
  **not** been validated on real wire traffic here — those classes are still
  learned from CIC-IDS2017 only, which has domain shift (Stage 9).
- The DEMO pcap is a coarse aggregate->packet reconstruction, so most of its
  flows score BENIGN; it exercises the pipeline, it is not an attack showcase.
- The dashboard needs **Administrator** rights and **Npcap** (WinPcap-compat
  mode) to open a live adapter.
- Alerts are **model predictions**, not independently verified intrusions. The
  UI says so explicitly.

---

## Safety

Only capture networks you are authorized to inspect. Use your own isolated lab
(VirtualBox host-only network) for suspicious-traffic validation; never point
the probe scripts at public or third-party addresses. Capture can be stopped at
any time from the dashboard or with `Ctrl-C`, and releases the adapter cleanly.
