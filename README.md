# NIDAI

NIDAI is a network intrusion detection prototype built by Diya Joy. It captures packets with Scapy, reconstructs bidirectional flows, extracts 69 features using the CIC-IDS2017 schema, and classifies completed flows with a balanced HistGradientBoosting model. It includes a Python CLI and a Streamlit dashboard for monitoring traffic and inspecting predictions.

## What I built

- A live capture pipeline that tracks bidirectional flows and scores them after TCP teardown or an idle timeout. By default, a flow needs at least one reverse-direction packet to be scored.
- A seven-class detector for benign traffic, PortScan, DoS, DDoS, BruteForce, Botnet, and WebAttack. The default model in this repository was trained on CIC-IDS2017 and adapted with labelled lab flows.
- A dashboard with capture controls, traffic charts, a filterable flow table, and per-flow probabilities and features. An optional explanation layer in the CLI uses separate models for five feature groups.

## Results

The CIC-only model missed TCP port scans in the lab. I investigated a mismatch between the TCP flag features in CIC-IDS2017 and those extracted from live packets, then retrained the model with labelled lab flows. The training and holdout lab splits use separate capture runs.

| Evaluation | Recorded result |
| --- | --- |
| Lab holdout (257 flows) | 98.9% PortScan recall (184 of 186), with all 71 benign flows classified correctly |
| CIC-IDS2017 test set (514,853 flows) | 99.83% accuracy and 0.888 macro F1 |
| Separate live lab check | 18 of 18 TCP port-scan flows and 6 of 6 benign HTTP flows classified correctly |

The live check is a reported lab result. Live attack validation covered TCP port scans. The other attack classes were evaluated on benchmark data. Earlier cross-dataset experiments showed a substantial drop in performance, and dashboard alerts represent model predictions. See the [recorded metrics](results/metrics/adapted_hgbt.json), the [lab verification report](results/metrics/stage13_lab_verification_v2.json), and the [experiment log](docs/experiments.md).

## Run the CLI

Install the Python dependencies. On Windows, install Npcap and use an elevated terminal for live capture. Capture traffic only on networks you are authorized to monitor.

```sh
python -m pip install -r requirements.txt
python live_detection.py --list-ifaces
python live_detection.py --iface "YOUR_INTERFACE"
```

To replay a packet capture, supply a local PCAP:

```sh
python live_detection.py --pcap /path/to/capture.pcap
```

## Run the dashboard

The dashboard and CLI `--explain` option require the generated CIC-IDS2017 test split and feature-group models. Place the source CSVs as described in [data/README.md](data/README.md), then run:

```sh
python src/preprocessing.py
python src/fusion_model.py
streamlit run dashboard/live.py
```

The dashboard’s **DEMO replay** button expects `results/demo_live.pcap`. Generate it after preprocessing with `python -m src.live.demo_traffic`. This reconstructs synthetic packets from benchmark rows to exercise the pipeline.

## Tests and retraining

Run `python -m unittest discover -s tests -v` after setup. The dashboard smoke test needs the generated explanation assets, and the lab tests and domain-adaptation training require the original flow records under `data/lab_v2/raw/`. The repo contains the lab manifests, verification output, and trained detector. The raw lab records, processed benchmark data, feature-group models, and demo PCAP are local artifacts.
