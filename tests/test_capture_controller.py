"""Unit tests for the live capture controller (src/live/controller.py).

No Npcap and no real models: a fake scorer drives the pcap-replay path, which
runs the same capture -> FlowTable -> scoring code as live sniffing. This pins
the thread-safe snapshot contract the dashboard depends on.
"""
import os
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from scapy.layers.inet import IP, TCP
from scapy.layers.l2 import Ether
from scapy.utils import wrpcap

from src.config import CLASS_ORDER
from src.live.controller import (CaptureController, interface_options,
                                 STATUS_RUNNING, STATUS_STOPPED)


class FakeScorer:
    def __init__(self, cls="PortScan"):
        self.cls = cls
        self.detector = SimpleNamespace(classes_=list(range(len(CLASS_ORDER))))
        self.techniques = {}

    def predict_proba(self, X):
        X = np.asarray(X)
        p = np.zeros((len(X), len(CLASS_ORDER)))
        p[:, CLASS_ORDER.index(self.cls)] = 1.0
        return p


def _frame(ts, src, dst, sport, dport, flags="A"):
    pkt = Ether() / IP(src=src, dst=dst) / \
        TCP(sport=sport, dport=dport, flags=flags) / b"x"
    pkt.time = ts
    return pkt


def _write_two_flow_pcap(path):
    pkts = [
        _frame(0.0, "10.0.0.1", "10.0.0.2", 1234, 80, "S"),
        _frame(0.1, "10.0.0.2", "10.0.0.1", 80, 1234, "SA"),
        _frame(5.0, "10.0.0.3", "10.0.0.4", 22, 53, "S"),
        _frame(5.1, "10.0.0.4", "10.0.0.3", 53, 22, "SA"),
    ]
    wrpcap(path, pkts)


class TestInterfaceOptions(unittest.TestCase):
    def test_returns_list(self):
        opts, err = interface_options()
        self.assertIsInstance(opts, list)
        if opts:
            self.assertIn("name", opts[0])
            self.assertIn("is_default", opts[0])


class TestCaptureController(unittest.TestCase):
    def _run_pcap(self, flow_timeout=1.0):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "two.pcap")
            _write_two_flow_pcap(path)
            ctrl = CaptureController(FakeScorer("PortScan"),
                                     flow_timeout_s=flow_timeout,
                                     min_bwd_packets=1)
            ok, msg = ctrl.start_pcap(path)
            self.assertTrue(ok, msg)
            self.assertEqual(ctrl.status, STATUS_RUNNING)
            deadline = time.time() + 20
            while ctrl.is_running() and time.time() < deadline:
                time.sleep(0.1)
            return ctrl.snapshot()

    def test_replay_scores_all_flows(self):
        snap = self._run_pcap()
        self.assertEqual(snap["status"], STATUS_STOPPED)
        self.assertEqual(snap["n_packets"], 4)
        self.assertEqual(snap["n_flows"], 2)
        self.assertEqual(snap["class_counts"], {"PortScan": 2})
        self.assertEqual(len(snap["alerts"]), 2)
        a = snap["alerts"][0]
        for key in ("src", "dst", "sport", "dport", "proto", "timestamp",
                    "predicted_class", "confidence", "severity", "features"):
            self.assertIn(key, a)
        self.assertIn("pkt_rate", snap)
        self.assertIn("flow_rate", snap)

    def test_stop_when_idle_is_a_noop(self):
        ctrl = CaptureController(FakeScorer())
        ok, msg = ctrl.stop()
        self.assertFalse(ok)

    def test_snapshot_has_no_shared_mutable_alerts(self):
        snap = self._run_pcap()
        snap["alerts"].clear()
        snap2 = self._run_pcap()
        self.assertEqual(len(snap2["alerts"]), 2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
