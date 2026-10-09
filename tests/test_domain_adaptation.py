"""Unit tests for Stage 14 - lab dataset loading, domain adaptation, and detection.

Verifies:
1. lab_dataset loading, gating, and leakage-free run-disjoint splitting.
2. Adapted model artifact loading and scoring contract.
3. Accurate classification of real TCP port-scan probes (PortScan, not BENIGN).
4. Accurate classification of benign lab traffic (BENIGN).
"""
import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config import CLASS_ORDER, FEATURE_ORDER, MODELS_DIR
from src.lab_dataset import load_lab_splits
from src.pipeline import load_detector, DETECTORS


class TestLabDatasetSplits(unittest.TestCase):
    """Verify lab_dataset guarantees: gating, capping, no leakage, no run overlap."""

    @classmethod
    def setUpClass(cls):
        cls.train_set, cls.holdout_set = load_lab_splits()

    def test_shapes_and_features(self):
        self.assertEqual(self.train_set["X"].shape[1], 69)
        self.assertEqual(self.holdout_set["X"].shape[1], 69)
        self.assertEqual(len(self.train_set["X"]), len(self.train_set["y"]))
        self.assertEqual(len(self.holdout_set["X"]), len(self.holdout_set["y"]))

    def test_run_disjoint_split(self):
        tr_runs = set(self.train_set["runs"])
        ho_runs = set(self.holdout_set["runs"])
        self.assertEqual(len(tr_runs & ho_runs), 0,
                         "Train and holdout run sets must be strictly disjoint")

    def test_no_vector_leakage(self):
        tr_keys = {tuple(round(float(v), 6) for v in row) for row in self.train_set["X"]}
        ho_keys = {tuple(round(float(v), 6) for v in row) for row in self.holdout_set["X"]}
        self.assertEqual(len(tr_keys & ho_keys), 0,
                         "No feature vector should appear in both train and holdout")

    def test_both_labels_in_holdout(self):
        y_ho = self.holdout_set["y"]
        bg_code = CLASS_ORDER.index("BENIGN")
        ps_code = CLASS_ORDER.index("PortScan")
        self.assertGreater((y_ho == bg_code).sum(), 0, "Holdout must contain BENIGN flows")
        self.assertGreater((y_ho == ps_code).sum(), 0, "Holdout must contain PortScan flows")


class TestAdaptedModelInference(unittest.TestCase):
    """Verify adapted HGB model loading and accurate threat detection."""

    @classmethod
    def setUpClass(cls):
        cls.model_path = os.path.join(MODELS_DIR, "adapted_hgbt.joblib")
        if not os.path.exists(cls.model_path):
            raise unittest.SkipTest("adapted_hgbt.joblib not yet trained")
        cls.detector = load_detector("HGB (domain-adapted) - recommended")
        cls.train_set, cls.holdout_set = load_lab_splits()

    def test_classes_contract(self):
        classes = list(self.detector.classes_)
        self.assertEqual(classes, list(range(len(CLASS_ORDER))))

    def test_real_portscan_detected_on_holdout(self):
        """Proof that the all-BENIGN problem is solved: real TCP probes are detected."""
        ps_code = CLASS_ORDER.index("PortScan")
        ps_mask = self.holdout_set["y"] == ps_code
        X_ps = self.holdout_set["X"][ps_mask]

        preds = self.detector.predict(X_ps)
        recall = float((preds == ps_code).sum()) / len(preds)
        self.assertGreater(recall, 0.95,
                           f"PortScan recall on real probes must exceed 95% (got {recall:.1%})")

    def test_real_benign_safe_on_holdout(self):
        """Proof that benign lab traffic remains classified as BENIGN (low false alarm)."""
        bg_code = CLASS_ORDER.index("BENIGN")
        bg_mask = self.holdout_set["y"] == bg_code
        X_bg = self.holdout_set["X"][bg_mask]

        preds = self.detector.predict(X_bg)
        recall = float((preds == bg_code).sum()) / len(preds)
        self.assertGreaterEqual(recall, 0.98,
                                f"BENIGN recall on real traffic must exceed 98% (got {recall:.1%})")


if __name__ == "__main__":
    unittest.main()
