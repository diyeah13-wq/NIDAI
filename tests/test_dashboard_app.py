"""Smoke test: the Streamlit SOC dashboard imports and renders with no exception.

Uses Streamlit's AppTest to execute ``dashboard/live.py`` headlessly. This is
the guard that the UI wiring (controller <-> widgets) never breaks. It loads the
real detector, so it is skipped when the model artifacts are absent.
"""
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
APP = os.path.join(BASE, "dashboard", "live.py")
MODEL = os.path.join(BASE, "models", "adapted_hgbt.joblib")


class TestDashboardApp(unittest.TestCase):
    def test_app_renders_without_exception(self):
        try:
            from streamlit.testing.v1 import AppTest
        except Exception:
            self.skipTest("streamlit.testing.v1 unavailable")
        if not os.path.exists(MODEL):
            self.skipTest("detector model not present")

        at = AppTest.from_file(APP, default_timeout=240)
        at.run()
        self.assertEqual(len(at.exception), 0,
                         "dashboard raised: %s" % [e.value for e in at.exception])
        labels = [b.label for b in at.button]
        self.assertTrue(any("Start" in l for l in labels))
        self.assertTrue(any("Stop" in l for l in labels))


if __name__ == "__main__":
    unittest.main(verbosity=2)
