from pathlib import Path
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

APP = Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py"


class DashboardSmokeTests(unittest.TestCase):
    def load_app(self, backend):
        with patch.dict("os.environ", {"DATA_BACKEND": backend}):
            app = AppTest.from_file(str(APP), default_timeout=60).run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual([tab.label for tab in app.tabs],
                         ["Overview", "Flagged transactions", "Transaction detail", "Model results", "About"])
        self.assertEqual([metric.value for metric in app.metric], ["2,048", "124", "6.05%"])
        self.assertNotIn("is_fraud", app.dataframe[0].value.columns)
        return app

    def test_snapshot_loads_with_labels_hidden_and_can_reveal_them(self):
        app = self.load_app("snapshot")
        self.assertTrue(any(expander.label == "Retrieved but not applicable" for expander in app.expander))
        with patch.dict("os.environ", {"DATA_BACKEND": "snapshot"}):
            app.toggle[0].set_value(True).run()
        self.assertFalse(app.exception)
        self.assertEqual([metric.label for metric in app.metric[-2:]], ["Precision", "Recall"])
        self.assertIn("is_fraud", app.dataframe[0].value.columns)
        with patch.dict("os.environ", {"DATA_BACKEND": "snapshot"}):
            app.selectbox(key="review_model").select("Autoencoder").run()
            app.selectbox(key="review_dataset").select("Full-history test set").run()
        self.assertFalse(app.exception)
        self.assertFalse(app.error)
        self.assertEqual([metric.value for metric in app.metric[:2]], ["56,213", "25"])

    def test_postgres_loads_read_only(self):
        self.load_app("postgres")


if __name__ == "__main__":
    unittest.main()
