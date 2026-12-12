"""Focused correctness and isolation checks for the ML component."""
import json
import math
import socket
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from src.ml.features import FEATURE_NAMES, extract_features, normalize_url, vectorize
from src.ml.inference import ModelService
from src.ml.metrics import evaluate
from src.ml.network import DeepMLP, binary_loss

ROOT = Path(__file__).resolve().parents[1]


class UrlFeatureTests(unittest.TestCase):
    def test_normalization_and_feature_consistency(self):
        normalized, values = extract_features("HTTPS://Example.COM/account?id=12")
        self.assertEqual(normalized, "https://example.com/account?id=12")
        self.assertEqual(len(values), 64)
        self.assertEqual(tuple(values), FEATURE_NAMES)
        self.assertEqual(values["path_depth"], 1)
        self.assertEqual(values["query_parameters"], 1)
        self.assertEqual(values["https"], 1)
        self.assertTrue(np.isfinite(vectorize(values)).all())

    def test_missing_scheme_and_idn(self):
        self.assertEqual(normalize_url("example.com"), "https://example.com/")
        self.assertIn("xn--", normalize_url("https://пример.рф"))

    def test_ipv4_and_ipv6(self):
        for value in ("http://127.0.0.1:8080/a", "https://[::1]/a"):
            self.assertEqual(extract_features(value)[1]["is_ip"], 1)

    def test_malformed_urls_rejected(self):
        for value in ("", None, "javascript:alert(1)", "file:///etc/passwd", "ftp://example.com/a", "https://user:pass@example.com/", "https://exa mple.com", "https://example.com:99999", "https://-bad.com", "https://localhost", "https://example.com/" + "a" * 8200):
            with self.subTest(value=str(value)[:50]):
                with self.assertRaises(ValueError):
                    normalize_url(value)

    def test_no_network_for_feature_extraction(self):
        with patch.object(socket, "getaddrinfo", side_effect=AssertionError("Network forbidden")):
            result = extract_features("https://does-not-exist.example/a?b=1")
        self.assertEqual(result[1]["query_parameters"], 1)


class NetworkTests(unittest.TestCase):
    def test_scaler_is_fitted_only_on_supplied_training_rows(self):
        x = np.asarray([[1, 3], [3, 5]], dtype=np.float32)
        model = DeepMLP([2, 4, 3, 2, 1])
        model.fit_scaler(x)
        np.testing.assert_array_equal(model.mean, [2, 4])
        self.assertTrue(np.isfinite(model.transform(np.asarray([[1000, -1000]]))).all())
        self.assertLessEqual(float(np.abs(model.transform(np.asarray([[1000, -1000]]))).max()), 8)

    def test_saved_model_preserves_probability(self):
        x = np.asarray([[0, 1], [1, 0]], dtype=np.float32)
        model = DeepMLP([2, 4, 3, 2, 1])
        model.fit_scaler(x)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "test.npz"
            model.save(path)
            restored = DeepMLP.load(path)
            np.testing.assert_array_equal(model.predict_proba(x), restored.predict_proba(x))

    def test_binary_metrics_positive_class(self):
        result = evaluate([0, 0, 1, 1], [.1, .9, .8, .2])
        self.assertEqual(result["confusion_matrix"], [[1, 1], [1, 1]])
        self.assertEqual(result["precision"], .5)
        self.assertEqual(result["recall"], .5)
        self.assertEqual(result["accuracy"], .5)

    def test_sigmoid_outputs_and_loss_are_finite(self):
        model = DeepMLP([2, 4, 3, 2, 1])
        values = model.predict_proba(np.asarray([[1e8, -1e8], [0, 0]], dtype=np.float32))
        self.assertTrue(np.isfinite(values).all())
        self.assertTrue(((values >= 0) & (values <= 1)).all())
        self.assertTrue(math.isfinite(binary_loss(np.asarray([0, 1]), values)))


class SavedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.service = ModelService(ROOT)

    def test_model_switching_and_no_network(self):
        with patch.object(socket, "getaddrinfo", side_effect=AssertionError("Network forbidden")):
            for name in ("model1", "model2", "model3"):
                result = self.service.predict("https://www.example.com/", model_name=name)
                self.assertEqual(result["model_name"], name)
                self.assertIn(result["label"], ("legitimate", "phishing"))
                self.assertGreaterEqual(result["probability"], 0)
                self.assertLessEqual(result["probability"], 1)
                self.assertEqual(len(result["features"]), 64)

    def test_invalid_threshold_and_model(self):
        for threshold in (float("nan"), float("inf"), -1, 2, True, "bad"):
            with self.assertRaises(ValueError):
                self.service.predict("https://example.com", threshold=threshold)
        with self.assertRaises(ValueError):
            self.service.predict("https://example.com", model_name="../../x")

    def test_metadata_copy_does_not_change_service(self):
        metadata = self.service.metadata()
        metadata["selected_model"] = "changed"
        self.assertEqual(self.service.metadata()["selected_model"], "model3")

    def test_domain_model_is_invariant_to_url_form(self):
        urls = ("https://numpy.org/doc/stable/", "http://www.numpy.org:8080/a?token=3#part", "https://numpy.org/")
        predictions = [self.service.predict(url, model_name="model3") for url in urls]
        self.assertEqual(len({result["probability"] for result in predictions}), 1)
        self.assertEqual(len({result["analyzed_representation"] for result in predictions}), 1)
        self.assertTrue(all(result["feature_mode"] == "canonical_hostname" for result in predictions))

    def test_domain_split_and_no_duplicate_indices(self):
        with np.load(ROOT / "data/processed/dataset.npz", allow_pickle=False) as data:
            groups = data["groups"]
            indexes = {name: data[name] for name in ("train", "validation", "test")}
            all_indexes = np.concatenate(list(indexes.values()))
            self.assertEqual(len(np.unique(all_indexes)), len(data["y"]))
            for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
                self.assertFalse(set(groups[indexes[left]]) & set(groups[indexes[right]]))

    def test_recorded_holdout_results_meet_requirement(self):
        metrics = json.loads((ROOT / "experiments/metrics.json").read_text(encoding="utf-8"))
        self.assertFalse(metrics["selection"]["test_used_for_selection"])
        for result in metrics["models"].values():
            self.assertGreaterEqual(result["test"]["accuracy"], .70)
            self.assertEqual(result["test"]["rows"], 37542)
            self.assertEqual(sum(sum(row) for row in result["test"]["confusion_matrix"]), 37542)

    def test_analysis_respects_data_only_workspace(self):
        """Регрессия GUI: нет src в рабочей папке, вывод не выходит за ее пределы."""
        from src.ml.analyze import analyze
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder) / "workspace"
            for name in ("data", "data/processed", "models", "experiments"):
                (workspace / name).mkdir(parents=True, exist_ok=True)
            shutil.copy2(ROOT / "data/manifest.json", workspace / "data/manifest.json")
            shutil.copy2(ROOT / "data/processed/url_features.csv.gz", workspace / "data/processed/url_features.csv.gz")
            for path in (ROOT / "models").iterdir():
                if path.suffix in (".npz", ".json"):
                    shutil.copy2(path, workspace / "models" / path.name)
            required = ["metrics.json", "train_history.json", "diagnostic_model3.json", "error_analysis.json"]
            required += [f"model{n}_{kind}.csv" for n in (1, 2, 3) for kind in ("roc", "pr")]
            for name in required:
                shutil.copy2(ROOT / "experiments" / name, workspace / "experiments" / name)
            self.assertFalse((workspace / "src").exists())
            analyze(workspace)
            self.assertTrue((workspace / "experiments/research.ipynb").is_file())
            self.assertTrue((workspace / "experiments/chapter2_facts.json").is_file())
            self.assertFalse((Path(folder) / "report_drafts").exists())
            self.assertFalse((Path(folder) / "report_assets").exists())


if __name__ == "__main__":
    unittest.main()

