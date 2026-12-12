"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Проверки подключения исследовательских моделей и сохранения основной модели.
"""
import copy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from contextlib import ExitStack
from unittest.mock import patch

import numpy as np

from src.ml.research_catalog import extend_metadata
from src.ml.features import domain_features, vectorize
from src.ml.inference import ModelService
from src.web import create_app


class ResearchCatalogTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        (self.root / "models").mkdir()
        weights = self.root / "models" / "baseline_logistic_domain.npz"
        weights.write_bytes(b"fixture weights")
        self.metadata = {"feature_names": ["host_length"], "selected_model": "model3",
                         "models": [{"id": "model3"}]}
        self.catalog = {"version": 1, "feature_names": ["host_length"], "models": [{
            "id": "baseline_logistic_domain", "algorithm": "logistic_regression",
            "feature_mode": "canonical_hostname",
            "sha256": hashlib.sha256(weights.read_bytes()).hexdigest()}]}

    def tearDown(self):
        self.tmp.cleanup()

    def save(self):
        (self.root / "models/research_catalog.json").write_text(
            json.dumps(self.catalog), encoding="utf-8")

    def test_merge_preserves_default_and_input(self):
        self.save()
        before = copy.deepcopy(self.metadata)
        result = extend_metadata(self.root, self.metadata)
        self.assertEqual(self.metadata, before)
        self.assertEqual(result["selected_model"], "model3")
        self.assertEqual(len(result["models"]), 2)

    def test_modified_weights_are_rejected(self):
        self.save()
        (self.root / "models/baseline_logistic_domain.npz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Контрольная сумма"):
            extend_metadata(self.root, self.metadata)

    def test_invalid_identifier_and_feature_order_are_rejected(self):
        for mutation in ("../escape", "model3"):
            with self.subTest(identifier=mutation):
                self.catalog["models"][0]["id"] = mutation
                self.save()
                with self.assertRaises(ValueError):
                    extend_metadata(self.root, self.metadata)
        self.catalog["feature_names"] = ["another_feature"]
        self.save()
        with self.assertRaisesRegex(ValueError, "Порядок признаков"):
            extend_metadata(self.root, self.metadata)


class ResearchApplicationTest(unittest.TestCase):
    root = Path(__file__).resolve().parents[1]

    def test_all_research_models_use_correct_loader_and_features_without_network(self):
        from src.ml.baseline import LogisticBaseline
        from src.ml.network import DeepMLP
        service = ModelService(self.root)
        models = [m for m in service.metadata()["models"] if m["id"] not in ("model1", "model2", "model3")]
        self.assertEqual(len(models), 11)
        url = "http://www.example.org/some/path?x=1"
        x = vectorize(domain_features(url)[1])[None, :]
        with ExitStack() as stack:
            for name in ("socket.create_connection", "socket.getaddrinfo", "socket.socket.connect"):
                stack.enter_context(patch(name, side_effect=AssertionError("Сеть запрещена")))
            for item in models:
                with self.subTest(model=item["id"]):
                    loader = LogisticBaseline if item["algorithm"] == "logistic_regression" else DeepMLP
                    expected = loader.load(self.root / "models" / item["file"]).predict_proba(x)[0]
                    actual = service.predict(url, model_name=item["id"])
                    self.assertTrue(np.isfinite(actual["probability"]))
                    self.assertAlmostEqual(actual["probability"], float(expected), places=12)
                    self.assertEqual(actual["probability"], service.predict("https://example.org/", model_name=item["id"])["probability"])

    def test_new_models_and_research_results_through_web_routes(self):
        with tempfile.TemporaryDirectory() as folder:
            app = create_app(self.root, Path(folder), test_config={"TESTING": True})
            client = app.test_client()
            client.get("/login")
            with client.session_transaction() as state:
                token = state["_csrf"]
            response = client.post("/login", data={"username": "analyst", "password": "Analyst2026!", "_csrf": token})
            self.assertEqual(response.status_code, 302)
            client.get("/analyze")
            with client.session_transaction() as state:
                token = state["_csrf"]
            for name in ("baseline_logistic_domain", "cleaning_raw_seed42", "cleaning_clean_seed46"):
                response = client.post("/analyze", data={"url": "example.org/test", "threshold": "0.5", "model_name": name, "_csrf": token})
                self.assertEqual(response.status_code, 302)
                page = client.get(response.location)
                self.assertEqual(page.status_code, 200)
                self.assertIn(name, page.get_data(as_text=True))
            page = client.get("/metrics")
            self.assertEqual(page.status_code, 200)
            for label in ("Логистическая регрессия", "Влияние удаления повторов", "Проверка модели 3 на URL-Phish"):
                self.assertIn(label, page.get_data(as_text=True))


if __name__ == "__main__":
    unittest.main()
