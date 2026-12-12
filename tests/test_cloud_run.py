"""Бочаров Вадим Сергеевич. Проверки изоляции отдельного облачного запуска."""
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import zipfile

from src.ml import cloud_run


class CloudRunTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.base = Path(self.temporary.name)
        self.source = self.base / "source"
        (self.source / "src/ml").mkdir(parents=True)
        (self.source / "src/ml/train.py").write_text("# fixture\n", encoding="utf-8")
        (self.source / "requirements.txt").write_text("numpy==2.5.5\n", encoding="utf-8")
        for folder in cloud_run.PROTECTED_TREES:
            path = self.source / folder
            path.mkdir()
            (path / "untouched.txt").write_text("исходный файл", encoding="utf-8")
        self.destination = self.base / "run"
        self.environment = {
            "python": "3.12.16", "cpu": "Unit-test CPU", "physical_cores": None,
            "logical_processors": 2, "affinity_processors": 2,
            "colab_runtime_detected": False, "blas_threads_max": 2,
            "packages": {}, "threadpools": [], "accelerator": "CPU", "gpu_used": False,
        }

    def test_equal_nested_and_ancestor_paths_rejected(self):
        for destination in (self.source, self.source / "new", self.base):
            with self.subTest(destination=destination), self.assertRaises(ValueError):
                cloud_run.validate_paths(self.source, destination)

    def test_nonempty_destination_rejected_without_writing(self):
        self.destination.mkdir()
        marker = self.destination / "valuable.txt"
        marker.write_text("keep", encoding="utf-8")
        with self.assertRaises(ValueError):
            cloud_run.validate_paths(self.source, self.destination)
        self.assertEqual(marker.read_text(), "keep")

    def test_empty_sibling_allowed(self):
        self.destination.mkdir()
        self.assertEqual(cloud_run.validate_paths(self.source, self.destination),
                         (self.source.resolve(), self.destination.resolve()))

    def test_destination_file_rejected(self):
        self.destination.write_text("not directory", encoding="utf-8")
        with self.assertRaises(ValueError):
            cloud_run.validate_paths(self.source, self.destination)

    def test_missing_source_rejected(self):
        with self.assertRaises(ValueError):
            cloud_run.validate_paths(self.base / "missing", self.destination)

    def test_local_execution_needs_explicit_flag(self):
        with patch.object(cloud_run, "collect_environment", return_value=self.environment):
            with self.assertRaisesRegex(RuntimeError, "Colab"):
                cloud_run.run_cloud(self.source, self.destination)
        self.assertFalse(self.destination.exists())

    def test_invalid_mode_rejected(self):
        with self.assertRaises(ValueError):
            cloud_run.run_cloud(self.source, self.destination, dataset_mode="external")

    def test_detection_does_not_invent_cloud_or_leak_tokens(self):
        with patch.dict(os.environ, {"PRIVATE_TEST_TOKEN": "do-not-copy"}, clear=True):
            with patch.object(cloud_run.platform, "system", return_value="Linux"):
                result = cloud_run.collect_environment()
        self.assertFalse(result["colab_runtime_detected"])
        self.assertNotIn("do-not-copy", json.dumps(result))
        self.assertEqual(result["accelerator"], "CPU")

    def test_missing_physical_core_information_is_null(self):
        with patch.object(cloud_run.platform, "processor", return_value=""):
            with patch.object(Path, "is_file", return_value=False):
                result = cloud_run._cpu_details()
        self.assertIsNone(result["physical_cores"])
        self.assertIsNone(result["cpu"])

    def test_pipeline_source_binding_rejects_another_checkout(self):
        with self.assertRaisesRegex(ValueError, "другого каталога"):
            cloud_run._load_pipeline(self.source)

    def _prepare(self, destination):
        self.assertEqual(Path(destination), self.destination)
        for folder in ("data/raw", "data/processed"):
            (destination / folder).mkdir(parents=True, exist_ok=True)
        (destination / "data/raw/phiusiil.zip").write_bytes(b"mock-only-not-dataset")
        (destination / "data/processed/dataset.npz").write_bytes(b"mock-only-not-training")
        manifest = {"csv_sha256": "unit-test", "retained_rows": 10,
                    "splits": {"train": {"rows": 6}, "validation": {"rows": 2}, "test": {"rows": 2}}}
        cloud_run._json(destination / "data/manifest.json", manifest)
        print("unit-test prepare executed")
        return manifest

    def _train(self, destination, run_cv=True):
        self.assertTrue(run_cv)
        values = {key: .5 for key in cloud_run.METRIC_NAMES}
        result = {"train": values, "validation": values, "test": values,
                  "best_epoch": 1, "training_seconds": .01, "architecture": [64, 32, 16, 8, 1]}
        metrics = {"models": {"model3": result}, "selection": {"selected_model": "model1"},
                   "engineering_default": "model3", "environment": {"cpu": "wrong historical CPU"}}
        cloud_run._json(destination / "experiments/metrics.json", metrics)
        cloud_run._json(destination / "models/metadata.json", {"training_environment": {"physical_cores": 8}})
        cloud_run._json(destination / "experiments/chapter2_facts.json", {"environment": {"cpu": "wrong"}})
        (destination / "models/model3.npz").write_bytes(b"mock-weight")
        print("unit-test train executed; run_cv=True")
        return metrics

    def _patches(self):
        # Подменяется вычисление, а пути, журнал, notebook, хеши и ZIP настоящие.
        return (
            patch.object(cloud_run, "collect_environment", return_value=self.environment),
            patch.object(cloud_run, "_load_pipeline", return_value=(self._prepare, self._train)),
            patch("src.ml.prepare.prepare", side_effect=self._prepare),
            patch("src.ml.train.train", side_effect=self._train),
        )

    def test_isolated_mock_pipeline_records_truthful_scope_and_archive(self):
        before = cloud_run._snapshot(self.source)
        a, b, c, d = self._patches()
        with a, b, c, d:
            record = cloud_run.run_cloud(self.source, self.destination, allow_local_smoke=True)
        self.assertEqual(record["status"], "completed")
        self.assertEqual(record["runtime_kind"], "local_smoke")
        self.assertFalse(record["cloud_execution_confirmed"])
        self.assertFalse(record["external_frozen_evaluation_performed"])
        self.assertTrue(record["source_artifacts_unchanged"])
        self.assertEqual(before, cloud_run._snapshot(self.source))
        metadata = cloud_run._read(self.destination / "models/metadata.json")
        self.assertIsNone(metadata["training_environment"]["physical_cores"])
        self.assertEqual(metadata["training_environment"]["cpu"], "Unit-test CPU")
        notebook = cloud_run._read(self.destination / "cloud_executed.ipynb")
        codes = [cell for cell in notebook["cells"] if cell["cell_type"] == "code"]
        self.assertEqual(len(codes), 4)
        self.assertTrue(all(cell["execution_count"] for cell in codes))
        self.assertIn("unit-test train executed", json.dumps(codes))
        with zipfile.ZipFile(self.destination / "cloud_run_artifacts.zip") as archive:
            self.assertIn("cloud_run.json", archive.namelist())
            self.assertIn("models/model3.npz", archive.namelist())
            self.assertIsNone(archive.testzip())
            self.assertNotIn("experiments/external_results.json", archive.namelist())

    def test_training_failure_preserves_source_and_records_failure(self):
        before = cloud_run._snapshot(self.source)
        a, b, c, _ = self._patches()
        with a, b, c, patch("src.ml.train.train", side_effect=RuntimeError("controlled failure")):
            with self.assertRaisesRegex(RuntimeError, "controlled failure"):
                cloud_run.run_cloud(self.source, self.destination, allow_local_smoke=True)
        record = cloud_run._read(self.destination / "cloud_run.json")
        self.assertEqual(record["status"], "failed")
        self.assertFalse(record["cloud_execution_confirmed"])
        self.assertEqual(before, cloud_run._snapshot(self.source))
        notebook = cloud_run._read(self.destination / "cloud_executed.ipynb")
        self.assertTrue(any(output["output_type"] == "error" for cell in notebook["cells"]
                            for output in cell.get("outputs", [])))
        self.assertFalse((self.destination / "cloud_run_artifacts.zip").exists())

    def test_source_code_mutation_during_run_is_detected(self):
        original_train = self._train

        def mutate(destination, run_cv=True):
            (self.source / "src/ml/train.py").write_text("# changed fixture\n", encoding="utf-8")
            return original_train(destination, run_cv)

        a, b, c, _ = self._patches()
        with a, b, c, patch("src.ml.train.train", side_effect=mutate):
            with self.assertRaisesRegex(RuntimeError, "Исходные файлы изменились"):
                cloud_run.run_cloud(self.source, self.destination, allow_local_smoke=True)
        record = cloud_run._read(self.destination / "cloud_run.json")
        self.assertFalse(record["source_artifacts_unchanged"])
        self.assertEqual(record["status"], "failed")


if __name__ == "__main__":
    unittest.main()
