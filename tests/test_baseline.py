"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Проверки baseline на малом фрагменте реальных обучающих данных.
Фрагмент нужен для корректности кода и не является оценкой качества.
"""

import socket
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from sklearn.model_selection import GroupKFold

from src.ml.baseline import DEFAULT_CONFIG, MODEL_ID, LogisticBaseline
from src.ml.compare_algorithms import (
    PROTECTED, compare, prepare_protocol, select_cv_subset,
)
from src.ml.features import domain_features, normalize_url, vectorize
from src.ml.network import DeepMLP


ROOT = Path(__file__).resolve().parents[1]


def fill_data_workspace(workspace):
    """Минимальные фикстуры проверяют файловый цикл, не качество модели."""
    processed = workspace / "data/processed"
    processed.mkdir(parents=True)
    np.savez_compressed(
        processed / "dataset.npz",
        y=np.asarray([0, 1, 0, 1, 0, 1]),
        groups=np.asarray(["a", "b", "c", "d", "e", "f"]),
        train=np.asarray([0, 1, 2]), validation=np.asarray([3]),
        test=np.asarray([4, 5]),
    )
    np.savez_compressed(
        processed / "domain_features.npz", x=np.zeros((6, 64))
    )
    for name in (*PROTECTED, "models/metadata.json"):
        path = workspace / name
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_bytes(b"unit-test-placeholder")


class BaselineTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with np.load(
            ROOT / "data/processed/dataset.npz", allow_pickle=False
        ) as data:
            cls.train = data["train"]
            cls.groups = data["groups"]
            target = data["y"]
            cls.excluded = np.concatenate((data["validation"], data["test"]))
        index = np.concatenate([
            cls.train[target[cls.train] == label][:64] for label in (0, 1)
        ])
        with np.load(
            ROOT / "data/processed/domain_features.npz", allow_pickle=False
        ) as data:
            cls.features = data["x"][index]
        cls.target = target[index]
        cls.model = LogisticBaseline()
        cls.fit_result = cls.model.fit(cls.features, cls.target)

    def test_numpy_probability_matches_sklearn(self):
        self.assertLess(
            self.fit_result["sklearn_probability_max_abs_difference"], 1e-12
        )
        self.assertEqual(self.fit_result["parameter_count"], 65)
        self.assertTrue(self.fit_result["converged"])

    def test_same_scaler_as_neural_network(self):
        neural = DeepMLP([64, 32, 16, 8, 1])
        neural.fit_scaler(self.features)
        np.testing.assert_array_equal(self.model.mean, neural.mean)
        np.testing.assert_array_equal(self.model.scale, neural.scale)
        np.testing.assert_array_equal(
            self.model.transform(self.features), neural.transform(self.features)
        )

    def test_npz_roundtrip_preserves_every_probability(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.npz"
            self.model.save(path)
            loaded = LogisticBaseline.load(path)
            np.testing.assert_array_equal(
                self.model.predict_proba(self.features),
                loaded.predict_proba(self.features),
            )
            with np.load(path, allow_pickle=False) as archive:
                self.assertTrue(all(
                    archive[key].dtype.kind != "O" for key in archive.files
                ))

    def test_scoring_does_not_refit_scaler(self):
        mean, scale = self.model.mean.copy(), self.model.scale.copy()
        self.model.predict_proba(np.full((2, 64), 100000, dtype=np.float32))
        np.testing.assert_array_equal(self.model.mean, mean)
        np.testing.assert_array_equal(self.model.scale, scale)

    def test_invalid_input_and_unfitted_model_rejected(self):
        with self.assertRaises(ValueError):
            LogisticBaseline().predict_proba(self.features)
        for invalid in (np.zeros((2, 63)), np.zeros(64),
                        np.full((2, 64), np.nan)):
            with self.subTest(shape=np.shape(invalid)):
                with self.assertRaises(ValueError):
                    self.model.predict_proba(invalid)
        for invalid_target in (np.zeros(128), np.ones(127), np.full(128, 2)):
            with self.assertRaises(ValueError):
                LogisticBaseline().fit(self.features, invalid_target)

    def test_empty_batch_is_supported(self):
        self.assertEqual(
            self.model.predict_proba(np.empty((0, 64))).shape, (0,)
        )

    def test_tampered_numeric_arrays_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.npz"
            self.model.save(path)
            with np.load(path, allow_pickle=False) as archive:
                original = {key: archive[key].copy() for key in archive.files}
            changes = (
                ("format_version", np.asarray([99])),
                ("coef", np.zeros(63)),
                ("coef", np.full(64, np.nan)),
                ("scale", np.zeros(64)),
                ("class_labels", np.asarray([1, 0])),
                ("feature_names", original["feature_names"][::-1]),
                ("feature_mode", np.asarray(["full_url"])),
            )
            for name, value in changes:
                with self.subTest(field=name):
                    np.savez_compressed(path, **{**original, name: value})
                    with self.assertRaises(ValueError):
                        LogisticBaseline.load(path)

    def test_object_payload_not_loaded(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "baseline.npz"
            self.model.save(path)
            with np.load(path, allow_pickle=False) as archive:
                arrays = {key: archive[key].copy() for key in archive.files}
            arrays["config_json"] = np.asarray([{"unsafe": True}], dtype=object)
            np.savez_compressed(path, **arrays)
            with self.assertRaises(ValueError):
                LogisticBaseline.load(path)

    def test_hostname_invariance_without_network(self):
        probabilities = []
        with patch.object(socket, "getaddrinfo", side_effect=AssertionError):
            for url in (
                "https://example.com/", "http://www.example.com/a?x=1",
                "https://example.com:8443/path#section",
            ):
                _, features = domain_features(normalize_url(url))
                probabilities.append(float(self.model.predict_proba(
                    vectorize(features)[None, :]
                )[0]))
        self.assertEqual(len(set(probabilities)), 1)

    def test_cv_subset_uses_whole_training_groups(self):
        subset = select_cv_subset(self.groups, self.train)
        self.assertEqual(len(subset), 45000)
        self.assertEqual(len(np.unique(self.groups[subset])), 38235)
        self.assertFalse(set(subset) & set(self.excluded))
        selected_groups = set(self.groups[subset])
        expected = self.train[
            np.isin(self.groups[self.train], list(selected_groups))
        ]
        np.testing.assert_array_equal(subset, expected)
        for fit, score in GroupKFold(n_splits=3).split(
            subset, groups=self.groups[subset]
        ):
            self.assertFalse(
                set(self.groups[subset[fit]]) & set(self.groups[subset[score]])
            )

    def test_protocol_supports_data_only_workspace(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            fill_data_workspace(workspace)
            result = prepare_protocol(workspace)
            self.assertEqual(result["cv"]["subset_rows"], 3)
            self.assertFalse((workspace / "src").exists())
            self.assertEqual(
                set(result["source_sha256"]),
                {"baseline.py", "compare_algorithms.py"},
            )

    def test_existing_protocol_and_results_are_not_rewritten_by_plan(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            fill_data_workspace(workspace)
            first = prepare_protocol(workspace)
            path = workspace / "experiments/algorithm_comparison_protocol.json"
            original = path.read_bytes()
            result_path = workspace / "experiments/algorithm_comparison.json"
            result_path.write_text('{"old_result": true}', encoding="utf-8")
            self.assertEqual(prepare_protocol(workspace), first)
            self.assertEqual(path.read_bytes(), original)
            self.assertEqual(
                result_path.read_text(encoding="utf-8"), '{"old_result": true}'
            )

    def test_changed_parameters_require_explicit_full_rerun(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            fill_data_workspace(workspace)
            prepare_protocol(workspace)
            path = workspace / "experiments/algorithm_comparison_protocol.json"
            original = path.read_bytes()
            with patch.dict(DEFAULT_CONFIG, {"alpha": 2.0}):
                with self.assertRaises(ValueError):
                    prepare_protocol(workspace)
            self.assertEqual(path.read_bytes(), original)

    def test_existing_results_require_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            fill_data_workspace(workspace)
            (workspace / "experiments/algorithm_comparison.json").write_text(
                "{}", encoding="utf-8"
            )
            with self.assertRaises(FileExistsError):
                compare(workspace)

    def test_failed_rerun_keeps_original_protocol_weights_and_results(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            fill_data_workspace(workspace)
            prepare_protocol(workspace)
            model_path = workspace / "models" / f"{MODEL_ID}.npz"
            model_path.write_bytes(b"old-model")
            result_path = workspace / "experiments/algorithm_comparison.json"
            result_path.write_text('{"old_result": true}', encoding="utf-8")
            protected = [
                model_path, result_path,
                workspace / "experiments/algorithm_comparison_protocol.json",
            ]
            before = {path: path.read_bytes() for path in protected}
            with patch(
                "src.ml.compare_algorithms._compare_impl",
                side_effect=RuntimeError("Искусственный сбой вычислений"),
            ):
                with self.assertRaises(RuntimeError):
                    compare(workspace, overwrite=True)
            self.assertEqual(
                before, {path: path.read_bytes() for path in protected}
            )

    def test_successful_full_rerun_publishes_new_bundle(self):
        with tempfile.TemporaryDirectory() as folder:
            workspace = Path(folder)
            fill_data_workspace(workspace)
            prepare_protocol(workspace)
            result_path = workspace / "experiments/algorithm_comparison.json"
            result_path.write_text('{"old_result": true}', encoding="utf-8")

            def finish(stage):
                self.assertNotEqual(stage, workspace)
                (stage / "experiments/algorithm_comparison.json").write_text(
                    '{"new_result": true}', encoding="utf-8"
                )
                (stage / "experiments/algorithm_comparison_protocol.json").write_text(
                    '{"new_protocol": true}', encoding="utf-8"
                )
                (stage / "models" / f"{MODEL_ID}.npz").write_bytes(b"new-model")
                return {"new_result": True}

            with patch("src.ml.compare_algorithms._compare_impl", finish):
                self.assertEqual(compare(workspace, overwrite=True),
                                 {"new_result": True})
            self.assertEqual(
                json.loads(result_path.read_text(encoding="utf-8")),
                {"new_result": True},
            )
            self.assertEqual(
                (workspace / "models" / f"{MODEL_ID}.npz").read_bytes(),
                b"new-model",
            )


if __name__ == "__main__":
    unittest.main()
