"""Проверки изоляции и воспроизводимости контролируемого удаления повторов."""
import json
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd

from src.ml.cleaning_experiment import (
    METRICS, SEEDS, SPLITS, assign_rows, freeze_protocol, paired_summary,
    usable_rows, validate_splits,
)
from src.ml.metrics import evaluate
from src.ml.network import DeepMLP
from src.ml.prepare import sha256


ROOT = Path(__file__).resolve().parents[1]


def small_fixture():
    urls = [f"https://site{number}.example/" for number in range(6)]
    raw = pd.DataFrame({"URL": urls + [urls[0], urls[2], "javascript:alert(1)",
                                     "https://conflict.example/", "https://conflict.example/"],
                        "label": [1, 0, 1, 0, 1, 0, 1, 1, 0, 0, 1]})
    usable, audit = usable_rows(raw)
    clean = usable.drop_duplicates("url").reset_index(drop=True)
    groups = np.array([f"site{number}.example" for number in range(6)])
    clean["group"] = groups
    y = clean["target"].to_numpy(dtype=np.int8)
    splits = {"train": np.array([0, 1]), "validation": np.array([2, 3]),
              "test": np.array([4, 5])}
    return usable, audit, clean, y, groups, splits


class CleaningDesignTests(unittest.TestCase):
    def test_invalid_and_conflicting_rows_are_excluded_but_repeats_remain(self):
        usable, audit, *_ = small_fixture()
        self.assertEqual(audit["invalid_rows"], 1)
        self.assertEqual(audit["conflicting_rows"], 2)
        self.assertEqual(audit["duplicate_rows"], 2)
        self.assertEqual(len(usable), 8)
        self.assertFalse(usable["url"].str.contains("conflict").any())
        self.assertEqual(usable.loc[usable["original_row"] == 1, "target"].item(), 1)

    def test_restored_train_never_receives_holdout_repeats(self):
        usable, _, clean, y, groups, splits = small_fixture()
        rows, audit = assign_rows(usable, clean, y, groups, splits)
        raw_train = rows.loc[rows["split"] == "train", "clean_row"].to_numpy()
        np.testing.assert_array_equal(raw_train, [0, 1, 0])
        self.assertEqual(audit["validation"]["raw_usable_rows"], 3)
        self.assertEqual(audit["validation"]["clean_rows"], 2)
        self.assertFalse(set(raw_train) & set(splits["validation"]))
        self.assertFalse(set(raw_train) & set(splits["test"]))

    def test_label_mismatch_is_rejected(self):
        usable, _, clean, y, groups, splits = small_fixture()
        usable.loc[0, "target"] = 1
        with self.assertRaisesRegex(ValueError, "метки расходятся"):
            assign_rows(usable, clean, y, groups, splits)

    def test_original_row_provenance_mismatch_is_rejected(self):
        usable, _, clean, y, groups, splits = small_fixture()
        clean.loc[0, "original_row"] = 100
        with self.assertRaisesRegex(ValueError, "первых вхождений"):
            assign_rows(usable, clean, y, groups, splits)

    def test_group_leak_is_rejected_without_shared_row_indices(self):
        _, _, _, y, groups, splits = small_fixture()
        groups[2] = groups[0]
        with self.assertRaisesRegex(ValueError, "Пересечение"):
            validate_splits(y, groups, splits)

    def test_missing_repeated_and_noninteger_split_indices_are_rejected(self):
        _, _, _, y, groups, original = small_fixture()
        for invalid in (np.array([4, 4, 5]), np.array([4]), np.array([4.0, 5.0])):
            with self.subTest(index=invalid.tolist()):
                splits = {**original, "test": invalid}
                with self.assertRaises(ValueError):
                    validate_splits(y, groups, splits)

    def test_fixed_protocol_cannot_be_silently_replaced(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "cleaning_protocol.json"
            original = freeze_protocol(path, {"seeds": [42], "metric": "AP"})
            digest = sha256(path)
            repeated = freeze_protocol(path, {"seeds": [42], "metric": "AP"})
            self.assertEqual(original, repeated)
            with self.assertRaisesRegex(ValueError, "Спецификация"):
                freeze_protocol(path, {"seeds": [99], "metric": "Accuracy"})
            self.assertEqual(sha256(path), digest)

    def test_all_seeds_including_negative_effects_enter_summary(self):
        runs = []
        differences = [-0.04, -0.02, 0.0, 0.02, 0.09]
        for seed, difference in zip(SEEDS, differences):
            for arm, value in (("raw", 0.5), ("clean", 0.5 + difference)):
                scores = {key: value for key in METRICS}
                runs.append({"seed": seed, "arm": arm,
                             "validation": scores, "test": scores})
        summary = paired_summary(runs)["test"]["pr_auc"]
        self.assertAlmostEqual(summary["paired_delta_mean"], 0.01)
        self.assertEqual(summary["positive_differences"], 2)
        self.assertEqual(summary["negative_differences"], 2)
        self.assertEqual(len(summary["paired_deltas"]), 5)


@unittest.skipUnless((ROOT / "experiments/cleaning_results.json").exists(),
                     "Артефакты полного эксперимента еще не сформированы")
class CleaningSavedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((ROOT / "experiments/cleaning_results.json").read_text(encoding="utf-8"))
        cls.protocol = json.loads((ROOT / "experiments/cleaning_protocol.json").read_text(encoding="utf-8"))

    def test_preregistered_protocol_and_all_pairs_are_present(self):
        result = self.results
        self.assertLess(datetime.fromisoformat(self.protocol["recorded_at_utc"]),
                        datetime.fromisoformat(result["first_fit_at_utc"]))
        self.assertEqual(result["protocol_sha256"], sha256(ROOT / "experiments/cleaning_protocol.json"))
        expected = {(seed, arm) for seed in SEEDS for arm in ("raw", "clean")}
        self.assertEqual({(item["seed"], item["arm"]) for item in result["runs"]}, expected)
        self.assertEqual(len(result["runs"]), 10)
        audit = result["data_audit"]
        self.assertEqual(audit["invalid_rows"], 10)
        self.assertEqual(audit["conflicting_rows"], 2)
        self.assertEqual(audit["duplicate_rows"], 897)
        self.assertEqual(audit["group_overlap"], 0)
        self.assertTrue(result["existing_artifacts_unchanged"])
        for name, digest in self.protocol["specification"]["input_sha256"].items():
            self.assertEqual(sha256(ROOT / name), digest, name)

    def test_saved_models_reproduce_all_validation_and_test_metrics_offline(self):
        from threadpoolctl import threadpool_limits
        with np.load(ROOT / "data/processed/domain_features.npz", allow_pickle=False) as data:
            x = data["x"]
        with np.load(ROOT / "data/processed/dataset.npz", allow_pickle=False) as data:
            y = data["y"]
            splits = {name: data[name] for name in SPLITS}
        with patch("socket.getaddrinfo", side_effect=AssertionError("Сеть запрещена")):
            with threadpool_limits(limits=2):
                for run in self.results["runs"]:
                    path = ROOT / run["model_file"]
                    self.assertEqual(sha256(path), run["model_sha256"])
                    model = DeepMLP.load(path)
                    for name in ("validation", "test"):
                        index = splits[name]
                        actual = evaluate(y[index], model.predict_proba(x[index]))
                        self.assertEqual(actual["confusion_matrix"], run[name]["confusion_matrix"])
                        for metric in METRICS:
                            self.assertAlmostEqual(actual[metric], run[name][metric], places=7)


if __name__ == "__main__":
    unittest.main()
