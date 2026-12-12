"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Проверки защиты внешнего эксперимента от пересечения, подмены и сетевых вызовов.
"""
import csv
import gzip
import json
import socket
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import tldextract

from src.ml.external_evaluate import (
    all_phiusiil_domains, clean_external, cohort_indices, forbid_network,
    freeze_protocol, registered_domain, run_evaluation, sha256, write_csv_gz, artifact_hashes,
)
from src.ml.inference import ModelService


class ExternalEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)

    def test_domain_exclusion_includes_invalid_original_urls(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "original.csv"
            with path.open("w", encoding="utf-8", newline="") as output:
                writer = csv.DictWriter(output, fieldnames=["URL", "Domain"])
                writer.writeheader()
                writer.writerows([
                    {"URL": "https://sub.alpha-example.com/path", "Domain": "sub.alpha-example.com"},
                    {"URL": "https://beta-example.org/a b", "Domain": "beta-example.org"},
                ])
            with forbid_network():
                domains, counts = all_phiusiil_domains(path, self.extractor)
            self.assertTrue({"alpha-example.com", "beta-example.org"}.issubset(domains))
            self.assertEqual(counts["strict_invalid_urls_included"], 1)
            self.assertEqual(counts["source_rows"], 2)

    def test_cleaning_accounts_every_row_and_excludes_all_conflicts(self):
        raw = [
            ("https://conflict-example.net/a", "0"),
            ("https://conflict-example.net/a", "1"),
            ("https://duplicate-example.org/", "0"),
            ("https://duplicate-example.org", "0"),
            ("https://sub.used-example.com/new", "1"),
            ("https://safe-example.net/a b", "0"),
            ("https://safe-example.net/", "2"),
            ("https://same-host-example.com/one", "0"),
            ("https://same-host-example.com/two", "1"),
        ]
        records = [{"source_row": i, "url": url, "label": label} for i, (url, label) in enumerate(raw)]
        kept, counts = clean_external(records, {"used-example.com"}, self.extractor)
        self.assertEqual([r["source_row"] for r in kept], [2, 7, 8])
        self.assertEqual(counts["conflicting_normalized_url_rows_removed"], 2)
        self.assertEqual(counts["duplicate_normalized_urls_removed"], 1)
        self.assertEqual(counts["phiusiil_domain_overlap_rows_removed"], 1)
        self.assertEqual(sum(v for k, v in counts.items() if k != "source_rows"), len(raw))

    def test_registered_domain_uses_icann_group_not_subdomain(self):
        with forbid_network():
            self.assertEqual(registered_domain("https://x.example.co.uk/a", self.extractor), "example.co.uk")
            self.assertEqual(registered_domain("https://y.example.co.uk/b", self.extractor), "example.co.uk")
            self.assertEqual(registered_domain("https://a.github.io/", self.extractor), "github.io")

    def test_cohorts_are_reproducible_balanced_and_one_per_domain(self):
        records = [{"source_row": i, "target": int(i >= 12), "registered_domain": f"g{i//2}.com"} for i in range(20)]
        one = cohort_indices(records, seed=7)
        two = cohort_indices(records, seed=7)
        for key in one:
            np.testing.assert_array_equal(one[key], two[key])
        self.assertEqual(len(one["balanced_urls"]), 16)
        self.assertEqual(sum(records[i]["target"] for i in one["balanced_urls"]), 8)
        groups = [records[i]["registered_domain"] for i in one["one_url_per_registered_domain"]]
        self.assertEqual(len(groups), len(set(groups)))
        self.assertEqual(len(groups), 10)

    def test_network_is_blocked_without_resolving_data_urls(self):
        with forbid_network():
            with self.assertRaises(RuntimeError):
                socket.getaddrinfo("example.invalid", 443)
            with self.assertRaises(RuntimeError):
                socket.create_connection(("example.invalid", 443))

    def test_gzip_is_reproducible(self):
        with tempfile.TemporaryDirectory() as directory:
            first, second = Path(directory) / "a.gz", Path(directory) / "b.gz"
            rows = [{"url": "https://example.com/", "target": 0}]
            write_csv_gz(first, rows, ["url", "target"])
            write_csv_gz(second, rows, ["url", "target"])
            self.assertEqual(sha256(first), sha256(second))

    def test_existing_protocol_cannot_be_overwritten(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "experiments").mkdir()
            path = root / "experiments/external_protocol.json"
            path.write_text("{}", encoding="utf-8")
            with self.assertRaises(FileExistsError):
                freeze_protocol(root)
            self.assertEqual(path.read_text(encoding="utf-8"), "{}")

    def test_changed_frozen_file_stops_before_model_loading(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "experiments").mkdir()
            (root / "experiments/external_protocol.json").write_text(json.dumps({"artifact_sha256": {"models/model3.npz": "before"}}), encoding="utf-8")
            with patch("src.ml.external_evaluate.artifact_hashes", return_value={"models/model3.npz": "after"}), patch("src.ml.external_evaluate.DeepMLP.load") as load:
                with self.assertRaises(ValueError):
                    run_evaluation(root)
                load.assert_not_called()

    def test_saved_external_results_with_independent_confusion_and_public_inference(self):
        root = Path(__file__).resolve().parents[1]
        result_path = root / "experiments/external_results.json"
        if not result_path.exists():
            self.skipTest("Внешний эксперимент пока не выполнен.")
        result = json.loads(result_path.read_text(encoding="utf-8"))
        protocol_path = root / "experiments/external_protocol.json"
        protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
        self.assertEqual(sha256(protocol_path), result["protocol_sha256"])
        self.assertEqual(artifact_hashes(root), protocol["artifact_sha256"])
        with gzip.open(root / "data/external/eligible_urls.csv.gz", "rt", encoding="utf-8", newline="") as source:
            rows = list(csv.DictReader(source))
        with gzip.open(root / "data/external/predictions_model3.csv.gz", "rt", encoding="utf-8", newline="") as source:
            predictions = list(csv.DictReader(source))
        self.assertEqual([r["source_row"] for r in rows], [r["source_row"] for r in predictions])
        y = np.asarray([int(r["target"]) for r in predictions])
        probability = np.asarray([float(r["probability"]) for r in predictions])
        predicted = probability >= .5
        self.assertTrue(np.all((probability >= 0) & (probability <= 1)))
        for row in rows:
            row["target"] = int(row["target"])
        for name, ids in cohort_indices(rows).items():
            actual, decision = y[ids], predicted[ids]
            tn = int(np.sum((actual == 0) & ~decision))
            fp = int(np.sum((actual == 0) & decision))
            fn = int(np.sum((actual == 1) & ~decision))
            tp = int(np.sum((actual == 1) & decision))
            saved = result["metrics"][name]
            self.assertEqual([[tn, fp], [fn, tp]], saved["confusion_matrix"])
            self.assertAlmostEqual((tn + tp) / len(ids), saved["accuracy"], places=12)
            self.assertAlmostEqual(tp / (tp + fn), saved["recall"], places=12)
            self.assertAlmostEqual(tp / (tp + fp), saved["precision"], places=12)
            self.assertAlmostEqual(2 * tp / (2 * tp + fp + fn), saved["f1"], places=12)
        with forbid_network():
            service = ModelService(root)
            sample = np.random.default_rng(20261212).choice(len(rows), size=64, replace=False)
            for i in sample:
                public = service.predict(rows[i]["url"], .5, "model3")
                self.assertAlmostEqual(public["probability"], probability[i], delta=1e-6)


if __name__ == "__main__":
    unittest.main()
