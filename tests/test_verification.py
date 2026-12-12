"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Проверки чувствительности аудита к повреждениям и ошибкам разметки.
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src.verification.checks import compare_metrics, independent_binary_metrics, validate_dataset, validate_schema, validate_weights
from src.verification.code_count import logical_lines


class VerificationTests(unittest.TestCase):
    def dataset(self):
        return {'x': np.ones((6, 2)), 'y': np.array([0, 1, 0, 1, 0, 1]), 'groups': np.array(['a', 'a', 'b', 'b', 'c', 'c']), 'train': np.array([0, 1]), 'validation': np.array([2, 3]), 'test': np.array([4, 5])}

    def test_group_leak_is_detected_even_without_row_overlap(self):
        data = self.dataset()
        validate_dataset(data, 2)
        data['groups'][4] = 'a'
        with self.assertRaisesRegex(AssertionError, 'Пересечение доменов'):
            validate_dataset(data, 2)

    def test_missing_duplicate_and_out_of_range_indexes(self):
        for values in ([4], [4, 4], [4, 6]):
            with self.subTest(values=values):
                data = self.dataset()
                data['test'] = np.array(values)
                with self.assertRaises(AssertionError):
                    validate_dataset(data, 2)

    def test_nonfinite_data_is_rejected(self):
        data = self.dataset()
        data['x'][0, 0] = np.nan
        with self.assertRaisesRegex(AssertionError, 'Нечисловые'):
            validate_dataset(data, 2)

    def test_independent_confusion_matrix_and_threshold_boundary(self):
        result = independent_binary_metrics([0, 0, 1, 1], [.1, .6, .2, .5])
        self.assertEqual(result['confusion_matrix'], [[1, 1], [1, 1]])
        self.assertEqual(result['accuracy'], .5)
        self.assertEqual(result['f1'], .5)
        with self.assertRaisesRegex(AssertionError, 'Вероятности'):
            independent_binary_metrics([0], [1.01])

    def test_metric_comparison_rejects_small_but_material_difference(self):
        compare_metrics({'f1': .7 + 1e-8}, {'f1': .7})
        with self.assertRaises(AssertionError):
            compare_metrics({'f1': .7 + 1e-4}, {'f1': .7})
        with self.assertRaises(AssertionError):
            compare_metrics({'f1': float('nan')}, {'f1': .7})

    def test_weights_shape_and_zero_scale(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'weights.npz'
            fields = {'sizes': np.array([2, 3, 1]), 'mean': np.zeros(2), 'scale': np.ones(2), 'seed': np.array([42]), 'w0': np.ones((2, 3)), 'b0': np.zeros((1, 3)), 'w1': np.ones((3, 1)), 'b1': np.zeros((1, 1))}
            np.savez(path, **fields)
            self.assertEqual(validate_weights(path, [2, 3, 1])['parameter_count'], 13)
            fields['scale'][0] = 0
            np.savez(path, **fields)
            with self.assertRaisesRegex(AssertionError, 'масштаб'):
                validate_weights(path, [2, 3, 1])

    def test_logical_count_excludes_docstrings_and_continuations(self):
        source = '\"\"\"Module text\"\"\"\n# comment\nx = (1 +\n 2)\ndef f():\n    \"\"\"Function text\"\"\"\n    y = 1; return y\n'
        self.assertEqual(logical_lines(source), 4)
        self.assertEqual(logical_lines('x = "ordinary string"\n'), 1)

    def test_schema_constraints_are_active_in_isolation(self):
        root = Path(__file__).resolve().parents[1]
        result = validate_schema(root / 'src/web/schema.sql')
        self.assertEqual(result['table_count'], 13)
        self.assertEqual(len(result['constraints_rejected_invalid_data']), 5)


if __name__ == '__main__':
    unittest.main()
