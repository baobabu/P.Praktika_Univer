"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Логистический baseline: обучение sklearn, безопасное применение NumPy.
Файл NPZ содержит только числовые массивы и строки; pickle не используется.
"""

from __future__ import annotations

import json
import time
import warnings
from pathlib import Path

import numpy as np

from .features import FEATURE_NAMES


DEFAULT_CONFIG = {
    "alpha": 1.0,
    "l1_ratio": 0.0,
    "solver": "lbfgs",
    "tol": 1e-6,
    "max_iter": 1000,
    "fit_intercept": True,
    "class_weight": None,
    "random_state": 42,
}
MODEL_ID = "baseline_logistic_domain"
FEATURE_MODE = "canonical_hostname"
FORMAT_VERSION = 1


class LogisticBaseline:
    """P(фишинг) = sigmoid(z @ coef + intercept), классы 0 и 1.

Стандартизация совпадает с DeepMLP: статистики float32 только по train,
почти постоянный масштаб заменяется единицей, затем clip[-8, 8].
Оптимизатор sklearn получает эти же значения, преобразованные в float64.
"""

    def __init__(self) -> None:
        self.config = dict(DEFAULT_CONFIG)
        self.mean = None
        self.scale = None
        self.coef = None
        self.intercept = None

    @staticmethod
    def _matrix(values) -> np.ndarray:
        """Проверить размерность и отсутствие NaN/бесконечностей."""
        try:
            matrix = np.asarray(values, dtype=np.float32)
        except (ValueError, TypeError) as exc:
            raise ValueError("Признаки должны быть числовой матрицей.") from exc
        if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError("Ожидается матрица с 64 столбцами признаков.")
        if not np.isfinite(matrix).all():
            raise ValueError("Признаки не должны содержать NaN или бесконечность.")
        return matrix

    def _require_fitted(self) -> None:
        if any(value is None for value in (
            self.mean, self.scale, self.coef, self.intercept
        )):
            raise ValueError("Логистическая модель еще не обучена.")

    def transform(self, values) -> np.ndarray:
        """Применить сохраненную стандартизацию, не изменяя ее параметры."""
        if self.mean is None or self.scale is None:
            raise ValueError("Параметры стандартизации отсутствуют.")
        matrix = self._matrix(values)
        scaled = np.clip((matrix - self.mean) / self.scale, -8, 8)
        return scaled.astype(np.float64)

    def predict_proba(self, values) -> np.ndarray:
        """Вернуть одномерный массив P(фишинг); сеть не используется."""
        self._require_fitted()
        logits = self.transform(values) @ self.coef + self.intercept[0]
        result = np.empty_like(logits)
        positive = logits >= 0
        result[positive] = 1.0 / (1.0 + np.exp(-logits[positive]))
        exponent = np.exp(logits[~positive])
        result[~positive] = exponent / (1.0 + exponent)
        return result

    def fit(self, x_train, y_train) -> dict:
        """Обучить фиксированный baseline только на переданных строках."""
        from sklearn.exceptions import ConvergenceWarning
        from sklearn.linear_model import LogisticRegression

        started = time.perf_counter()
        matrix = self._matrix(x_train)
        target = np.asarray(y_train)
        if target.ndim != 1 or len(target) != len(matrix) or not len(target):
            raise ValueError("Метки должны соответствовать строкам признаков.")
        if set(np.unique(target).tolist()) != {0, 1}:
            raise ValueError("Обучающая выборка должна содержать классы 0 и 1.")
        self.mean = matrix.mean(axis=0).astype(np.float32)
        self.scale = matrix.std(axis=0).astype(np.float32)
        self.scale[self.scale < 1e-6] = 1.0
        transformed = self.transform(matrix)
        estimator = LogisticRegression(**self.config)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            estimator.fit(transformed, target)
        if not np.array_equal(estimator.classes_, [0, 1]):
            raise ValueError("Нарушен ожидаемый порядок классов модели.")
        self.coef = np.asarray(estimator.coef_[0], dtype=np.float64)
        self.intercept = np.asarray(estimator.intercept_, dtype=np.float64)
        iterations = int(estimator.n_iter_[0])
        convergence = [
            str(item.message) for item in caught
            if issubclass(item.category, ConvergenceWarning)
        ]
        sample = matrix[:min(len(matrix), 2048)]
        reference = estimator.predict_proba(self.transform(sample))[:, 1]
        difference = float(np.max(np.abs(
            reference - self.predict_proba(sample)
        )))
        return {
            "training_seconds": time.perf_counter() - started,
            "iterations": iterations,
            "converged": not convergence,
            "warnings": convergence,
            "sklearn_probability_max_abs_difference": difference,
            "training_rows": len(matrix),
            "parameter_count": len(self.coef) + len(self.intercept),
        }

    def save(self, path: Path) -> None:
        """Сохранить веса, порядок признаков и явную версию схемы."""
        self._require_fitted()
        np.savez_compressed(
            Path(path),
            format_version=np.asarray([FORMAT_VERSION], dtype=np.int16),
            model_kind=np.asarray(["logistic_regression_binary"]),
            feature_mode=np.asarray([FEATURE_MODE]),
            feature_names=np.asarray(FEATURE_NAMES),
            class_labels=np.asarray([0, 1], dtype=np.int8),
            mean=self.mean,
            scale=self.scale,
            coef=self.coef,
            intercept=self.intercept,
            clip=np.asarray([-8.0, 8.0]),
            config_json=np.asarray([json.dumps(self.config, sort_keys=True)]),
        )

    @classmethod
    def load(cls, path: Path) -> "LogisticBaseline":
        """Загрузить проверенный NPZ без исполнения объектов Python."""
        expected = {
            "format_version", "model_kind", "feature_mode", "feature_names",
            "class_labels", "mean", "scale", "coef", "intercept", "clip",
            "config_json",
        }
        try:
            with np.load(Path(path), allow_pickle=False) as archive:
                if set(archive.files) != expected:
                    raise ValueError("Неверный набор полей NPZ-модели.")
                arrays = {key: archive[key].copy() for key in expected}
        except (OSError, KeyError, TypeError) as exc:
            raise ValueError("Не удалось прочитать NPZ-модель.") from exc
        if not np.array_equal(arrays["format_version"], [FORMAT_VERSION]):
            raise ValueError("Неизвестная версия формата модели.")
        if not np.array_equal(
            arrays["model_kind"], ["logistic_regression_binary"]
        ):
            raise ValueError("Неизвестный тип модели.")
        if not np.array_equal(arrays["feature_mode"], [FEATURE_MODE]):
            raise ValueError("Неподдерживаемый режим признаков.")
        if not np.array_equal(arrays["feature_names"], FEATURE_NAMES):
            raise ValueError("Порядок признаков модели не совпадает с кодом.")
        if not np.array_equal(arrays["class_labels"], [0, 1]):
            raise ValueError("Неверный порядок классов модели.")
        if not np.array_equal(arrays["clip"], [-8.0, 8.0]):
            raise ValueError("Неизвестный диапазон ограничения признаков.")
        dimensions = {"mean": 64, "scale": 64, "coef": 64, "intercept": 1}
        for key, length in dimensions.items():
            value = arrays[key]
            if value.shape != (length,) or value.dtype.kind not in "fiu":
                raise ValueError(f"Неверная размерность или тип массива {key}.")
            if not np.isfinite(value).all():
                raise ValueError(f"Массив {key} содержит некорректные числа.")
        if np.any(arrays["scale"] <= 0):
            raise ValueError("Масштабы признаков должны быть положительными.")
        try:
            config = json.loads(str(arrays["config_json"][0]))
        except (ValueError, IndexError, TypeError) as exc:
            raise ValueError("Неверное описание параметров модели.") from exc
        if config != DEFAULT_CONFIG:
            raise ValueError("Параметры файла не соответствуют протоколу.")
        model = cls()
        for key in dimensions:
            setattr(model, key, arrays[key])
        return model
