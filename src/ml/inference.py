"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Локальный прогноз по сохраненным весам; файлы и сеть не изменяются.
"""
from __future__ import annotations

import copy
import json
import math
from pathlib import Path

from .features import FEATURE_NAMES, extract_features, vectorize, domain_features
from .network import DeepMLP
from .research_catalog import extend_metadata


class ModelService:
    def __init__(self, root: Path):
        self.root = Path(root)
        with (self.root / "models" / "metadata.json").open(encoding="utf-8") as file:
            self._metadata = json.load(file)
        self._metadata = extend_metadata(self.root, self._metadata)
        self.model = DeepMLP.load(self.root / "models" / "selected.npz")
        self._models = {self._metadata["selected_model"]: self.model}
        if self._metadata["feature_names"] != list(FEATURE_NAMES):
            raise ValueError("Версия признаков не соответствует модели.")

    def predict(self, url: str, threshold: float = 0.5, model_name: str | None = None) -> dict:
        if isinstance(threshold, bool):
            raise ValueError("Порог должен быть числом от 0 до 1.")
        try:
            threshold = float(threshold)
        except (TypeError, ValueError) as exc:
            raise ValueError("Порог должен быть числом от 0 до 1.") from exc
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Порог должен быть числом от 0 до 1.")
        model_name = model_name or self._metadata["selected_model"]
        available = {item["id"] for item in self._metadata["models"]}
        if model_name not in available:
            raise ValueError("Неизвестная модель.")
        if model_name not in self._models:
            info = next(item for item in self._metadata["models"] if item["id"] == model_name)
            if info.get("algorithm") == "logistic_regression":
                from .baseline import LogisticBaseline
                loader = LogisticBaseline
            else:
                loader = DeepMLP
            self._models[model_name] = loader.load(self.root / "models" / f"{model_name}.npz")
        normalized, features = extract_features(url)
        model_info = next(item for item in self._metadata["models"] if item["id"] == model_name)
        feature_mode = model_info.get("feature_mode", "full_url")
        analyzed_representation = normalized
        if feature_mode == "canonical_hostname":
            analyzed_representation, features = domain_features(normalized)
        probability = float(self._models[model_name].predict_proba(vectorize(features)[None, :])[0])
        warnings = ["Анализируются только символы URL. Содержимое сайта, DNS и сертификат не проверяются.", "Оценка модели не гарантирует безопасность сайта."]
        if "://" not in url.strip():
            warnings.append("Для адреса без схемы добавлено https://.")
        if features["is_ip"]:
            warnings.append("Адрес использует IP вместо доменного имени.")
        if features["punycode"]:
            warnings.append("Домен содержит IDN/Punycode; проверьте его написание.")
        outside_legitimate_format = bool(feature_mode == "full_url" and (not features["www_prefix"] or not features["https"] or features["path_length"] > 1 or features["has_query"] or features["has_fragment"]))
        if outside_legitimate_format:
            warnings.append("URL отличается от формата легитимных примеров обучающей коллекции (HTTPS, www, корневой путь). Модель может уверенно ошибаться; результат требует независимой проверки.")
        if feature_mode == "canonical_hostname":
            warnings.append("Выбранная модель анализирует имя узла без www. Схема, порт, путь и параметры исключены, поэтому атаки в пути URL и взломанные страницы не различаются.")
        if abs(probability - threshold) < 0.1:
            warnings.append("Оценка близка к выбранному порогу классификации.")
        return {"url": url, "normalized_url": normalized, "label": "phishing" if probability >= threshold else "legitimate", "probability": probability, "features": features, "warnings": warnings, "model_version": self._metadata["model_version"], "model_name": model_name, "threshold": threshold, "outside_training_legitimate_format": outside_legitimate_format, "feature_mode": feature_mode, "analyzed_representation": analyzed_representation}

    def metadata(self) -> dict:
        return copy.deepcopy(self._metadata)

