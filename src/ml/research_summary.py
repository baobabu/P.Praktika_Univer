"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Краткие представления дополнительных протоколов без повторного обучения.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


def load_summary(root: Path) -> dict:
    out = Path(root) / "experiments"
    result = {}
    path = out / "algorithm_comparison.json"
    if path.is_file():
        comparison = json.loads(path.read_text(encoding="utf-8"))
        result["algorithms"] = comparison
    path = out / "cleaning_results.json"
    if path.is_file():
        cleaning = json.loads(path.read_text(encoding="utf-8"))
        result["cleaning"] = {
            "conclusion": cleaning["conclusion_ru"],
            "summary": cleaning["paired_summary"]["test"],
            "seeds": cleaning["seeds"],
        }
    path = out / "external_results.json"
    if path.is_file():
        external = json.loads(path.read_text(encoding="utf-8"))
        weights = Path(root) / "models/model3.npz"
        matches = weights.is_file() and hashlib.sha256(weights.read_bytes()).hexdigest() == external["model_sha256_before_and_after"]
        result["external"] = {"metrics": external["metrics"],
                              "summary": external["summary_ru"],
                              "model_matches": matches}
    return result
