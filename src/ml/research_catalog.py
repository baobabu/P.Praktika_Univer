"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Подключение сохраненных исследовательских вариантов к общему интерфейсу.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from pathlib import Path

from .features import FEATURE_NAMES


def refresh_catalog(root: Path) -> dict:
    """Зафиксировать только известные сохраненные варианты и их контрольные суммы."""
    model_dir = Path(root) / "models"
    models = []
    baseline = model_dir / "baseline_logistic_domain.npz"
    if baseline.is_file():
        models.append({"id": baseline.stem, "name": "Логистическая регрессия по домену",
                       "algorithm": "logistic_regression", "parameter_count": 65})
    for path in sorted(model_dir.glob("cleaning_*_seed*.npz")):
        match = re.fullmatch(r"cleaning_(raw|clean)_seed(4[2-6])", path.stem)
        if match is None:
            continue
        stage, seed = match.groups()
        label = "с повторами" if stage == "raw" else "без повторов"
        models.append({"id": path.stem, "name": f"Проверка очистки: {label}, seed {seed}",
                       "algorithm": "deep_mlp", "architecture": [64, 32, 16, 8, 1],
                       "parameter_count": 2753})
    for item in models:
        path = model_dir / f"{item['id']}.npz"
        item.update(file=path.name, feature_mode="canonical_hostname",
                    evaluation_status="post_hoc_controlled_experiment",
                    sha256=hashlib.sha256(path.read_bytes()).hexdigest())
    catalog = {"version": 1, "feature_names": list(FEATURE_NAMES), "models": models}
    path = model_dir / "research_catalog.json"
    path.write_text(json.dumps(catalog, ensure_ascii=False, indent=2), encoding="utf-8")
    return catalog


def extend_metadata(root: Path, metadata: dict) -> dict:
    """Каталог дополняет исходные модели, не меняя основной вариант."""
    result = copy.deepcopy(metadata)
    path = Path(root) / "models" / "research_catalog.json"
    if not path.is_file():
        return result
    catalog = json.loads(path.read_text(encoding="utf-8"))
    if catalog["feature_names"] != result["feature_names"]:
        raise ValueError("Порядок признаков исследовательских моделей отличается.")
    known = {item["id"] for item in result["models"]}
    for item in catalog["models"]:
        name = item["id"]
        if not re.fullmatch(r"[a-z][a-z0-9_]*", name) or name in known:
            raise ValueError("Некорректный или повторный идентификатор модели.")
        if item.get("algorithm") not in ("logistic_regression", "deep_mlp"):
            raise ValueError("Неизвестный алгоритм исследовательской модели.")
        if item.get("feature_mode") != "canonical_hostname":
            raise ValueError("Неизвестный режим признаков исследовательской модели.")
        weights = Path(root) / "models" / f"{name}.npz"
        actual = hashlib.sha256(weights.read_bytes()).hexdigest()
        if actual != item["sha256"]:
            raise ValueError(f"Контрольная сумма модели {name} не совпадает.")
        result["models"].append(copy.deepcopy(item))
        known.add(name)
    result["research_catalog_version"] = catalog["version"]
    return result


if __name__ == "__main__":
    saved = refresh_catalog(Path(__file__).resolve().parents[2])
    print(f"Дополнительных сохраненных вариантов: {len(saved['models'])}")
