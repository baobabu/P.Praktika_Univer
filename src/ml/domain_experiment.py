"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Последующая инженерная проверка доменной модели без изменения исходных сетей.
"""
from __future__ import annotations

import json
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import precision_recall_curve, roc_curve

from .features import domain_features, vectorize
from .metrics import evaluate
from .network import DeepMLP
from .prepare import sha256
from .train import _cross_validation, _json, _plots


def train_domain_model(root: Path, run_cv: bool = True) -> dict:
    """Обучить фиксированную архитектуру; исходные модели 1 и 2 не изменять."""
    root = Path(root)
    start = time.perf_counter()
    out, model_dir = root / "experiments", root / "models"
    with np.load(root / "data/processed/dataset.npz", allow_pickle=False) as data:
        y, groups = data["y"], data["groups"]
        splits = {name: data[name] for name in ("train", "validation", "test")}
    cache = root / "data/processed/domain_features.npz"
    urls = pd.read_csv(root / "data/processed/url_features.csv.gz", usecols=["url"])["url"]
    if cache.exists():
        with np.load(cache, allow_pickle=False) as data:
            x = data["x"]
    else:
        x = np.empty((len(urls), 64), dtype=np.float32)
        for i, url in enumerate(urls):
            x[i] = vectorize(domain_features(url)[1])
            if i and i % 50000 == 0:
                print(f"Доменные признаки: {i}/{len(urls)}", flush=True)
        np.savez_compressed(cache, x=x)
    if len(x) != len(y):
        raise ValueError("Нарушено соответствие строк доменных признаков и меток.")
    config = {"id": "model3", "name": "Доменная модель без признаков формы URL", "hidden": [32, 16, 8], "epochs": 25, "learning_rate": .001, "l2": .0001, "feature_mode": "canonical_hostname"}
    cv = _cross_validation(x, y, groups, splits["train"], [config]) if run_cv else None
    model = DeepMLP([64, 32, 16, 8, 1], seed=42)
    print("ПОСЛЕДУЮЩИЙ ЭКСПЕРИМЕНТ model3: фиксированная доменная модель", flush=True)
    fitted = model.fit(x[splits["train"]], y[splits["train"]], x[splits["validation"]], y[splits["validation"]], epochs=25, batch_size=1024, learning_rate=.001, l2=.0001, patience=6)
    history = fitted.pop("history")
    result = {"config": config, "architecture": [64, 32, 16, 8, 1], "parameter_count": sum(w.size + b.size for w, b in zip(model.weights, model.biases)), "nonconstant_training_features": int((x[splits["train"]].std(axis=0) >= 1e-6).sum()), **fitted}
    probabilities = {}
    for name in ("train", "validation", "test"):
        probabilities[name] = model.predict_proba(x[splits[name]])
        result[name] = evaluate(y[splits[name]], probabilities[name])
    result["train_test_accuracy_gap"] = result["train"]["accuracy"] - result["test"]["accuracy"]
    result["validation_test_accuracy_gap"] = result["validation"]["accuracy"] - result["test"]["accuracy"]
    model.save(model_dir / "model3.npz")
    examples = ["https://docs.python.org/3/library/sqlite3.html", "https://docs.python.org/", "https://www.docs.python.org/", "https://numpy.org/doc/stable/", "https://numpy.org/", "https://www.numpy.org/", "https://example.com/a?x=1", "https://example.com/", "https://www.example.com/"]
    diagnostic_probes = []
    for url in examples:
        canonical, features = domain_features(url)
        probability = float(model.predict_proba(vectorize(features)[None, :])[0])
        diagnostic_probes.append({"url": url, "canonical": canonical, "probability": probability, "ground_truth": None, "network_requested": False})
    invariance = all(len({round(item["probability"], 10) for item in diagnostic_probes[i:i+3]}) == 1 for i in (0, 3, 6))
    if not invariance:
        raise AssertionError("Нарушена инвариантность доменной модели.")
    diagnostics = {"stage": "post-hoc engineering correction after original holdout results were inspected", "selection_reason_ru": "Устранение зависимости от www, схемы, пути и запроса; не максимизация метрики на уже просмотренном test.", "test_status_ru": "Повторно используемый диагностический набор; результат не является независимым подтверждением улучшения.", "configuration_search_performed": False, "original_models_retrained": False, "result": result, "cross_validation": cv, "variant_invariance_passed": invariance, "probes": diagnostic_probes, "total_seconds": time.perf_counter() - start, "completed_at_utc": datetime.now(timezone.utc).isoformat(), "domain_feature_sha256": sha256(cache)}
    _json(out / "diagnostic_model3.json", diagnostics)
    pd.DataFrame(history).to_csv(out / "model3_train_history.csv", index=False)
    fpr, tpr, _ = roc_curve(y[splits["test"]], probabilities["test"])
    precision, recall, _ = precision_recall_curve(y[splits["test"]], probabilities["test"])
    pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr}).to_csv(out / "model3_roc.csv", index=False)
    pd.DataFrame({"recall": recall, "precision": precision}).to_csv(out / "model3_pr.csv", index=False)
    test = pd.DataFrame({"url": urls.iloc[splits["test"]].to_numpy(), "group": groups[splits["test"]], "target": y[splits["test"]], "probability": probabilities["test"]})
    test["predicted"] = (test.probability >= .5).astype(int)
    errors = test[test.target != test.predicted].copy()
    errors["error_type"] = np.where(errors.target == 1, "false_negative", "false_positive")
    errors.to_csv(out / "model3_test_errors.csv", index=False)
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    metrics["models"]["model3"] = result
    metrics["engineering_default"] = "model3" if result["test"]["accuracy"] >= .70 and invariance else metrics["selection"]["selected_model"]
    metrics["model3_evaluation_status"] = diagnostics["test_status_ru"]
    metrics["model3_cross_validation"] = cv
    metrics["model3_total_seconds"] = diagnostics["total_seconds"]
    _json(out / "metrics.json", metrics)
    histories = json.loads((out / "train_history.json").read_text(encoding="utf-8"))
    histories["model3"] = history
    _json(out / "train_history.json", histories)
    metadata = json.loads((model_dir / "metadata.json").read_text(encoding="utf-8"))
    metadata["original_validation_selected_model"] = metrics["selection"]["selected_model"]
    metadata["selected_model"] = metrics["engineering_default"]
    metadata["model_version"] = "phiusiil-url-dlm-1.1"
    metadata["models"] = [item for item in metadata["models"] if item["id"] != "model3"]
    metadata["models"].append({"id": "model3", "name": config["name"], "architecture": result["architecture"], "file": "model3.npz", "test_accuracy": result["test"]["accuracy"], "feature_mode": "canonical_hostname", "evaluation_status": "post_hoc_diagnostic"})
    metadata["architecture"] = result["architecture"]
    metadata["test_metrics"] = result["test"]
    metadata["model3_evaluation_status"] = diagnostics["test_status_ru"]
    metadata["model_files_sha256"]["model3"] = sha256(model_dir / "model3.npz")
    metadata["limitations"].insert(0, "Доменная модель 3 добавлена после изучения исходного теста. Ее качество на этой же выборке носит диагностический характер; нужен новый независимый набор.")
    metadata["limitations"].insert(1, "Модель 3 не анализирует путь и параметры: разные страницы одного узла получают одинаковую оценку, включая потенциально взломанные страницы.")
    shutil.copyfile(model_dir / f"{metrics['engineering_default']}.npz", model_dir / "selected.npz")
    _json(model_dir / "metadata.json", metadata)
    _plots(out, metrics["models"], histories, None, None)
    print(json.dumps({"default": metrics["engineering_default"], "test": result["test"], "invariance": invariance, "probes": diagnostic_probes, "seconds": diagnostics["total_seconds"]}, ensure_ascii=False, indent=2), flush=True)
    return diagnostics


if __name__ == "__main__":
    train_domain_model(Path(__file__).resolve().parents[2])
