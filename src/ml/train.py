"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Сравнение сетей: групповая кросс-валидация, выбор по валидации и тест.
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import sklearn
from sklearn.metrics import precision_recall_curve, roc_curve
from sklearn.model_selection import GroupKFold

from .features import FEATURE_NAMES, FEATURE_VERSION
from .metrics import evaluate
from .network import DeepMLP
from .prepare import sha256

CONFIGS = [
    {"id": "model1", "name": "Базовая глубокая сеть", "hidden": [32, 16, 8], "epochs": 25, "learning_rate": .001, "l2": .0001},
    {"id": "model2", "name": "Расширенная глубокая сеть", "hidden": [96, 48, 24], "epochs": 35, "learning_rate": .0007, "l2": .0003},
]

FEATURE_NAMES_RU = {
    "url_length": "Длина URL", "host_length": "Длина имени узла", "path_length": "Длина пути", "query_length": "Длина строки запроса", "fragment_length": "Длина фрагмента", "https": "Схема HTTPS", "is_ip": "IP вместо домена", "explicit_port": "Явно заданный порт", "host_labels": "Число частей домена", "max_host_label_length": "Максимальная длина части домена", "mean_host_label_length": "Средняя длина части домена", "suffix_length": "Длина доменной зоны", "punycode": "Наличие Punycode", "host_digit_ratio": "Доля цифр в домене", "host_hyphen_ratio": "Доля дефисов в домене", "url_digit_ratio": "Доля цифр в URL", "url_letter_ratio": "Доля букв в URL", "url_upper_ratio": "Доля заглавных букв", "url_nonascii_ratio": "Доля символов вне ASCII", "host_entropy": "Энтропия домена", "path_entropy": "Энтропия пути", "query_entropy": "Энтропия запроса", "url_entropy": "Энтропия URL", "path_depth": "Глубина пути", "query_parameters": "Число параметров", "has_fragment": "Наличие фрагмента", "has_query": "Наличие запроса", "double_slash_path": "Двойная косая черта в пути", "embedded_http": "HTTP внутри пути или запроса", "encoded_characters": "Число кодированных символов", "longest_digit_run": "Наибольшая последовательность цифр", "longest_alpha_run": "Наибольшая последовательность букв", "host_vowel_ratio": "Доля гласных в домене", "host_unique_ratio": "Доля уникальных символов домена", "host_suspicious_words": "Служебные слова в домене", "path_suspicious_words": "Служебные слова в пути", "extension_html": "Расширение HTML", "extension_script": "Расширение серверного сценария", "extension_archive": "Расширение архива или приложения", "www_prefix": "Префикс www",
}
for _name, _symbol in [("dot", "."), ("hyphen", "-"), ("underscore", "_"), ("slash", "/"), ("question", "?"), ("equals", "="), ("ampersand", "&"), ("percent", "%"), ("at", "@"), ("tilde", "~"), ("semicolon", ";"), ("colon", ":")]:
    FEATURE_NAMES_RU[f"count_{_name}"] = f"Число символов {_symbol}"
for _name in FEATURE_NAMES:
    if _name.startswith("suffix_"):
        FEATURE_NAMES_RU[_name] = "Доменная зона ." + _name[7:]


def _json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _cross_validation(x, y, groups, train_index, configs) -> dict:
    # Подвыборка выбирается по доменным группам до обучения моделей кросс-валидации.
    rng = np.random.default_rng(42)
    unique_groups = np.unique(groups[train_index])
    rng.shuffle(unique_groups)
    group_sizes = pd.Series(groups[train_index]).value_counts()
    selected, count = [], 0
    for group in unique_groups:
        selected.append(group)
        count += int(group_sizes[group])
        if count >= 45000:
            break
    subset = train_index[np.isin(groups[train_index], selected)]
    cv = GroupKFold(n_splits=3)
    result = {"method": "3-fold GroupKFold on a preselected training-only domain-group subset", "subset_rows": len(subset), "subset_groups": len(selected), "seed": 42, "epochs_per_fold": 8, "note": "Reduced-budget exploratory comparison; no holdout validation or test rows used. Each fold fits its own scaler. Early stopping uses that fold validation.", "models": {}}
    for config in configs:
        folds = []
        for fold, (ci, vi) in enumerate(cv.split(subset, y[subset], groups[subset]), start=1):
            fit_index, score_index = subset[ci], subset[vi]
            model = DeepMLP([x.shape[1], *config["hidden"], 1], seed=42 + fold)
            print(f"Кросс-валидация {config['id']}, блок={fold}", flush=True)
            fitted = model.fit(x[fit_index], y[fit_index], x[score_index], y[score_index], epochs=8, batch_size=1024, learning_rate=config["learning_rate"], l2=config["l2"], patience=3)
            metrics = evaluate(y[score_index], model.predict_proba(x[score_index]))
            folds.append({"fold": fold, "training_rows": len(fit_index), "validation_rows": len(score_index), "best_epoch": fitted["best_epoch"], "training_seconds": fitted["training_seconds"], "metrics": metrics})
        mean = {key: float(np.mean([item["metrics"][key] for item in folds])) for key in ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")}
        std = {key: float(np.std([item["metrics"][key] for item in folds], ddof=1)) for key in mean}
        result["models"][config["id"]] = {"folds": folds, "mean": mean, "std": std}
    return result


def _plots(out: Path, results, histories, probabilities, y_test):
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.3))
    for name, history in histories.items():
        epochs = [item["epoch"] for item in history]
        display_name = "Модель " + name[-1]
        axes[0].plot(epochs, [item["train_loss"] for item in history], label=display_name + ": обучение")
        axes[0].plot(epochs, [item["validation_loss"] for item in history], "--", label=display_name + ": валидация")
        axes[1].plot(epochs, [item["validation_accuracy"] for item in history], label=display_name)
    axes[0].set(xlabel="Эпоха", ylabel="Бинарная кросс-энтропия", title="Изменение функции потерь")
    axes[1].set(xlabel="Эпоха", ylabel="Доля верных ответов", title="Доля верных ответов на валидации")
    for ax in axes:
        ax.grid(alpha=.25)
        ax.legend()
    fig.tight_layout()
    fig.savefig(out / "training_history.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.4))
    for name in results:
        if probabilities is not None:
            probability = probabilities[name]
            fpr, tpr, _ = roc_curve(y_test, probability)
            precision, recall, _ = precision_recall_curve(y_test, probability)
            pd.DataFrame({"false_positive_rate": fpr, "true_positive_rate": tpr}).to_csv(out / f"{name}_roc.csv", index=False)
            pd.DataFrame({"recall": recall, "precision": precision}).to_csv(out / f"{name}_pr.csv", index=False)
        else:
            roc = pd.read_csv(out / f"{name}_roc.csv")
            pr = pd.read_csv(out / f"{name}_pr.csv")
            fpr, tpr = roc.false_positive_rate, roc.true_positive_rate
            recall, precision = pr.recall, pr.precision
        display_name = "Модель " + name[-1]
        axes[0].plot(fpr, tpr, label=f"{display_name}: {results[name]['test']['roc_auc']:.4f}")
        axes[1].plot(recall, precision, label=f"{display_name}: {results[name]['test']['pr_auc']:.4f}")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=.4)
    axes[0].set(xlabel="Доля ложных срабатываний", ylabel="Полнота фишинга", title="ROC на тестовой части набора")
    axes[1].set(xlabel="Полнота фишинга", ylabel="Точность фишинга", title="Точность–полнота на тестовой выборке")
    for ax in axes:
        ax.legend()
        ax.grid(alpha=.25)
    if "model3" in results:
        fig.text(.5, .012, "Модель 3: последующая диагностика на уже просмотренной тестовой части", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04 if "model3" in results else 0, 1, 1))
    fig.savefig(out / "roc_pr.png", dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(1, len(results), figsize=(4.6 * len(results), 4.5))
    for ax, name in zip(axes, results):
        matrix = np.asarray(results[name]["test"]["confusion_matrix"])
        ax.imshow(matrix, cmap="Blues")
        for (i, j), value in np.ndenumerate(matrix):
            ax.text(j, i, str(value), ha="center", va="center", color="white" if value > matrix.max() / 2 else "black", fontsize=12)
        ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["Легитимный", "Фишинг"], yticklabels=["Легитимный", "Фишинг"], xlabel="Предсказанный класс", ylabel="Истинный класс", title="Модель " + name[-1])
    fig.suptitle("Матрицы ошибок на тестовой выборке, порог 0,5")
    if "model3" in results:
        fig.text(.5, .012, "Модель 3: последующая диагностика на уже просмотренной тестовой части", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, .04 if "model3" in results else 0, 1, 1))
    fig.savefig(out / "confusion_matrix.png", dpi=160)
    plt.close(fig)


def train(root: Path, run_cv: bool = True) -> dict:
    root = Path(root)
    dataset_path = root / "data" / "processed" / "dataset.npz"
    if not dataset_path.is_file():
        raise ValueError("Сначала подготовьте набор данных командой python -m src.ml.prepare.")
    start = time.perf_counter()
    model_dir, out = root / "models", root / "experiments"
    model_dir.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with np.load(dataset_path, allow_pickle=False) as data:
        x, y = data["x"], data["y"]
        groups = data["groups"]
        splits = {name: data[name] for name in ("train", "validation", "test")}
    if not np.isfinite(x).all():
        raise ValueError("Признаки содержат нечисловые значения.")
    manifest = json.loads((root / "data" / "manifest.json").read_text(encoding="utf-8"))
    cv_path = out / "cross_validation.json"
    cv = _cross_validation(x, y, groups, splits["train"], CONFIGS) if run_cv else None
    if cv is not None:
        _json(cv_path, cv)
    results, histories, trained = {}, {}, {}
    for config in CONFIGS:
        print(f"Финальное обучение {config['id']}, архитектура={config['hidden']}", flush=True)
        model = DeepMLP([x.shape[1], *config["hidden"], 1], seed=42)
        fitted = model.fit(x[splits["train"]], y[splits["train"]], x[splits["validation"]], y[splits["validation"]], epochs=config["epochs"], batch_size=1024, learning_rate=config["learning_rate"], l2=config["l2"], patience=6)
        histories[config["id"]] = fitted.pop("history")
        pd.DataFrame(histories[config["id"]]).to_csv(out / f"{config['id']}_train_history.csv", index=False)
        result = {"config": config, "architecture": [x.shape[1], *config["hidden"], 1], "parameter_count": sum(w.size + b.size for w, b in zip(model.weights, model.biases)), **fitted}
        for name in ("train", "validation"):
            result[name] = evaluate(y[splits[name]], model.predict_proba(x[splits[name]]))
        results[config["id"]], trained[config["id"]] = result, model
        model.save(model_dir / f"{config['id']}.npz")
    # Выбор исходной модели зафиксирован до вычисления любых тестовых прогнозов.
    selected = max(results, key=lambda name: (results[name]["validation"]["pr_auc"], -results[name]["validation"]["log_loss"]))
    selection = {"selected_model": selected, "criterion": "highest validation average precision (PR-AUC); validation loss as tie breaker", "threshold": .5, "test_used_for_selection": False, "validation_scores": {key: value["validation"]["pr_auc"] for key, value in results.items()}}
    _json(out / "selection_before_test.json", selection)
    shutil.copyfile(model_dir / f"{selected}.npz", model_dir / "selected.npz")
    probabilities = {}
    for name, model in trained.items():
        probability = model.predict_proba(x[splits["test"]])
        probabilities[name] = probability
        results[name]["test"] = evaluate(y[splits["test"]], probability)
        results[name]["train_test_accuracy_gap"] = results[name]["train"]["accuracy"] - results[name]["test"]["accuracy"]
        results[name]["validation_test_accuracy_gap"] = results[name]["validation"]["accuracy"] - results[name]["test"]["accuracy"]
    metrics = {"dataset": "UCI PhiUSIIL", "task": "URL-only phishing classification", "seed": 42, "feature_count": len(FEATURE_NAMES), "positive_class": "phishing", "selection": selection, "splits": manifest["splits"], "cross_validation": cv, "models": results, "completed_at_utc": datetime.now(timezone.utc).isoformat(), "total_training_seconds": time.perf_counter() - start, "environment": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "sklearn": sklearn.__version__, "platform": platform.platform(), "cpu": platform.processor(), "logical_processors": os.cpu_count(), "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS", "не задано"), "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS", "не задано")}}
    _json(out / "metrics.json", metrics)
    _json(out / "train_history.json", histories)
    _plots(out, results, histories, probabilities, y[splits["test"]])
    test_frame = pd.read_csv(root / "data" / "processed" / "url_features.csv.gz", usecols=["original_row", "url", "group", "target", "split", "url_length", "https", "host_labels", "is_ip"])
    test_frame = test_frame.iloc[splits["test"]].copy()
    for name, probability in probabilities.items():
        test_frame[f"{name}_probability"] = probability
        test_frame[f"{name}_predicted"] = (probability >= .5).astype(int)
    error_mask = test_frame[f"{selected}_predicted"] != test_frame.target
    errors = test_frame.loc[error_mask].copy()
    # CSV сохраняет адреса как текст; они не открываются и не проверяются по сети.
    errors["error_type"] = np.where(errors.target == 1, "false_negative", "false_positive")
    errors.to_csv(out / "test_errors.csv", index=False)
    worst = errors.assign(confidence=np.where(errors.target == 1, 1 - errors[f"{selected}_probability"], errors[f"{selected}_probability"])).sort_values("confidence", ascending=False).head(30)
    worst.to_csv(out / "high_confidence_errors.csv", index=False)
    slices = []
    for dimension, values in (("https", [0, 1]), ("is_ip", [0, 1])):
        for value in values:
            mask = test_frame[dimension] == value
            if mask.any():
                slices.append({"slice": f"{dimension}={value}", "rows": int(mask.sum()), "errors": int((error_mask & mask).sum()), "accuracy": float((~error_mask[mask]).mean()), "phishing_rows": int(test_frame.loc[mask, "target"].sum())})
    _json(out / "error_analysis.json", {"selected_model": selected, "errors": len(errors), "false_negatives": int((errors.error_type == "false_negative").sum()), "false_positives": int((errors.error_type == "false_positive").sum()), "slices": slices, "raw_urls_visited": False})
    limitation = ["Оценка отражает только один публичный набор данных 2024 года; временное обобщение не проверено.", "Разделение по зарегистрированному домену уменьшает пересечение сайтов, но не исключает общих кампаний, шаблонов и источников сбора.", "HTTPS и длина URL могут отражать особенности сбора данных; высокая метрика не означает готовность к защите в промышленной среде.", "Содержимое страниц, DNS, WHOIS, сертификаты и репутация не используются; легитимный URL может вести на взломанную страницу.", "Выход sigmoid — оценка модели, специальная калибровка вероятностей не выполнялась.", "Тестовая выборка не применялась к обучению, ранней остановке и выбору модели. После получения тестовых метрик конфигурации не менялись.", "Использование модели не заменяет проверку специалистом; ложные пропуски и ложные срабатывания сохраняются."]
    metadata = {"model_version": "phiusiil-url-dlm-1.0", "selected_model": selected, "models": [{"id": config["id"], "name": config["name"], "architecture": results[config["id"]]["architecture"], "file": f"{config['id']}.npz", "test_accuracy": results[config["id"]]["test"]["accuracy"]} for config in CONFIGS], "feature_version": FEATURE_VERSION, "feature_names": list(FEATURE_NAMES), "feature_names_ru": FEATURE_NAMES_RU, "feature_count": len(FEATURE_NAMES), "label_names_ru": {"legitimate": "Легитимный", "phishing": "Фишинговый"}, "positive_class": "phishing", "default_threshold": .5, "architecture": results[selected]["architecture"], "test_metrics": results[selected]["test"], "dataset_source": manifest["source"], "dataset_license": manifest["license"], "dataset_sha256": manifest["csv_sha256"], "training_time_utc": metrics["completed_at_utc"], "limitations": limitation, "model_files_sha256": {name: sha256(model_dir / f"{name}.npz") for name in trained}}
    _json(model_dir / "metadata.json", metadata)
    rows = ["# Результаты эксперимента", "", f"Выбрана {selected} по PR-AUC на validation до открытия test.", "", "| Модель | Выборка | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in results.items():
        for split in ("train", "validation", "test"):
            r = result[split]
            rows.append(f"| {name} | {split} | {r['accuracy']:.6f} | {r['precision']:.6f} | {r['recall']:.6f} | {r['f1']:.6f} | {r['roc_auc']:.6f} | {r['pr_auc']:.6f} |")
    rows += ["", "Положительный класс — фишинг; порог 0,5. PR-AUC вычислена как average precision.", "", f"Полный цикл CV и финального обучения: {metrics['total_training_seconds']:.2f} с.", "", "## Ограничения", *["- " + item for item in limitation], "", "## Разрыв train/test"]
    rows += [f"- {name}: Accuracy(train) − Accuracy(test) = {value['train_test_accuracy_gap']:.6f}; это наблюдаемый разрыв, а не доказательство отсутствия переобучения." for name, value in results.items()]
    (out / "RESULTS.md").write_text("\n".join(rows), encoding="utf-8")
    print(json.dumps({"selected_model": selected, "seconds": metrics["total_training_seconds"], "test": {name: value["test"] for name, value in results.items()}}, ensure_ascii=False, indent=2), flush=True)
    # Полный пользовательский цикл включает последующую доменную конфигурацию.
    from .domain_experiment import train_domain_model
    from .analyze import analyze
    train_domain_model(root, run_cv=run_cv)
    analyze(root)
    return json.loads((out / "metrics.json").read_text(encoding="utf-8"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--skip-cv", action="store_true", help="Use only for an explicitly reduced rerun; initial experiment includes CV.")
    args = parser.parse_args()
    train(args.root, run_cv=not args.skip_cv)
