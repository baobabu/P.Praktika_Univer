"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Фиксированное сравнение логистической регрессии и глубокой нейросети.
Общий набор доменных признаков; существующие модели не перезаписываются.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import shutil
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from sklearn.model_selection import GroupKFold

from .baseline import DEFAULT_CONFIG, FEATURE_MODE, MODEL_ID, LogisticBaseline
from .features import FEATURE_NAMES, domain_features, normalize_url, vectorize
from .metrics import evaluate
from .network import DeepMLP
from .prepare import sha256


SPLITS = ("train", "validation", "test")
SCORES = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
NN_CONFIG = {
    "architecture": [64, 32, 16, 8, 1],
    "epochs": 8,
    "batch_size": 1024,
    "learning_rate": 0.001,
    "l2": 0.0001,
    "patience": 9,
    "seed_rule": "42 + fold (fold=1,2,3)",
}
PROTECTED = (
    "data/manifest.json", "data/processed/dataset.npz",
    "data/processed/domain_features.npz", "models/model1.npz",
    "models/model2.npz", "models/model3.npz", "models/selected.npz",
    "experiments/metrics.json", "experiments/diagnostic_model3.json",
)
STATUS = (
    "Последующий диагностический эксперимент: исходный test уже изучался. "
    "Повторная оценка не является независимым подтверждением качества."
)


def _json(path: Path, value) -> None:
    path.write_text(
        json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8"
    )


def _index_hash(index: np.ndarray) -> str:
    return hashlib.sha256(
        np.asarray(index, dtype="<i8").tobytes()
    ).hexdigest()


def select_cv_subset(groups, train_index, target_rows=45000) -> np.ndarray:
    """Повторить исходный отбор целых групп только из train, seed 42."""
    groups = np.asarray(groups)
    train_index = np.asarray(train_index, dtype=np.int64)
    unique = np.unique(groups[train_index])
    np.random.default_rng(42).shuffle(unique)
    counts = pd.Series(groups[train_index]).value_counts()
    selected, rows = [], 0
    for group in unique:
        selected.append(group)
        rows += int(counts[group])
        if rows >= target_rows:
            break
    return train_index[np.isin(groups[train_index], selected)]


def _load_data(root: Path):
    with np.load(
        root / "data/processed/dataset.npz", allow_pickle=False
    ) as archive:
        target = archive["y"]
        groups = archive["groups"]
        splits = {name: archive[name] for name in SPLITS}
    with np.load(
        root / "data/processed/domain_features.npz", allow_pickle=False
    ) as archive:
        features = archive["x"]
    if features.shape != (len(target), len(FEATURE_NAMES)):
        raise ValueError("Размер доменных признаков не соответствует меткам.")
    if not np.isfinite(features).all():
        raise ValueError("В доменных признаках найдены некорректные числа.")
    if set(np.unique(target).tolist()) != {0, 1}:
        raise ValueError("Нарушена бинарная разметка.")
    combined = np.concatenate(list(splits.values()))
    if not np.array_equal(np.sort(combined), np.arange(len(target))):
        raise ValueError("Разбиение должно покрывать все строки ровно один раз.")
    group_sets = {name: set(groups[index]) for name, index in splits.items()}
    for left, right in (("train", "validation"), ("train", "test"),
                        ("validation", "test")):
        if group_sets[left] & group_sets[right]:
            raise ValueError("Пересечение доменных групп между выборками.")
    return features, target, groups, splits


def _build_protocol(root: Path) -> tuple[dict, list]:
    """Подготовить спецификацию в памяти, не изменяя прежний протокол."""
    root = Path(root)
    out = root / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    _, target, groups, splits = _load_data(root)
    subset = select_cv_subset(groups, splits["train"])
    folds, assignment = [], []
    cv = GroupKFold(n_splits=3)
    for number, (fit, score) in enumerate(
        cv.split(subset, target[subset], groups[subset]), start=1
    ):
        fit_index, score_index = subset[fit], subset[score]
        if set(groups[fit_index]) & set(groups[score_index]):
            raise ValueError("Пересечение групп внутри CV.")
        folds.append({
            "fold": number,
            "fit_rows": len(fit_index),
            "score_rows": len(score_index),
            "fit_index_sha256": _index_hash(fit_index),
            "score_index_sha256": _index_hash(score_index),
            "group_overlap": 0,
        })
        assignment.extend({
            "dataset_index": int(index),
            "registered_domain": str(groups[index]),
            "score_fold": number,
        } for index in score_index)
    protocol = {
        "schema_version": 1,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status_ru": STATUS,
        "parameters_fixed_before_this_run": True,
        "hyperparameter_search": False,
        "threshold": 0.5,
        "positive_class": "phishing",
        "feature_mode": FEATURE_MODE,
        "feature_names": list(FEATURE_NAMES),
        "preprocessing_ru": (
            "Одинаковые 64 признака канонического имени узла. На каждом "
            "fit собственные mean/std float32 по fit-строкам, scale<1e-6 "
            "заменяется на 1; ограничение [-8,8]."
        ),
        "logistic_config": dict(DEFAULT_CONFIG),
        "neural_cv_config": dict(NN_CONFIG),
        "cv": {
            "method": "GroupKFold(n_splits=3, shuffle=False)",
            "subset_rows": len(subset),
            "subset_groups": len(np.unique(groups[subset])),
            "subset_index_sha256": _index_hash(subset),
            "source": "train only; whole groups shuffled with seed 42",
            "primary_metric": "average_precision (pr_auc)",
            "folds": folds,
            "neural_monitor_ru": (
                "Все 8 эпох используют только обучающий блок. В аргумент "
                "мониторинга DeepMLP передается тот же обучающий блок; "
                "patience=9 исключает раннюю остановку. Возвращается эпоха "
                "с минимальной обучающей BCE. Внешний блок используется "
                "один раз для оценки. Это не прежняя история model3 с "
                "остановкой по отдельной validation."
            ),
            "budget_ru": (
                "Бюджеты алгоритмов различны: регрессия до tol/max_iter, "
                "сеть 8 эпох. Это ограниченное сравнение фиксированных "
                "конфигураций, а не исчерпывающий поиск лучшего алгоритма."
            ),
        },
        "final_fit_ru": (
            "Регрессия обучается на всем train; validation/test в fit "
            "не передаются. Нейросеть — сохраненная model3 с прежними "
            "метриками, без повторного обучения и перезаписи."
        ),
        "selection_rule_ru": (
            "Результаты описательные. Замена основной модели не выполняется; "
            "выбор по test, подбор параметров и порога не проводятся."
        ),
        "split_rows": {name: len(index) for name, index in splits.items()},
        "split_index_sha256": {
            name: _index_hash(index) for name, index in splits.items()
        },
        "protected_sha256": {name: sha256(root / name) for name in PROTECTED},
        "source_sha256": {
            name: sha256(Path(__file__).parent / name)
            for name in ("baseline.py", "compare_algorithms.py")
        },
        "environment": {
            "python": platform.python_version(),
            "numpy": np.__version__, "sklearn": sklearn.__version__,
            "platform": platform.platform(), "processor": platform.processor(),
            "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        },
    }
    return protocol, assignment


def prepare_protocol(root: Path) -> dict:
    """Создать протокол либо вернуть совместимый прежний без перезаписи.

Дата, исходники и среда прежнего запуска сохраняются как происхождение
того запуска. Они не объявляются сведениями о новом обучении. Новые
результаты создаются только compare(), при замене требуется overwrite.
"""
    root = Path(root)
    candidate, assignment = _build_protocol(root)
    out = root / "experiments"
    path = out / "algorithm_comparison_protocol.json"
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        provenance = {"created_at_utc", "source_sha256", "environment"}

        def comparable(value):
            return {
                key: item for key, item in value.items()
                if key not in provenance
            }
        if comparable(saved) != comparable(candidate):
            raise ValueError(
                "Параметры или исходные артефакты отличаются от протокола. "
                "Для нового полного запуска используйте compare(..., "
                "overwrite=True); plan-only не заменяет протокол."
            )
        return saved
    if (out / "algorithm_comparison.json").exists():
        raise ValueError(
            "Результаты существуют без протокола; необходим полный "
            "повторный запуск с overwrite=True."
        )
    pd.DataFrame(assignment).sort_values("dataset_index").to_csv(
        out / "algorithm_comparison_folds.csv", index=False
    )
    _json(path, candidate)
    return candidate


def _cross_validate(features, target, groups, train_index) -> dict:
    subset = select_cv_subset(groups, train_index)
    result = {MODEL_ID: [], "model3_architecture": []}
    splitter = GroupKFold(n_splits=3)
    for fold, (fit, score) in enumerate(
        splitter.split(subset, target[subset], groups[subset]), start=1
    ):
        fit_index, score_index = subset[fit], subset[score]
        x_fit, y_fit = features[fit_index], target[fit_index]
        print(f"Сравнение алгоритмов: блок {fold}/3", flush=True)
        logistic = LogisticBaseline()
        logistic_fit = logistic.fit(x_fit, y_fit)
        neural = DeepMLP(NN_CONFIG["architecture"], seed=42 + fold)
        neural_fit = neural.fit(
            x_fit, y_fit, x_fit, y_fit,
            epochs=8, batch_size=1024, learning_rate=0.001,
            l2=0.0001, patience=9,
        )
        neural_fit["history"] = [
            {
                "epoch": row["epoch"], "minibatch_train_loss": row["train_loss"],
                "full_train_loss": row["validation_loss"],
                "full_train_accuracy": row["validation_accuracy"],
                "seconds": row["seconds"],
            } for row in neural_fit["history"]
        ]
        neural_fit["best_training_loss"] = neural_fit.pop("best_validation_loss")
        if not (np.array_equal(logistic.mean, neural.mean)
                and np.array_equal(logistic.scale, neural.scale)):
            raise AssertionError("Стандартизация алгоритмов различается.")
        for name, model, fitted in (
            (MODEL_ID, logistic, logistic_fit),
            ("model3_architecture", neural, neural_fit),
        ):
            scored = evaluate(
                target[score_index], model.predict_proba(features[score_index])
            )
            result[name].append({
                "fold": fold, "training_rows": len(fit_index),
                "validation_rows": len(score_index),
                "fit_index_sha256": _index_hash(fit_index),
                "score_index_sha256": _index_hash(score_index),
                "fit": fitted, "metrics": scored,
            })
    return {
        name: {
            "folds": rows,
            "mean": {
                key: float(np.mean([row["metrics"][key] for row in rows]))
                for key in SCORES
            },
            "std": {
                key: float(np.std(
                    [row["metrics"][key] for row in rows], ddof=1
                )) for key in SCORES
            },
        } for name, rows in result.items()
    }


def _outputs(root: Path, result: dict, model: LogisticBaseline) -> None:
    """Сохранить отдельные таблицы, график и проверяемую сводку."""
    import matplotlib
    matplotlib.use("Agg")
    from matplotlib import pyplot as plt

    out = root / "experiments"
    rows = []
    for name, values in result["final"].items():
        for split in SPLITS:
            rows.append({"model": name, "split": split, **values[split]})
    pd.DataFrame(rows).drop(columns=["confusion_matrix", "confusion_labels"]).to_csv(
        out / "algorithm_comparison_metrics.csv", index=False
    )
    cv_rows = []
    for name, values in result["cross_validation"].items():
        for fold in values["folds"]:
            cv_rows.append({
                "model": name, "fold": fold["fold"],
                "fit_seconds": fold["fit"]["training_seconds"],
                **{key: fold["metrics"][key] for key in SCORES},
            })
    pd.DataFrame(cv_rows).to_csv(
        out / "algorithm_comparison_cv.csv", index=False
    )
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 12}):
        fig, axis = plt.subplots(figsize=(6.6, 4.4))
        positions = np.arange(3)
        for offset, name, label, color in (
            (-0.18, MODEL_ID, "Логистическая регрессия", "#8495a4"),
            (0.18, "model3_architecture", "Глубокая нейросеть", "#28556b"),
        ):
            values = result["cross_validation"][name]
            metrics = ("accuracy", "f1", "pr_auc")
            axis.bar(
                positions + offset, [values["mean"][key] for key in metrics],
                width=0.34,
                yerr=[values["std"][key] for key in metrics],
                capsize=4, color=color, label=label,
            )
        axis.set_xticks(positions, ["Доля верных\nответов", "F1", "AP"])
        axis.set_ylim(0, 1)
        axis.set_ylabel("Среднее по трем блокам")
        axis.set_title("Сравнение на одинаковых доменных признаках")
        axis.legend(loc="lower center")
        axis.grid(axis="y", alpha=0.2)
        axis.set_axisbelow(True)
        fig.tight_layout()
        fig.savefig(out / "algorithm_comparison.png", dpi=300)
        plt.close(fig)
    labels = json.loads(
        (root / "models/metadata.json").read_text(encoding="utf-8")
    )["feature_names_ru"]
    pd.DataFrame({
        "feature": FEATURE_NAMES,
        "feature_ru": [labels[name] for name in FEATURE_NAMES],
        "coefficient": model.coef,
    }).to_csv(out / "algorithm_comparison_coefficients.csv", index=False)
    lines = [
        "# Сравнение алгоритмов на доменных признаках", "", STATUS, "",
        "Параметры, порядок признаков и разбиение зафиксированы до обучения "
        "этого baseline в algorithm_comparison_protocol.json. "
        "Существующие model1–3 не переобучались и не перезаписывались.", "",
        "Три блока GroupKFold на 45 000 train-only строках; одинаковый "
        "scaler по fit-части и clip[-8,8]. В CV сеть имеет бюджет 8 эпох, "
        "сохраняет лучшую обучающую BCE; внешний блок не управляет "
        "остановкой. Это отличается от прежнего CV и финального fit model3.",
        "", "| Алгоритм | CV F1 ± SD | CV AP ± SD |", "|---|---:|---:|",
    ]
    for name, label in ((MODEL_ID, "Логистическая регрессия"),
                        ("model3_architecture", "Глубокая нейросеть")):
        values = result["cross_validation"][name]
        mean, std = values["mean"], values["std"]
        lines.append(
            f"| {label} | {mean['f1']:.6f} ± {std['f1']:.6f} | "
            f"{mean['pr_auc']:.6f} ± {std['pr_auc']:.6f} |"
        )
    lines += [
        "", "| Модель / выборка | Accuracy | Precision | Recall | F1 | AP |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in rows:
        lines.append(
            f"| {row['model']} / {row['split']} | {row['accuracy']:.6f} | "
            f"{row['precision']:.6f} | {row['recall']:.6f} | "
            f"{row['f1']:.6f} | {row['pr_auc']:.6f} |"
        )
    fit = result["final"][MODEL_ID]["fit"]
    lines += [
        "", f"Финальный fit регрессии: {fit['training_seconds']:.4f} с, "
        f"{fit['iterations']} итераций; сходимость: {fit['converged']}.",
        "Нейросеть в итоговой таблице — сохраненная model3; ее прежний fit "
        f"занял {result['final']['model3']['training_seconds']:.4f} с. "
        "Порог всех таблиц — 0,5.", "",
        "Логистическая регрессия: p = sigmoid(z·w + b), 65 параметров. "
        "sklearn 1.10: mean(BCE) + alpha/(2n)·||w||², alpha=1; "
        "свободный член не регуляризуется. Решатель L-BFGS, tol=1e-6, "
        "max_iter=1000; веса классов не применяются.", "",
        "Это сравнение фиксированных конфигураций с разными вычислительными "
        "бюджетами. Три блока не доказывают статистическое превосходство. "
        "Инвариантность доменного представления не позволяет различать "
        "страницы одного узла. Для практического качества нужен новый "
        "независимый корпус. Основная модель приложения здесь не меняется.",
        "", "Документация алгоритма: "
        "https://scikit-learn.org/stable/modules/generated/"
        "sklearn.linear_model.LogisticRegression.html", "",
    ]
    (out / "algorithm_comparison.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def _compare_impl(root: Path) -> dict:
    """Рассчитать полный комплект внутри изолированного каталога."""
    root = Path(root)
    started = time.perf_counter()
    protocol = prepare_protocol(root)
    out = root / "experiments"
    protocol_hash = sha256(out / "algorithm_comparison_protocol.json")
    print(f"Протокол до обучения: SHA-256 {protocol_hash}", flush=True)
    features, target, groups, splits = _load_data(root)
    cv = _cross_validate(features, target, groups, splits["train"])
    baseline = LogisticBaseline()
    fitted = baseline.fit(features[splits["train"]], target[splits["train"]])
    model_path = root / "models" / f"{MODEL_ID}.npz"
    baseline.save(model_path)
    model_hash = sha256(model_path)
    _json(out / "algorithm_comparison_fitted.json", {
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
        "protocol_sha256": protocol_hash, "model_sha256": model_hash,
        "fit": fitted,
        "note_ru": "Веса сохранены до итогового расчета validation/test.",
    })
    final = {MODEL_ID: {"fit": fitted}}
    for split, index in splits.items():
        probability = baseline.predict_proba(features[index])
        final[MODEL_ID][split] = evaluate(target[index], probability)
        if split == "test":
            pd.DataFrame({
                "dataset_index": index, "target": target[index],
                "probability": probability,
                "predicted": (probability >= 0.5).astype(np.int8),
            }).to_csv(out / "algorithm_comparison_predictions.csv", index=False)
    original = json.loads(
        (root / "experiments/metrics.json").read_text(encoding="utf-8")
    )["models"]["model3"]
    final["model3"] = {split: original[split] for split in SPLITS}
    final["model3"]["reference_ru"] = (
        "Сохраненные результаты исходной model3; повторный fit не выполнялся."
    )
    final["model3"]["training_seconds"] = original["training_seconds"]
    final["model3"]["model_sha256"] = sha256(root / "models/model3.npz")
    restored = LogisticBaseline.load(model_path)
    probes = []
    for url in (
        "https://example.com/", "http://www.example.com/a?x=1",
        "https://example.com:8443/path#section",
    ):
        canonical, values = domain_features(normalize_url(url))
        probability = restored.predict_proba(vectorize(values)[None, :])[0]
        probes.append({
            "url": url, "canonical": canonical,
            "probability": float(probability), "network_requested": False,
        })
    invariance = len({row["probability"] for row in probes}) == 1
    if not invariance:
        raise AssertionError("Нарушена инвариантность доменного baseline.")
    unchanged = all(
        sha256(root / name) == digest
        for name, digest in protocol["protected_sha256"].items()
    )
    if not unchanged:
        raise AssertionError("За время сравнения изменились исходные артефакты.")
    result = {
        "schema_version": 1, "protocol_sha256": protocol_hash,
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "evaluation_status_ru": STATUS, "threshold": 0.5,
        "cross_validation": cv, "final": final,
        "variant_invariance_passed": invariance, "probes": probes,
        "original_artifacts_unchanged": unchanged,
        "total_seconds": time.perf_counter() - started,
    }
    _json(out / "algorithm_comparison.json", result)
    _json(out / "algorithm_comparison_manifest.json", {
        "schema_version": 1, "id": MODEL_ID,
        "name": "Логистическая регрессия по доменным признакам",
        "model_kind": "logistic_regression_binary",
        "model_version": "phiusiil-domain-logistic-1.0",
        "file": f"models/{MODEL_ID}.npz", "sha256": model_hash,
        "loader": "src.ml.baseline.LogisticBaseline.load",
        "predict_api": "predict_proba(x[n,64]) -> P(phishing)[n]",
        "feature_mode": FEATURE_MODE, "feature_names": list(FEATURE_NAMES),
        "class_labels": [0, 1], "positive_class": "phishing",
        "default_threshold": 0.5, "config": dict(DEFAULT_CONFIG),
        "npz_schema": {
            "format_version": "int16[1] = 1",
            "model_kind": "unicode[1] = logistic_regression_binary",
            "feature_mode": "unicode[1] = canonical_hostname",
            "feature_names": "unicode[64], exact feature order",
            "class_labels": "int8[2] = [0,1]",
            "mean": "float32[64]", "scale": "positive float32[64]",
            "coef": "float64[64]", "intercept": "float64[1]",
            "clip": "float64[2] = [-8,8]", "config_json": "unicode[1]",
        },
        "evaluation_status_ru": STATUS,
        "protocol_sha256": protocol_hash,
        "metrics_file": "experiments/algorithm_comparison.json",
    })
    _outputs(root, result, baseline)
    print(json.dumps({
        "cv": {name: value["mean"] for name, value in cv.items()},
        "baseline_fit": fitted, "baseline_test": final[MODEL_ID]["test"],
        "seconds": result["total_seconds"],
    }, ensure_ascii=False, indent=2), flush=True)
    return result


def compare(root: Path, *, overwrite: bool = False) -> dict:
    """Сравнить алгоритмы и опубликовать только завершенный результат.

Повторная замена требует явного overwrite=True. Расчет идет в отдельном
каталоге со снимками входных файлов. Ошибка вычислений сохраняет прежний
протокол, веса и результаты. Обновляются только артефакты сравнения.
"""
    root = Path(root).resolve()
    out = root / "experiments"
    out.mkdir(parents=True, exist_ok=True)
    model_path = root / "models" / f"{MODEL_ID}.npz"
    ready = model_path.exists() or (out / "algorithm_comparison.json").exists()
    if ready and not overwrite:
        raise FileExistsError(
            "Результаты сравнения уже существуют. Для полного повторного "
            "запуска укажите overwrite=True."
        )
    if not overwrite and (out / "algorithm_comparison_protocol.json").exists():
        prepare_protocol(root)
    original_hashes = {name: sha256(root / name) for name in PROTECTED}
    with tempfile.TemporaryDirectory(
        prefix=".algorithm_comparison_", dir=out
    ) as folder:
        stage = Path(folder).resolve()
        if not stage.is_relative_to(out.resolve()):
            raise ValueError("Временный каталог находится вне experiments.")
        for name in (*PROTECTED, "models/metadata.json"):
            destination = stage / name
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(root / name, destination)
        result = _compare_impl(stage)
        if any(sha256(root / name) != digest
               for name, digest in original_hashes.items()):
            raise RuntimeError("Исходные файлы изменились во время сравнения.")
        # Каждый файл публикуется заменой целого файла, без частичной записи.
        staged_outputs = sorted((stage / "experiments").glob(
            "algorithm_comparison*"
        ))
        for source in staged_outputs:
            if source.is_file():
                os.replace(source, out / source.name)
        os.replace(stage / "models" / f"{MODEL_ID}.npz", model_path)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Сравнение алгоритмов")
    parser.add_argument("--root", type=Path, default=Path(__file__).parents[2])
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    if arguments.plan_only and arguments.overwrite:
        parser.error("--overwrite допустим только для полного запуска.")
    if arguments.plan_only:
        prepare_protocol(arguments.root)
    else:
        compare(arguments.root, overwrite=arguments.overwrite)
