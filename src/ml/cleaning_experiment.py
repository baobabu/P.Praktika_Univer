"""Бочаров Вадим Сергеевич. Контролируемая проверка удаления повторов PhiUSIIL.

Новые результаты не заменяют основные модели и протоколы проекта. В обеих
ветвях исключаются некорректные URL и конфликтующие метки; меняется только
кратность валидных обучающих строк. Настройки фиксируются до первого fit.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import tldextract

from .features import FEATURE_NAMES, domain_features, normalize_url, vectorize
from .metrics import evaluate
from .network import DeepMLP
from .prepare import EXPECTED_CSV_SHA256, sha256


SEEDS = (42, 43, 44, 45, 46)
SPLITS = ("train", "validation", "test")
ARMS = ("raw", "clean")
METRICS = ("pr_auc", "accuracy", "balanced_accuracy", "precision", "recall",
           "f1", "roc_auc", "log_loss", "brier_score")
CONFIG = {
    "architecture": [64, 32, 16, 8, 1],
    "epochs": 25,
    "batch_size": 1024,
    "learning_rate": 0.001,
    "l2": 0.0001,
    "patience": 6,
    "threshold": 0.5,
}
PROTOCOL_VERSION = "dedup-paired-domain-v1"


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
                               allow_nan=False), encoding="utf-8")


def array_digest(values: np.ndarray) -> str:
    """Зафиксировать порядок, тип, форму и байты числового массива."""
    values = np.ascontiguousarray(values)
    digest = hashlib.sha256()
    digest.update(str(values.dtype).encode())
    digest.update(json.dumps(values.shape).encode())
    digest.update(values.tobytes())
    return digest.hexdigest()


def usable_rows(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Повторы сохраняются; испорченные и противоречивые примеры не обучают сеть."""
    records = []
    invalid = []
    for row_id, value, label in zip(raw.index, raw["URL"], raw["label"]):
        if label not in (0, 1):
            invalid.append({"original_row": int(row_id), "reason": "invalid label"})
            continue
        try:
            url = normalize_url(str(value))
        except ValueError as exc:
            invalid.append({"original_row": int(row_id), "reason": str(exc)})
            continue
        records.append({"original_row": int(row_id), "url": url,
                        "target": 1 - int(label)})
    valid = pd.DataFrame(records, columns=["original_row", "url", "target"])
    if valid.empty:
        raise ValueError("Нет пригодных исходных строк.")
    label_counts = valid.groupby("url")["target"].nunique()
    conflict_urls = set(label_counts[label_counts > 1].index)
    conflict_mask = valid["url"].isin(conflict_urls)
    conflict_ids = valid.loc[conflict_mask, "original_row"].astype(int).tolist()
    usable = valid.loc[~conflict_mask].copy().reset_index(drop=True)
    audit = {
        "source_rows": len(raw),
        "invalid_rows": len(invalid),
        "invalid_records": invalid,
        "conflicting_rows": len(conflict_ids),
        "conflicting_original_rows": conflict_ids,
        "usable_rows_before_dedup": len(usable),
        "unique_normalized_urls": int(usable["url"].nunique()),
        "duplicate_rows": int(usable.duplicated("url").sum()),
    }
    return usable, audit


def validate_splits(y: np.ndarray, groups: np.ndarray,
                    splits: dict[str, np.ndarray]) -> np.ndarray:
    """Группы и строки каждого holdout должны быть недоступны обучению."""
    if len(y) != len(groups) or not np.isin(y, [0, 1]).all():
        raise ValueError("Некорректные метки или длина массива доменов.")
    combined = []
    membership = np.full(len(y), "", dtype="U10")
    group_sets = {}
    for name in SPLITS:
        index = np.asarray(splits[name])
        if index.ndim != 1 or not np.issubdtype(index.dtype, np.integer):
            raise ValueError("Индексы разбиения должны быть целыми и одномерными.")
        if not len(index) or (index < 0).any() or (index >= len(y)).any():
            raise ValueError("Пустая выборка или индекс за ее границами.")
        if len(np.unique(y[index])) != 2:
            raise ValueError("В каждой выборке должны присутствовать два класса.")
        combined.extend(index.tolist())
        membership[index] = name
        group_sets[name] = set(groups[index])
    if len(combined) != len(y) or len(set(combined)) != len(y):
        raise ValueError("Разбиение пропускает строки или содержит повторы.")
    for left, right in (("train", "validation"), ("train", "test"),
                        ("validation", "test")):
        if group_sets[left] & group_sets[right]:
            raise ValueError("Пересечение зарегистрированных доменов между выборками.")
    return membership


def assign_rows(usable: pd.DataFrame, clean: pd.DataFrame,
                y: np.ndarray, groups: np.ndarray,
                splits: dict[str, np.ndarray]) -> tuple[pd.DataFrame, dict]:
    """Сопоставить каждую сырую строку существующему чистому примеру и группе."""
    membership = validate_splits(y, groups, splits)
    if len(clean) != len(y) or clean["url"].duplicated().any():
        raise ValueError("Чистый набор имеет неверную длину или повторяющиеся URL.")
    if not np.array_equal(clean["target"].to_numpy(), y):
        raise ValueError("Метки CSV и NPZ не совпадают.")
    if not np.array_equal(clean["group"].to_numpy(dtype=str), groups):
        raise ValueError("Доменные группы CSV и NPZ не совпадают.")
    first = usable.drop_duplicates("url", keep="first")
    if not np.array_equal(first["url"].to_numpy(), clean["url"].to_numpy()):
        raise ValueError("Нормализация и дедупликация не воспроизводят чистый набор.")
    if not np.array_equal(first["original_row"].to_numpy(),
                          clean["original_row"].to_numpy()):
        raise ValueError("Нарушена связь первых вхождений с исходными строками.")
    lookup = pd.Series(np.arange(len(clean)), index=clean["url"])
    mapping = usable["url"].map(lookup)
    if mapping.isna().any():
        raise ValueError("Исходный URL отсутствует в чистом наборе.")
    result = usable.copy()
    index = mapping.to_numpy(dtype=np.int64)
    if not np.array_equal(result["target"].to_numpy(), y[index]):
        raise ValueError("Исходные и чистые метки расходятся.")
    result["clean_row"] = index
    result["group"] = groups[index]
    result["split"] = membership[index]
    result["is_repeat"] = result.duplicated("url")
    raw_train = result.loc[result["split"] == "train", "clean_row"].to_numpy()
    if not np.array_equal(np.unique(raw_train), np.sort(splits["train"])):
        raise ValueError("Сырое обучение не соответствует тем же чистым train-строкам.")
    audit = {}
    for name in SPLITS:
        selected = result.loc[result["split"] == name]
        audit[name] = {
            "clean_rows": int(len(splits[name])),
            "raw_usable_rows": int(len(selected)),
            "repeat_rows": int(selected["is_repeat"].sum()),
            "groups": int(selected["group"].nunique()),
            "raw_phishing": int(selected["target"].sum()),
            "clean_phishing": int(y[splits[name]].sum()),
        }
    return result, audit


def load_experiment_data(root: Path) -> dict:
    raw_path = root / "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv"
    if sha256(raw_path) != EXPECTED_CSV_SHA256:
        raise ValueError("Не совпадает SHA-256 исходного CSV PhiUSIIL.")
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    clean_path = root / "data/processed/url_features.csv.gz"
    if sha256(clean_path) != manifest["feature_csv_sha256"]:
        raise ValueError("Не совпадает SHA-256 очищенного CSV.")
    clean = pd.read_csv(clean_path,
                        usecols=["original_row", "url", "group", "target", "split"])
    with np.load(root / "data/processed/dataset.npz", allow_pickle=False) as data:
        y, groups = data["y"].copy(), data["groups"].copy()
        splits = {name: data[name].copy() for name in SPLITS}
    with np.load(root / "data/processed/domain_features.npz", allow_pickle=False) as data:
        x = data["x"].copy()
    if x.shape != (len(y), len(FEATURE_NAMES)) or not np.isfinite(x).all():
        raise ValueError("Некорректная форма или значения доменных признаков.")
    raw = pd.read_csv(raw_path, usecols=["URL", "label"])
    usable, audit = usable_rows(raw)
    rows, split_audit = assign_rows(usable, clean, y, groups, splits)
    expected = {"source_rows": "source_rows", "invalid_rows": "invalid_rows",
                "conflicting_rows": "conflicting_label_rows_removed",
                "duplicate_rows": "duplicate_normalized_urls_removed",
                "unique_normalized_urls": "retained_rows"}
    if any(audit[left] != manifest[right] for left, right in expected.items()):
        raise ValueError("Баланс удаления строк не соответствует manifest.")
    membership = validate_splits(y, groups, splits)
    if not np.array_equal(clean["split"].to_numpy(), membership):
        raise ValueError("Принадлежность строк выборкам в CSV и NPZ расходится.")
    # PSL используется автономно. Пересчет групп всех строк защищает от тихой
    # подмены имени хоста его доменной группой при восстановлении повторов.
    extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None,
                                     include_psl_private_domains=False)
    for index, url in enumerate(clean["url"]):
        parsed = extractor(url)
        domain = parsed.top_domain_under_public_suffix or parsed.fqdn
        if not domain:
            from urllib.parse import urlsplit
            domain = urlsplit(url).hostname or ""
        if domain != groups[index]:
            raise ValueError("Пересчитанная доменная группа не совпала с сохраненной.")
    # Небольшая равномерная контрольная выборка проверяет именно порядок
    # признаков domain_features; исходный NPZ фиксируется хешем целиком.
    probes = np.linspace(0, len(y) - 1, min(257, len(y)), dtype=int)
    for index in probes:
        actual = vectorize(domain_features(clean.iloc[index]["url"])[1])
        if not np.array_equal(actual, x[index]):
            raise ValueError("Доменные признаки не воспроизводятся текущим кодом.")
    audit["splits"] = split_audit
    audit["group_overlap"] = 0
    audit["domain_groups_recomputed"] = len(clean)
    audit["live_feature_rows_checked"] = len(probes)
    return {"x": x, "y": y, "groups": groups, "splits": splits,
            "rows": rows, "audit": audit}


def protocol_specification(root: Path, data: dict) -> dict:
    relative_paths = [
        "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv", "data/manifest.json",
        "data/processed/dataset.npz", "data/processed/domain_features.npz",
        "data/processed/url_features.csv.gz", "src/ml/features.py",
        "src/ml/network.py", "src/ml/metrics.py", "src/ml/cleaning_experiment.py",
    ]
    return {
        "version": PROTOCOL_VERSION,
        "design": "paired fixed-configuration normalized-URL deduplication ablation",
        "seeds": list(SEEDS), "config": CONFIG,
        "feature_mode": "canonical_hostname",
        "parameter_count": 2753,
        "primary_metric": "test average precision (pr_auc in project protocol)",
        "primary_contrast": "clean minus raw; arithmetic mean of all five paired seeds",
        "positive_mean_rule": "mean paired test pr_auc difference > 0",
        "directional_consistency_rule": "all five paired test pr_auc differences > 0",
        "significance_claim": False,
        "early_stopping": "same clean validation set; minimum validation BCE; no test in fit",
        "normalizer": "same fitting algorithm, fitted independently only on each arm's training rows",
        "budget": "same maximum epochs and batch size; number of observations and updates may differ",
        "exclusions": "invalid URLs and conflicting normalized-URL labels excluded from both arms",
        "raw_arm": "valid nonconflicting original rows in existing training domain groups, repeats retained",
        "clean_arm": "existing deduplicated training rows, same underlying URLs and labels",
        "holdout": "existing clean validation and test, row order and registered-domain groups unchanged",
        "test_status": "previously inspected diagnostic holdout, not a new independent generalization test",
        "no_selection": "all seeds and both arms reported; no winner promoted to application",
        "input_sha256": {name: sha256(root / name) for name in relative_paths},
        "holdout_array_sha256": {
            name: {"index": array_digest(data["splits"][name]),
                   "x": array_digest(data["x"][data["splits"][name]]),
                   "y": array_digest(data["y"][data["splits"][name]])}
            for name in ("validation", "test")
        },
        "data_audit": data["audit"],
    }


def freeze_protocol(path: Path, specification: dict) -> dict:
    """Повторный запуск разрешен лишь с той же спецификацией, без ее подмены."""
    if path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        if saved["specification"] != specification:
            raise ValueError("Спецификация отличается от ранее зафиксированного протокола.")
        return saved
    protocol = {"recorded_at_utc": utc_now(),
                "status": "recorded before any training in this experiment",
                "specification": specification}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as file:
        json.dump(protocol, file, ensure_ascii=False, indent=2, allow_nan=False)
    return protocol


def paired_summary(runs: list[dict]) -> dict:
    summary = {}
    for split in ("validation", "test"):
        summary[split] = {}
        for metric in METRICS:
            raw = np.array([next(r for r in runs if r["seed"] == seed and
                                r["arm"] == "raw")[split][metric] for seed in SEEDS])
            clean = np.array([next(r for r in runs if r["seed"] == seed and
                                  r["arm"] == "clean")[split][metric] for seed in SEEDS])
            delta = clean - raw
            summary[split][metric] = {
                "raw_mean": float(raw.mean()), "clean_mean": float(clean.mean()),
                "paired_delta_mean": float(delta.mean()),
                "paired_delta_sample_std": float(delta.std(ddof=1)),
                "paired_deltas": [float(v) for v in delta],
                "positive_differences": int((delta > 0).sum()),
                "negative_differences": int((delta < 0).sum()),
                "lower_is_better": metric in ("log_loss", "brier_score"),
            }
    return summary


def save_reports(out: Path, result: dict) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    rows = []
    for run in result["runs"]:
        for split in SPLITS:
            rows.append({"seed": run["seed"], "arm": run["arm"], "split": split,
                         "training_rows": run["training_rows"],
                         "best_epoch": run["best_epoch"],
                         **{key: run[split][key] for key in METRICS}})
    pd.DataFrame(rows).to_csv(out / "cleaning_summary.csv", index=False)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for axis, key, title in zip(axes, ("pr_auc", "accuracy"),
                                ("Средняя точность AP", "Доля верных ответов")):
        scores = result["paired_summary"]["test"][key]
        delta = np.asarray(scores["paired_deltas"]) * 100
        axis.bar([str(seed) for seed in SEEDS], delta,
                 color=["#276b52" if value > 0 else "#9b4942" for value in delta])
        axis.axhline(0, color="#444444", linewidth=0.8)
        axis.set(title=title, xlabel="Seed", ylabel="После − до, процентных пунктов")
        axis.grid(axis="y", alpha=0.2)
    fig.suptitle("Удаление повторов: одинаковая диагностическая тестовая выборка")
    fig.tight_layout()
    fig.savefig(out / "cleaning_summary.png", dpi=160)
    plt.close(fig)
    ap = result["paired_summary"]["test"]["pr_auc"]
    audit = result["data_audit"]
    lines = ["# Контролируемый эксперимент удаления повторов PhiUSIIL", "",
             f"Протокол: `{result['protocol_sha256']}`; записан {result['protocol_recorded_at_utc']}.", "",
             "Сравнивается только удаление повторов нормализованного URL из обучения. "
             "Некорректные строки и конфликты меток исключены из обеих веток; "
             "их исключение не представляется причиной измеренного изменения.", "",
             f"Всего пригодных повторов в исходном наборе: {audit['duplicate_rows']}; "
             f"из них в train: {audit['splits']['train']['repeat_rows']}. "
             "Повторы из validation/test не добавлялись в обучение или оценку.", "",
             "| Seed | AP до | AP после | Разность AP | Accuracy до | Accuracy после |",
             "|---|---:|---:|---:|---:|---:|"]
    for seed in SEEDS:
        pair = {r["arm"]: r["test"] for r in result["runs"] if r["seed"] == seed}
        lines.append(f"| {seed} | {pair['raw']['pr_auc']:.8f} | {pair['clean']['pr_auc']:.8f} | "
                     f"{pair['clean']['pr_auc'] - pair['raw']['pr_auc']:+.8f} | "
                     f"{pair['raw']['accuracy']:.8f} | {pair['clean']['accuracy']:.8f} |")
    lines += ["", f"Средняя парная разность AP: {ap['paired_delta_mean']:+.8f}; "
              f"выборочное стандартное отклонение разностей: {ap['paired_delta_sample_std']:.8f}. "
              f"Положительных разностей: {ap['positive_differences']} из {len(SEEDS)}.", "",
              result["conclusion_ru"], "", "## Ограничения", "",
              "- Test уже использовался ранее. Это контроль конкретного изменения на сохраненной "
              "выборке, а не новая независимая оценка переносимости.",
              "- Пять seed характеризуют вариацию оптимизации на одном разбиении; "
              "это не пять независимых выборок и не доказательство статистической значимости.",
              "- Удаление строк изменяет кратность наблюдений, статистики нормализатора, "
              "перестановки мини-пакетов и потенциально число шагов. Настройки алгоритма "
              "одинаковы, но вычислительные траектории не идентичны.",
              "- Диагностируется только дедупликация; отдельный вклад других этапов очистки "
              "или представительность источника этим опытом не установлены.",
              "- Ни одна из десяти моделей автоматически не заменяет основную модель сервиса.",
              "", "## Воспроизведение", "", "```text",
              "python -m src.ml.cleaning_experiment --root . --plan-only",
              "python -m src.ml.cleaning_experiment --root .",
              "python -m unittest tests.test_cleaning_experiment -v", "```", "",
              "Для осознанного повторного запуска с той же спецификацией: добавить `--overwrite`. "
              "Он перезаписывает только артефакты `cleaning_*`; существующий протокол неизменен.", ""]
    (out / "cleaning_results.md").write_text("\n".join(lines), encoding="utf-8")


def run(root: Path, *, plan_only: bool = False, overwrite: bool = False) -> dict:
    """Создать протокол, затем провести все заранее заданные пары без отбора результатов."""
    from threadpoolctl import threadpool_limits

    root = Path(root).resolve()
    out, models = root / "experiments", root / "models"
    out.mkdir(parents=True, exist_ok=True)
    models.mkdir(parents=True, exist_ok=True)
    data = load_experiment_data(root)
    protocol_path = out / "cleaning_protocol.json"
    protocol = freeze_protocol(protocol_path, protocol_specification(root, data))
    if plan_only:
        print(json.dumps({"protocol": str(protocol_path), "data": data["audit"]},
                         ensure_ascii=False, indent=2), flush=True)
        return protocol
    targets = [models / f"cleaning_{arm}_seed{seed}.npz"
               for seed in SEEDS for arm in ARMS]
    if not overwrite and (any(path.exists() for path in targets) or
                          (out / "cleaning_results.json").exists()):
        raise FileExistsError("Результаты уже существуют; повторный запуск требует --overwrite.")
    protected = ["models/model1.npz", "models/model2.npz", "models/model3.npz",
                 "models/selected.npz", "models/metadata.json", "experiments/metrics.json"]
    before = {name: sha256(root / name) for name in protected}
    x, y, splits = data["x"], data["y"], data["splits"]
    raw_train = data["rows"].loc[data["rows"]["split"] == "train",
                                "clean_row"].to_numpy(dtype=np.int64)
    training = {"raw": raw_train, "clean": splits["train"]}
    data["rows"].to_csv(out / "cleaning_rows.csv", index=False)
    runs, histories = [], []
    first_fit_at = utc_now()
    if first_fit_at <= protocol["recorded_at_utc"]:
        raise RuntimeError("Время обучения не следует за временем фиксации протокола.")
    with threadpool_limits(limits=2):
        for seed in SEEDS:
            for arm in ARMS:
                print(f"Сравнение очистки: seed={seed}, ветвь={arm}", flush=True)
                model = DeepMLP(CONFIG["architecture"], seed=seed)
                index = training[arm]
                fitted = model.fit(
                    x[index], y[index], x[splits["validation"]], y[splits["validation"]],
                    **{key: CONFIG[key] for key in ("epochs", "batch_size", "learning_rate", "l2", "patience")})
                history = fitted.pop("history")
                histories.extend({"seed": seed, "arm": arm, **row} for row in history)
                path = models / f"cleaning_{arm}_seed{seed}.npz"
                model.save(path)
                run_result = {
                    "seed": seed, "arm": arm, "model_file": path.relative_to(root).as_posix(),
                    "model_sha256": sha256(path), "training_rows": len(index),
                    "training_index_sha256": array_digest(index),
                    "epochs_run": len(history),
                    "optimizer_updates": int(np.ceil(len(index) / CONFIG["batch_size"])) * len(history),
                    "scaler_mean_sha256": array_digest(model.mean),
                    "scaler_scale_sha256": array_digest(model.scale), **fitted,
                }
                # Для обеих ветвей train-метрика также считается на общей чистой
                # train-части; число строк обучения при этом сохраняется отдельно.
                for name in SPLITS:
                    probability = model.predict_proba(x[splits[name]])
                    run_result[name] = evaluate(y[splits[name]], probability, CONFIG["threshold"])
                restored = DeepMLP.load(path)
                probe = x[splits["test"][:257]]
                if not np.array_equal(model.predict_proba(probe), restored.predict_proba(probe)):
                    raise AssertionError("Сохраненная модель не воспроизводит исходный прогноз.")
                run_result["saved_model_reload_exact"] = True
                runs.append(run_result)
    after = {name: sha256(root / name) for name in protected}
    if before != after:
        raise AssertionError("Изменился один из защищенных исходных артефактов.")
    for name, digest in protocol["specification"]["input_sha256"].items():
        if sha256(root / name) != digest:
            raise AssertionError("Входной файл изменился во время эксперимента: " + name)
    summary = paired_summary(runs)
    ap = summary["test"]["pr_auc"]
    positive = ap["paired_delta_mean"] > 0
    consistent = ap["positive_differences"] == len(SEEDS)
    if positive and consistent:
        conclusion = "Средняя AP выросла, и знак изменения положителен во всех пяти парах. "
    elif positive:
        conclusion = "Средняя AP выросла, но рост не воспроизводится во всех пяти парах. "
    else:
        conclusion = "Улучшение основного показателя AP в среднем не получено. "
    conclusion += "Опыт не дает основания утверждать общее улучшение качества на новых данных."
    result = {
        "experiment": PROTOCOL_VERSION,
        "protocol_sha256": sha256(protocol_path),
        "protocol_recorded_at_utc": protocol["recorded_at_utc"],
        "first_fit_at_utc": first_fit_at, "completed_at_utc": utc_now(),
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "platform": platform.platform(), "blas_threads": 2},
        "feature_mode": "canonical_hostname", "architecture": CONFIG["architecture"],
        "parameter_count": 2753, "config": CONFIG, "seeds": list(SEEDS),
        "data_audit": data["audit"], "runs": runs, "paired_summary": summary,
        "primary_mean_improvement": positive, "all_five_primary_deltas_positive": consistent,
        "conclusion_ru": conclusion,
        "existing_artifacts_unchanged": True, "protected_sha256": before,
    }
    pd.DataFrame(histories).to_csv(out / "cleaning_history.csv", index=False)
    write_json(out / "cleaning_results.json", result)
    save_reports(out, result)
    print(json.dumps({"conclusion": conclusion, "test_ap": ap,
                      "test_accuracy": summary["test"]["accuracy"]},
                     ensure_ascii=False, indent=2), flush=True)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Контроль удаления повторов без подбора результата")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--plan-only", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    arguments = parser.parse_args()
    run(arguments.root, plan_only=arguments.plan_only, overwrite=arguments.overwrite)
