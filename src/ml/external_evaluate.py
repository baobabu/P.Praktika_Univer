"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Заранее фиксируемая внешняя проверка замороженной model3 на URL-Phish V2.
Адреса из CSV никогда не открываются; используются только строки и метки.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.metadata
import io
import json
import urllib.request
import zipfile
from collections import Counter, defaultdict
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

import numpy as np
import tldextract

from .features import canonical_domain_url, domain_features, normalize_url, vectorize
from .metrics import evaluate
from .network import DeepMLP

SOURCE_PAGE = "https://data.mendeley.com/datasets/65z9twcx3r/2"
DOWNLOAD_URL = "https://data.mendeley.com/public-api/zip/65z9twcx3r/download/2"
RAW_SHA256 = "d68b3cd0648dcf9c775347416ad1a8995e8a025921fbe3871ca6158d4db3c3a1"
SEED = 20261212
THRESHOLD = .5
BALANCED_CAP_PER_CLASS = 10000


def sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


@contextmanager
def forbid_network():
    """Остановить DNS и сетевые соединения во время обработки URL."""
    def blocked(*args, **kwargs):
        raise RuntimeError("Сеть запрещена во время внешней оценки URL.")
    with ExitStack() as stack:
        for target in ("socket.create_connection", "socket.getaddrinfo", "socket.gethostbyname", "socket.gethostbyname_ex", "socket.socket.connect", "socket.socket.connect_ex"):
            stack.enter_context(patch(target, side_effect=blocked))
        yield


def download_archive(root: Path) -> Path:
    """Загрузить только публичный архив репозитория, затем проверить CSV."""
    directory = root / "data" / "external"
    directory.mkdir(parents=True, exist_ok=True)
    destination = directory / "url_phish_v2.zip"
    if not destination.exists():
        request = urllib.request.Request(DOWNLOAD_URL, headers={"User-Agent": "Mozilla/5.0"})
        with urllib.request.urlopen(request, timeout=120) as source, destination.open("wb") as output:
            for block in iter(lambda: source.read(1024 * 1024), b""):
                output.write(block)
    read_external(destination)
    return destination


def read_external(archive: Path) -> tuple[list[dict], str]:
    """Читать исходные URL/метки; авторские числовые признаки не используются."""
    with zipfile.ZipFile(archive) as source:
        names = [name for name in source.namelist() if name.lower().endswith(".csv")]
        if len(names) != 1:
            raise ValueError("В архиве ожидается ровно один CSV.")
        raw = source.read(names[0])
    digest = hashlib.sha256(raw).hexdigest()
    if digest != RAW_SHA256:
        raise ValueError("Изменился исходный CSV URL-Phish V2.")
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig")))
    if not {"url", "label"}.issubset(reader.fieldnames or []):
        raise ValueError("Нет исходных URL/меток.")
    records = [{"source_row": i, "url": row["url"], "label": row["label"]} for i, row in enumerate(reader)]
    return records, digest


def registered_domain(value: str, extractor) -> str:
    """ICANN eTLD+1; при неизвестной зоне/IP используется полное имя узла."""
    value = value.strip()
    if not value:
        return ""
    parsed = extractor(value)
    domain = parsed.top_domain_under_public_suffix or parsed.fqdn
    if not domain:
        try:
            domain = urlsplit(value if "://" in value else "https://" + value).hostname or ""
        except ValueError:
            return ""
    try:
        return domain.rstrip(".").lower().encode("idna").decode("ascii")
    except UnicodeError:
        return domain.rstrip(".").lower()


def all_phiusiil_domains(csv_path: Path, extractor) -> tuple[set[str], dict]:
    """Включить ВСЕ исходные строки UCI, даже удаленные при обучении.

    Объединение доменов URL и столбца Domain сохраняет защиту от пересечения,
    когда полный URL не проходит строгий валидатор приложения.
    """
    domains, rows, unresolved, invalid = set(), 0, 0, 0
    with csv_path.open(encoding="utf-8-sig", newline="") as source:
        for row in csv.DictReader(source):
            rows += 1
            candidates = {registered_domain(row.get("Domain", ""), extractor)}
            try:
                candidates.add(registered_domain(normalize_url(row["URL"]), extractor))
            except ValueError:
                invalid += 1
                candidates.add(registered_domain(row["URL"], extractor))
            candidates.discard("")
            unresolved += int(not candidates)
            domains.update(candidates)
    if unresolved:
        raise ValueError("Не удалось определить домен части исходных строк PhiUSIIL.")
    return domains, {"source_rows": rows, "strict_invalid_urls_included": invalid, "unresolved_rows": unresolved, "registered_domains": len(domains)}


def clean_external(records: list[dict], forbidden: set[str], extractor) -> tuple[list[dict], dict]:
    """Исключить неверные строки, конфликты меток, повторы URL и домены UCI."""
    valid, counts = [], Counter(source_rows=len(records))
    labels = defaultdict(set)
    for row in records:
        if row["label"] not in ("0", "1"):
            counts["invalid_label_rows"] += 1
            continue
        try:
            url = normalize_url(row["url"])
            domain = registered_domain(url, extractor)
            if not domain:
                raise ValueError("Пустой домен.")
        except ValueError:
            counts["invalid_url_rows"] += 1
            continue
        target = int(row["label"])
        valid.append({"source_row": row["source_row"], "url": url, "registered_domain": domain, "target": target})
        labels[url].add(target)
    conflicts = {url for url, targets in labels.items() if len(targets) > 1}
    retained, seen = [], set()
    for row in valid:
        if row["url"] in conflicts:
            counts["conflicting_normalized_url_rows_removed"] += 1
        elif row["url"] in seen:
            counts["duplicate_normalized_urls_removed"] += 1
        else:
            seen.add(row["url"])
            if row["registered_domain"] in forbidden:
                counts["phiusiil_domain_overlap_rows_removed"] += 1
            else:
                retained.append(row)
    counts["retained_rows"] = len(retained)
    for key in ("invalid_label_rows", "invalid_url_rows", "conflicting_normalized_url_rows_removed", "duplicate_normalized_urls_removed", "phiusiil_domain_overlap_rows_removed"):
        counts.setdefault(key, 0)
    if sum(counts[key] for key in counts if key != "source_rows") != len(records):
        raise AssertionError("Не сходится баланс очистки.")
    return retained, dict(counts)


def cohort_indices(records: list[dict], seed: int = SEED) -> dict[str, np.ndarray]:
    """Полный набор и диагностические срезы выбираются до прогнозов."""
    y = np.asarray([row["target"] for row in records])
    classes = [np.flatnonzero(y == target) for target in (0, 1)]
    size = min(BALANCED_CAP_PER_CLASS, *(len(part) for part in classes))
    if not size:
        raise ValueError("После очистки необходимы оба класса.")
    rng = np.random.default_rng(seed)
    balanced = np.sort(np.concatenate([rng.choice(part, size=size, replace=False) for part in classes]))
    groups = defaultdict(list)
    for i, row in enumerate(records):
        groups[row["registered_domain"]].append(i)
    rng = np.random.default_rng(seed + 1)
    per_domain = np.sort([rng.choice(groups[key]) for key in sorted(groups)])
    return {"all_eligible_urls": np.arange(len(records)), "balanced_urls": balanced, "one_url_per_registered_domain": per_domain}


def summarize_cohort(records: list[dict], indices: np.ndarray) -> dict:
    selected = [records[int(i)] for i in indices]
    identifiers = "\n".join(str(row["source_row"]) for row in selected).encode()
    return {"rows": len(selected), "label_counts": dict(Counter(str(row["target"]) for row in selected)), "registered_domains": len({row["registered_domain"] for row in selected}), "source_row_sequence_sha256": hashlib.sha256(identifiers).hexdigest()}


def write_csv_gz(path: Path, records: list[dict], fields: list[str]) -> None:
    """Фиксировать gzip без текущего времени для воспроизводимой SHA."""
    with path.open("wb") as binary, gzip.GzipFile(filename="", mode="wb", fileobj=binary, mtime=0) as compressed, io.TextIOWrapper(compressed, encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore", lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def artifact_hashes(root: Path) -> dict:
    paths = ("models/model3.npz", "src/ml/features.py", "src/ml/network.py", "src/ml/inference.py", "src/ml/metrics.py", "src/ml/external_evaluate.py", "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv", "data/manifest.json", "data/external/url_phish_v2.zip", "data/external/source.json")
    return {name: sha256(root / name) for name in paths}


def environment_signature() -> dict:
    versions = {name: importlib.metadata.version(name) for name in ("numpy", "tldextract", "scikit-learn")}
    versions["bundled_psl_sha256"] = sha256(Path(tldextract.__file__).parent / ".tld_set_snapshot")
    return versions


def prepared_data(root: Path) -> tuple[list[dict], list[dict], dict, dict, dict]:
    records, digest = read_external(root / "data/external/url_phish_v2.zip")
    extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)
    forbidden, source_stats = all_phiusiil_domains(root / "data/raw/PhiUSIIL_Phishing_URL_Dataset.csv", extractor)
    retained, cleaning = clean_external(records, forbidden, extractor)
    if {row["registered_domain"] for row in retained} & forbidden:
        raise AssertionError("Сохранено пересечение доменов с PhiUSIIL.")
    return records, retained, cleaning, source_stats, cohort_indices(retained)


def freeze_protocol(root: Path) -> dict:
    """Зафиксировать протокол до загрузки модели и вычисления метрик."""
    destination = root / "experiments/external_protocol.json"
    if destination.exists():
        raise FileExistsError("Протокол уже зафиксирован; используйте evaluate. Не перезаписывайте его после просмотра результатов.")
    with forbid_network():
        raw, records, cleaning, source_stats, cohorts = prepared_data(root)
        external = root / "data/external"
        write_csv_gz(external / "url_labels.csv.gz", raw, ["source_row", "url", "label"])
        write_csv_gz(external / "eligible_urls.csv.gz", records, ["source_row", "url", "registered_domain", "target"])
        host_labels = defaultdict(set)
        for row in records:
            host_labels[canonical_domain_url(row["url"])].add(row["target"])
        protocol = {
            "protocol_version": 1, "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
            "model": "model3", "threshold": THRESHOLD, "feature_mode": "canonical_hostname", "sampling_seed": SEED,
            "source": json.loads((external / "source.json").read_text(encoding="utf-8")),
            "raw_csv_sha256": RAW_SHA256, "artifact_sha256": artifact_hashes(root),
            "environment": environment_signature(),
            "rules": [
                "Порог 0.5; веса, нормализация и 64 признака model3 неизменны. Обучение и подбор параметров на внешних данных запрещены.",
                "Используются только исходные URL и метки: 0 benign, 1 phishing. Числовые признаки издателя не используются.",
                "Проверить URL штатным normalize_url. Неверные URL/метки исключить и посчитать.",
                "Удалить все строки конфликтующих меток одного нормализованного URL; одинаковые URL одной метки оставить по первому исходному номеру.",
                "Удалить пересечение ICANN зарегистрированных доменов со ВСЕМИ исходными строками PhiUSIIL: объединение URL и Domain, включая исключенные из обучения строки. PSL только локальный.",
                "Основной результат — все оставшиеся уникальные URL с фактическим балансом. Никакой выборки по прогнозам или сложности.",
                "Сбалансированный срез: min(10000,n0,n1) строк каждого класса, NumPy default_rng(seed=20261212), без возвращения.",
                "Дополнительный срез: один случайный URL из каждой отсортированной доменной группы, seed=20261213, без учета метки/прогноза.",
                "Разные URL одного узла с разными метками сохраняются: это реальное ограничение модели только по имени узла, а не повод улучшать метрики фильтрацией.",
                "Метрики: Accuracy, balanced Accuracy, Precision, Recall, F1, ROC-AUC, average precision (PR-AUC), матрица ошибок. Положительный класс phishing.",
                "Во время подготовки и прогноза запрещены DNS и сетевые соединения. Разрешена только предварительная загрузка публичного архива Mendeley.",
            ],
            "independence_limits": [
                "Коллекция опубликована отдельно и позднее PhiUSIIL; общий первичный поток PhishTank возможен, абсолютная независимость происхождения не доказана.",
                "Нулевое пересечение зарегистрированных доменов подтверждается вычислением; это не доказывает независимость фишинговых кампаний/шаблонов.",
                "Метки унаследованы от авторов, benign отобраны из доверенных источников. Ручная или сетевая перепроверка меток здесь не выполнялась.",
                "Баланс коллекции и ее срезов не оценивает распространенность фишинга в корпоративной почте. Строки внутри домена зависимы.",
            ],
            "phiusiil_exclusion_universe": source_stats, "cleaning": cleaning,
            "canonical_host_conflicting_label_groups_retained": sum(len(v) > 1 for v in host_labels.values()),
            "cohorts": {name: summarize_cohort(records, ids) for name, ids in cohorts.items()},
            "raw_url_labels_gzip_sha256": sha256(external / "url_labels.csv.gz"),
            "eligible_urls_gzip_sha256": sha256(external / "eligible_urls.csv.gz"),
            "predictions_computed": False,
        }
        write_json(destination, protocol)
    return protocol


def run_evaluation(root: Path) -> dict:
    """Проверить заморозку и вычислить результаты без подбора модели/порога."""
    protocol_path = root / "experiments/external_protocol.json"
    protocol = json.loads(protocol_path.read_text(encoding="utf-8"))
    if artifact_hashes(root) != protocol["artifact_sha256"]:
        raise ValueError("Изменились зафиксированные файлы; оценка остановлена.")
    if environment_signature() != protocol["environment"]:
        raise ValueError("Версии библиотек/локальный PSL отличаются от протокола.")
    with forbid_network():
        raw, records, cleaning, source_stats, cohorts = prepared_data(root)
        actual = {name: summarize_cohort(records, ids) for name, ids in cohorts.items()}
        if actual != protocol["cohorts"] or cleaning != protocol["cleaning"] or source_stats != protocol["phiusiil_exclusion_universe"]:
            raise ValueError("Очистка/выборка не воспроизводит протокол.")
        model = DeepMLP.load(root / "models/model3.npz")
        matrix = np.asarray([vectorize(domain_features(row["url"])[1]) for row in records], dtype=np.float32)
        y = np.asarray([row["target"] for row in records], dtype=np.int8)
        probability = model.predict_proba(matrix)
        if not np.isfinite(probability).all():
            raise ValueError("Нечисловые прогнозы.")
        metrics = {name: evaluate(y[ids], probability[ids], THRESHOLD) for name, ids in cohorts.items()}
        for name, ids in cohorts.items():
            metrics[name]["majority_class_accuracy"] = max(float(np.mean(y[ids] == 0)), float(np.mean(y[ids] == 1)))
        predictions = [{"source_row": row["source_row"], "target": row["target"], "probability": float(p), "prediction": int(p >= THRESHOLD)} for row, p in zip(records, probability)]
        prediction_path = root / "data/external/predictions_model3.csv.gz"
        write_csv_gz(prediction_path, predictions, ["source_row", "target", "probability", "prediction"])
        if artifact_hashes(root) != protocol["artifact_sha256"]:
            raise AssertionError("Файлы изменились во время оценки.")
        primary = metrics["all_eligible_urls"]
        summary = (f"На {primary['rows']} внешних URL Accuracy = {primary['accuracy']:.4f}, balanced Accuracy = {primary['balanced_accuracy']:.4f}, "
                   f"Recall phishing = {primary['recall']:.4f}, F1 = {primary['f1']:.4f}. "
                   "Это проверка замороженной модели на другой коллекции после удаления доменного пересечения, без дообучения. "
                   "Результат не доказывает производственную готовность или безопасность конкретного сайта.")
        result = {"evaluated_at_utc": datetime.now(timezone.utc).isoformat(), "protocol_sha256": sha256(protocol_path), "model_sha256_before_and_after": sha256(root / "models/model3.npz"),
                  "model": "model3", "threshold": THRESHOLD, "training_performed": False, "network_disabled_during_evaluation": True,
                  "domain_overlap_with_all_original_phiusiil": 0, "cleaning": cleaning, "cohorts": actual, "metrics": metrics,
                  "predictions_gzip_sha256": sha256(prediction_path), "summary_ru": summary, "limitations": protocol["independence_limits"]}
        write_json(root / "experiments/external_results.json", result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("download", "prepare", "evaluate"))
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    root = args.root.resolve()
    if args.command == "download":
        print(download_archive(root))
    elif args.command == "prepare":
        result = freeze_protocol(root)
        print(json.dumps({key: result[key] for key in ("frozen_at_utc", "cleaning", "cohorts", "predictions_computed")}, ensure_ascii=False, indent=2))
    else:
        result = run_evaluation(root)
        print(json.dumps({"summary": result["summary_ru"], "metrics": result["metrics"]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
