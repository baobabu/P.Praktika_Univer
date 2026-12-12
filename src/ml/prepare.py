"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Загрузка архива UCI, подготовка признаков URL и непересекающихся групп доменов.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import tldextract
from sklearn.model_selection import GroupShuffleSplit

from .features import FEATURE_NAMES, FEATURE_VERSION, extract_features, vectorize

DATASET_URL = "https://archive.ics.uci.edu/static/public/967/phiusiil%2Bphishing%2Burl%2Bdataset.zip"
DATASET_PAGE = "https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset"
EXPECTED_ARCHIVE_SHA256 = "0a639fd03aea6308c5b1c10c92aa23c2ce1505447a9137271865cd0badc9a59a"
EXPECTED_CSV_SHA256 = "a236549cd369cd80bd478ff8e1779cbf44c58d5c3f79f7a51a1adbed7d06d1c6"


def sha256(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(chunk)
    return hasher.hexdigest()


def prepare(root: Path) -> dict:
    start = time.perf_counter()
    root = Path(root)
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"
    raw.mkdir(parents=True, exist_ok=True)
    processed.mkdir(parents=True, exist_ok=True)
    archive = raw / "phiusiil.zip"
    manifest_path = root / "data" / "manifest.json"
    previous_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    downloaded_now = not archive.exists()
    downloaded_at = previous_manifest.get("downloaded_at_utc")
    if not archive.exists():
        request = urllib.request.Request(DATASET_URL, headers={"User-Agent": "AcademicResearch/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response, archive.open("wb") as destination:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                destination.write(chunk)
        downloaded_at = datetime.now(timezone.utc).isoformat()
    if sha256(archive) != EXPECTED_ARCHIVE_SHA256:
        raise ValueError("Контрольная сумма архива UCI не совпадает с проверенной версией. Подготовка остановлена.")
    with zipfile.ZipFile(archive) as z:
        csv_names = [name for name in z.namelist() if name.lower().endswith(".csv")]
        if len(csv_names) != 1:
            raise RuntimeError("Неожиданный состав архива набора данных.")
        csv_path = raw / "PhiUSIIL_Phishing_URL_Dataset.csv"
        if not csv_path.exists():
            csv_path.write_bytes(z.read(csv_names[0]))
    if sha256(csv_path) != EXPECTED_CSV_SHA256:
        raise ValueError("Контрольная сумма исходного CSV не совпадает с проверенной версией.")
    frame = pd.read_csv(csv_path)
    if "URL" not in frame or "label" not in frame:
        raise RuntimeError("Схема UCI изменилась: ожидаются столбцы URL и label.")
    extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)
    rows, invalid = [], []
    for original_row, raw_url, source_label in zip(frame.index, frame["URL"], frame["label"]):
        if source_label not in (0, 1):
            invalid.append({"original_row": int(original_row), "reason": "invalid label"})
            continue
        try:
            url, values = extract_features(str(raw_url))
            parsed = extractor(url)
            domain = parsed.top_domain_under_public_suffix or parsed.fqdn
            if not domain:
                from urllib.parse import urlsplit
                domain = urlsplit(url).hostname or ""
            rows.append({"original_row": int(original_row), "url": url, "group": domain, "target": 1 - int(source_label), **values})
        except ValueError as exc:
            invalid.append({"original_row": int(original_row), "reason": str(exc)})
        if original_row and original_row % 50000 == 0:
            print(f"Признаки: {original_row}/{len(frame)}", flush=True)
    data = pd.DataFrame(rows)
    conflicts = data.groupby("url")["target"].nunique()
    conflicts = set(conflicts[conflicts > 1].index)
    conflicting_rows = int(data["url"].isin(conflicts).sum())
    data = data.loc[~data["url"].isin(conflicts)].copy()
    before_dedup = len(data)
    data = data.drop_duplicates("url", keep="first").reset_index(drop=True)
    duplicate_rows = before_dedup - len(data)
    indexes = np.arange(len(data))
    split = GroupShuffleSplit(n_splits=1, train_size=.70, random_state=42)
    train_index, remainder = next(split.split(indexes, data.target, groups=data.group))
    split2 = GroupShuffleSplit(n_splits=1, train_size=.50, random_state=43)
    vi, ti = next(split2.split(remainder, data.target.iloc[remainder], groups=data.group.iloc[remainder]))
    val_index, test_index = remainder[vi], remainder[ti]
    data["split"] = "train"
    data.loc[val_index, "split"] = "validation"
    data.loc[test_index, "split"] = "test"
    groups_by_split = {name: set(data.loc[data.split == name, "group"]) for name in ("train", "validation", "test")}
    for left, right in (("train", "validation"), ("train", "test"), ("validation", "test")):
        if groups_by_split[left] & groups_by_split[right]:
            raise AssertionError("Обнаружено пересечение доменных групп.")
    x = data[list(FEATURE_NAMES)].to_numpy(dtype=np.float32)
    y = data.target.to_numpy(dtype=np.int8)
    np.savez_compressed(processed / "dataset.npz", x=x, y=y, train=train_index, validation=val_index, test=test_index, groups=data.group.to_numpy(dtype=str))
    feature_csv = processed / "url_features.csv.gz"
    data.to_csv(feature_csv, index=False, compression="gzip")
    pd.DataFrame(invalid).to_csv(processed / "excluded.csv", index=False)
    manifest = {
        "source": DATASET_PAGE, "download_url": DATASET_URL,
        "citation": "Prasad, A. & Chandra, S. (2024). PhiUSIIL Phishing URL (Website). UCI Machine Learning Repository. DOI: 10.1016/j.cose.2023.103545.",
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "downloaded_at_utc": downloaded_at,
        "prepared_at_utc": datetime.now(timezone.utc).isoformat(),
        "archive_source": "downloaded" if downloaded_now else "cached",
        "archive_sha256": sha256(archive), "csv_sha256": sha256(csv_path), "feature_csv_sha256": sha256(feature_csv),
        "source_rows": len(frame), "source_columns": len(frame.columns),
        "source_label_counts": {str(k): int(v) for k, v in frame.label.value_counts().items()},
        "source_labels": {"0": "phishing", "1": "legitimate"},
        "model_target": {"0": "legitimate", "1": "phishing"},
        "feature_version": FEATURE_VERSION, "feature_names": list(FEATURE_NAMES), "feature_count": len(FEATURE_NAMES),
        "retained_rows": len(data), "invalid_rows": len(invalid), "conflicting_label_rows_removed": conflicting_rows,
        "duplicate_normalized_urls_removed": duplicate_rows, "unique_registered_domains": data.group.nunique(),
        "split_method": "GroupShuffleSplit by ICANN registered domain, offline bundled PSL, 70/15/15 group proportions; seed 42, then 43",
        "seed": 42, "group_overlap": 0,
        "splits": {name: {"rows": int((data.split == name).sum()), "groups": len(groups_by_split[name]), "phishing": int(data.loc[data.split == name, "target"].sum()), "legitimate": int((data.loc[data.split == name, "target"] == 0).sum())} for name in groups_by_split},
        "preparation_seconds": time.perf_counter() - start,
        "excluded_original_features": "All original engineered columns excluded. Only raw URL and label are used; features are recomputed without page content, reputation lookup or target-derived probabilities.",
        "network_policy": "Only UCI dataset archive is downloaded. Dataset URLs are never visited or resolved.",
    }
    (root / "data" / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({key: manifest[key] for key in ("source_rows", "retained_rows", "invalid_rows", "duplicate_normalized_urls_removed", "splits", "preparation_seconds")}, ensure_ascii=False, indent=2), flush=True)
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[2])
    args = parser.parse_args()
    prepare(args.root)
