"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Изолированный повтор полного обучения в Colab с фактическим журналом среды.
Модуль не устанавливает пакеты и не изменяет исходные модели или протоколы.
"""
from __future__ import annotations

import argparse
import base64
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import sys
import time
import traceback
import zipfile


SCHEMA_VERSION = 1
PACKAGES = (
    "numpy", "pandas", "scikit-learn", "scipy", "matplotlib",
    "tldextract", "threadpoolctl", "joblib", "Flask",
)
COLAB_MARKERS = (
    "COLAB_RELEASE_TAG", "COLAB_BACKEND_VERSION", "COLAB_JUPYTER_IP",
    "COLAB_JUPYTER_TRANSPORT",
)
METRIC_NAMES = ("accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc")
PROTECTED_TREES = ("data", "models", "experiments")


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def validate_paths(root_source: Path, run_dir: Path) -> tuple[Path, Path]:
    """Отклоняет совпадение, вложение, символьные обходы и непустой результат."""
    source, destination = Path(root_source).resolve(), Path(run_dir).resolve()
    if source == destination or source in destination.parents or destination in source.parents:
        raise ValueError("Каталог запуска должен находиться отдельно от дерева исходного проекта.")
    if not (source / "src/ml/train.py").is_file() or not (source / "requirements.txt").is_file():
        raise ValueError("Не найден исходный проект с src/ml/train.py и requirements.txt.")
    if destination.exists() and (not destination.is_dir() or any(destination.iterdir())):
        raise ValueError("Для каждого запуска требуется новый пустой каталог.")
    return source, destination


def _snapshot(source: Path, trees=PROTECTED_TREES) -> dict:
    result = {}
    for tree in trees:
        folder = source / tree
        if folder.is_dir():
            for path in sorted(folder.rglob("*")):
                if path.is_file() and "__pycache__" not in path.parts:
                    result[path.relative_to(source).as_posix()] = _hash(path)
    return result


def _source_files(source: Path) -> list[Path]:
    return sorted([*source.glob("src/**/*.py"), source / "requirements.txt"])


def _git(source: Path) -> dict:
    def command(*args):
        try:
            output = subprocess.run(
                ["git", "-C", str(source), *args], check=True,
                capture_output=True, text=True, timeout=15,
            )
            return output.stdout.strip()
        except (OSError, subprocess.SubprocessError):
            return None
    commit = command("rev-parse", "HEAD")
    status = command("status", "--porcelain")
    return {"git_commit": commit, "git_dirty": bool(status) if status is not None else None,
            "git_status": status, "git_available": commit is not None}


def _cpu_details() -> dict:
    """Числа относятся к видимой среде ОС, а не к физическому облачному серверу."""
    cpu = platform.processor().strip() or None
    cores = None
    memory_kib = None
    info_path = Path("/proc/cpuinfo")
    if info_path.is_file():
        text = info_path.read_text(encoding="utf-8", errors="replace")
        blocks = [dict(line.split(":", 1) for line in block.splitlines() if ":" in line)
                  for block in text.strip().split("\n\n")]
        blocks = [{key.strip(): value.strip() for key, value in block.items()} for block in blocks]
        if blocks:
            cpu = blocks[0].get("model name", cpu)
            pairs = {(block["physical id"], block["core id"]) for block in blocks
                     if "physical id" in block and "core id" in block}
            cores = len(pairs) if pairs else None
    memory = Path("/proc/meminfo")
    if memory.is_file():
        for line in memory.read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                memory_kib = int(line.split()[1])
    try:
        affinity = len(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        affinity = None
    return {"cpu": cpu, "physical_cores": cores, "logical_processors": os.cpu_count(),
            "affinity_processors": affinity, "memory_total_kib": memory_kib,
            "cpu_count_scope": "processors/cores exposed to this OS; not provider hardware inventory"}


def collect_environment() -> dict:
    """Сохраняет разрешенный перечень сведений; токены и полный env не читаются."""
    markers = [key for key in COLAB_MARKERS if os.environ.get(key)]
    is_colab = platform.system() == "Linux" and Path("/content").is_dir() and bool(markers)
    packages = {}
    for package in PACKAGES:
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = None
    try:
        from threadpoolctl import threadpool_info
        pools = threadpool_info()
    except ImportError:
        pools = []
    return {
        "python": platform.python_version(), "python_executable": sys.executable,
        "platform": platform.platform(), "machine": platform.machine(),
        **_cpu_details(), "packages": packages, "threadpools": pools,
        "blas_threads_max": max((p["num_threads"] for p in pools if p.get("user_api") == "blas"), default=None),
        "OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
        "OMP_NUM_THREADS": os.environ.get("OMP_NUM_THREADS"),
        "accelerator": "CPU", "gpu_used": False,
        "colab_marker_names": markers, "colab_runtime_detected": is_colab,
        "provider_detection": "Linux + /content + known Colab environment marker; UI observation retained separately",
    }


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for stream in self.streams:
            stream.write(text)
            stream.flush()
        return len(text)

    def flush(self):
        for stream in self.streams:
            stream.flush()


class _Notebook:
    """Протокол реально выполненных Python-ячеек этого процесса, без эмуляции вывода."""
    def __init__(self):
        self.cells = []
        self.count = 0

    def markdown(self, text):
        self.cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(True)})

    def execute(self, source, scope):
        self.count += 1
        captured = io.StringIO()
        started = _utc()
        outputs = []
        try:
            with redirect_stdout(_Tee(sys.stdout, captured)), redirect_stderr(_Tee(sys.stderr, captured)):
                exec(compile(source, f"cloud-cell-{self.count}", "exec"), scope)
        except Exception as error:
            outputs.append({"output_type": "error", "ename": type(error).__name__,
                            "evalue": str(error), "traceback": traceback.format_exc().splitlines()})
            raise
        finally:
            if captured.getvalue():
                outputs.insert(0, {"output_type": "stream", "name": "stdout",
                                   "text": captured.getvalue().splitlines(True)})
            self.cells.append({"cell_type": "code", "execution_count": self.count,
                               "metadata": {"execution": {"started_at_utc": started, "completed_at_utc": _utc()}},
                               "source": source.splitlines(True), "outputs": outputs})

    def figure(self, path: Path):
        if path.is_file():
            # Изображение является сохраненным результатом обучения этого запуска.
            self.markdown(f"![{path.stem}](attachment:{path.name})")
            self.cells[-1]["attachments"] = {
                path.name: {"image/png": base64.b64encode(path.read_bytes()).decode("ascii")}}

    def save(self, path: Path, environment: dict):
        for index, cell in enumerate(self.cells):
            cell["id"] = f"cloud-{index + 1:02d}"
        _json(path, {"cells": self.cells, "metadata": {
            "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
            "language_info": {"name": "python", "version": environment.get("python", platform.python_version())},
            "execution_method": "actual Python exec in the runner process; no synthetic outputs",
        }, "nbformat": 4, "nbformat_minor": 5})


def _load_pipeline(source: Path):
    from .prepare import prepare
    from .train import train
    if Path(sys.modules[train.__module__].__file__).resolve().parents[2] != source:
        raise ValueError("Загружен код обучения из другого каталога. Запустите python -m из root_source.")
    return prepare, train


def _repair_derived(destination: Path, environment: dict, runtime_kind: str) -> dict:
    """Заменяет исторические сведения автора только в новом каталоге запуска."""
    out = destination / "experiments"
    metrics = _read(out / "metrics.json")
    metrics["environment"] = environment
    metrics["run_scope"] = runtime_kind
    _json(out / "metrics.json", metrics)
    metadata = _read(destination / "models/metadata.json")
    metadata["training_environment"] = environment
    metadata["run_scope"] = runtime_kind
    metadata["external_evaluation_applies"] = False
    _json(destination / "models/metadata.json", metadata)
    facts = _read(out / "chapter2_facts.json")
    facts["environment"] = environment
    facts["run_scope"] = runtime_kind
    facts["external_evaluation_applies"] = False
    _json(out / "chapter2_facts.json", facts)
    lines = ["# Отдельный повтор обучения", "", f"Тип среды: {runtime_kind}.", "",
             "Это воспроизведение заранее известных конфигураций на прежнем разделении PhiUSIIL. "
             "Тест уже изучался при разработке: это проверка воспроизводимости, а не новая независимая оценка. "
             "Внешние протоколы и их метрики относятся к прежним локальным весам и сюда не переносятся.", "",
             f"Исходный выбор по validation: {metrics['selection']['selected_model']}; "
             f"вариант приложения: {metrics.get('engineering_default')}. Фиксированный порог: 0,5.", "",
             "| Модель | Выборка | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |",
             "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in metrics["models"].items():
        for split in ("train", "validation", "test"):
            lines.append(f"| {name} | {split} | " + " | ".join(f"{result[split][key]:.8f}" for key in METRIC_NAMES) + " |")
        lines += ["", f"{name}: {result.get('architecture')}; лучшая эпоха {result.get('best_epoch')}; "
                  f"fit {result.get('training_seconds')} с.", ""]
    lines += ["", "Фактическая среда:", "```json", json.dumps(environment, ensure_ascii=False, indent=2), "```", "",
              "Все три конфигурации прошли train-only 3-fold group CV. Оригинальные артефакты не заменены. "
              "GPU не используется. Адреса набора не посещаются. CPU/потоки измерены в этом процессе."]
    (out / "RESULTS.md").write_text("\n".join(lines), encoding="utf-8")
    return metrics


def _comparison(source: Path, metrics: dict, destination: Path) -> dict:
    path = source / "experiments/metrics.json"
    if not path.is_file():
        return {"available": False, "reason": "Нет локального metrics.json в исходном checkout."}
    local = _read(path)
    rows = {}
    for name, result in metrics["models"].items():
        if name not in local.get("models", {}):
            continue
        rows[name] = {}
        for split in ("train", "validation", "test"):
            rows[name][split] = {key: {"local": local["models"][name][split][key], "run": result[split][key],
                                      "delta": result[split][key] - local["models"][name][split][key]}
                                 for key in METRIC_NAMES}
        model = source / "models" / f"{name}.npz"
        rows[name]["same_weight_file_sha256"] = (
            _hash(model) == _hash(destination / "models" / f"{name}.npz") if model.is_file() else None)
    return {"available": True, "local_metrics_sha256": _hash(path), "models": rows,
            "interpretation": "Differences reflect rerunning known configurations; not independent validation or retuning."}


def _archive(destination: Path) -> dict:
    archive = destination / "cloud_run_artifacts.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as output:
        for path in sorted(destination.rglob("*")):
            if path.is_file() and path != archive and path.name != "cloud_downloads.json":
                output.write(path, path.relative_to(destination).as_posix())
    downloads = {"archive": {"path": str(archive), "sha256": _hash(archive), "bytes": archive.stat().st_size},
                 "executed_notebook": {"path": str(destination / "cloud_executed.ipynb"),
                                       "sha256": _hash(destination / "cloud_executed.ipynb")},
                 "manifest_sha256": _hash(destination / "cloud_run.json")}
    _json(destination / "cloud_downloads.json", downloads)
    return downloads


def run_cloud(root_source: Path, run_dir: Path, *, dataset_mode: str = "download",
              allow_local_smoke: bool = False) -> dict:
    """Выполняет prepare + train(full CV) в пустом отдельном каталоге.

    Подтверждение Colab определяется средой; allow_local_smoke лишь разрешает
    явно помеченный локальный прогон. Не запускает внешнюю проверку новых весов.
    """
    if dataset_mode not in ("download", "cache"):
        raise ValueError("dataset_mode должен быть download или cache.")
    source, destination = validate_paths(root_source, run_dir)
    observed = collect_environment()
    if not observed["colab_runtime_detected"] and not allow_local_smoke:
        raise RuntimeError("Среда Google Colab не обнаружена; локально нужен явный --allow-local-smoke.")
    runtime_kind = "google_colab" if observed["colab_runtime_detected"] else "local_smoke"
    before = _snapshot(source)
    source_hashes = {path.relative_to(source).as_posix(): _hash(path) for path in _source_files(source)}
    source_record = {**_git(source), "source_hashes": source_hashes, "root": str(source)}
    destination.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    record = {"schema_version": SCHEMA_VERSION, "status": "running", "runtime_kind": runtime_kind,
              "cloud_execution_confirmed": observed["colab_runtime_detected"], "started_at_utc": _utc(),
              "source": source_record, "source_artifact_hashes_before": before,
              "run_dir": str(destination), "step_seconds": {}, "environment": observed,
              "external_frozen_evaluation_performed": False, "threshold": .5}
    _json(destination / "cloud_run.json", record)
    notebook = _Notebook()
    notebook.markdown("# Отдельный запуск классификации URL\n\nБочаров Вадим Сергеевич. "
                      "Это журнал реально исполненных ячеек Python в процессе runner. "
                      f"Тип среды: **{runtime_kind}**. Статус окончательно определяется cloud_run.json. "
                      "Локальный smoke не является облачным запуском.\n\n"
                      "Повторное выполнение требует нового пустого каталога. Существующие локальные веса, "
                      "внешние протоколы и отчетные метрики не заменяются. Адреса из CSV не посещаются.")
    scope = {"__name__": "__cloud_execution__", "prepare": None, "train": None}
    previous_bytecode = sys.dont_write_bytecode
    previous_env = {key: os.environ.get(key) for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS")}
    sys.dont_write_bytecode = True
    for key in previous_env:
        os.environ[key] = "2"
    try:
        with (destination / "stdout.log").open("w", encoding="utf-8") as log:
            with redirect_stdout(_Tee(sys.stdout, log)), redirect_stderr(_Tee(sys.stderr, log)):
                print(f"Запуск: {runtime_kind}; источник={source}; результат={destination}", flush=True)
                scope["prepare"], scope["train"] = _load_pipeline(source)
                from threadpoolctl import threadpool_limits
                with threadpool_limits(limits=2):
                    environment = collect_environment()
                    record["environment"] = environment
                    notebook.execute(
                        "from pathlib import Path\nimport json, sys\n"
                        f"ROOT_SOURCE = Path({str(source)!r})\nRUN_DIR = Path({str(destination)!r})\n"
                        "assert not (RUN_DIR / 'data').exists(), 'Для повторения нужен новый пустой RUN_DIR'\n"
                        "assert (ROOT_SOURCE / 'src/ml/train.py').is_file(), 'Не найден checkout исходников'\n"
                        "if str(ROOT_SOURCE) not in sys.path:\n    sys.path.insert(0, str(ROOT_SOURCE))\n"
                        "from src.ml.prepare import prepare\nfrom src.ml.train import train\n"
                        "from src.ml.cloud_run import collect_environment\n"
                        "print(json.dumps(collect_environment(), ensure_ascii=False, indent=2))", scope)
                    for path in _source_files(source):
                        target = destination / "source_snapshot" / path.relative_to(source)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(path, target)
                    installed = sorted(f"{dist.metadata['Name']}=={dist.version}" for dist in importlib.metadata.distributions()
                                       if dist.metadata.get("Name"))
                    (destination / "installed_packages.txt").write_text("\n".join(installed) + "\n", encoding="utf-8")
                    if dataset_mode == "cache":
                        cached = source / "data/raw/phiusiil.zip"
                        if not cached.is_file():
                            raise FileNotFoundError("В исходном проекте отсутствует кэш архива UCI.")
                        target = destination / "data/raw/phiusiil.zip"
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copyfile(cached, target)
                    notebook.markdown("## Данные и разделение\n\nPhiUSIIL (UCI, CC BY 4.0), "
                                      "официальный архив проверяется SHA-256. Признаки URL вычисляются заново. "
                                      "Группы зарегистрированных доменов не пересекаются. Подготовка: " + dataset_mode + ".")
                    tick = time.perf_counter()
                    notebook.execute("manifest = prepare(RUN_DIR)\nprint(json.dumps(manifest, ensure_ascii=False, indent=2))", scope)
                    record["step_seconds"]["prepare"] = time.perf_counter() - tick
                    notebook.markdown("## Фиксированные конфигурации и обучение\n\n"
                                      "z = clip((x − μ_train)/σ_train, −8, 8). Скрытые слои ReLU, выход sigmoid. "
                                      "BCE + (λ/2)Σ‖W‖²; Adam β₁=0,9, β₂=0,999, ε=10⁻⁸. "
                                      "Архитектуры 64–32–16–8–1 и 64–96–48–24–1; доменная модель 3 "
                                      "использует первую архитектуру и каноническое имя узла. "
                                      "Для всех трех моделей выполняется train-only group CV (3 fold); "
                                      "финальная ранняя остановка по validation, patience=6. Порог 0,5. "
                                      "Повторный test — диагностическая проверка воспроизводимости, не независимый набор.")
                    tick = time.perf_counter()
                    notebook.execute("metrics = train(RUN_DIR, run_cv=True)", scope)
                    record["step_seconds"]["train_full_cv"] = time.perf_counter() - tick
                    metrics = _repair_derived(destination, environment, runtime_kind)
                    scope["metrics"] = metrics
                    notebook.execute(
                        "metrics = json.loads((RUN_DIR / 'experiments/metrics.json').read_text(encoding='utf-8'))\n"
                        "for name, result in metrics['models'].items():\n"
                        "    print(name, 'best_epoch=', result['best_epoch'], 'fit_seconds=', result['training_seconds'])\n"
                        "    for split in ('train', 'validation', 'test'):\n"
                        "        print(split, json.dumps(result[split], ensure_ascii=False))\n"
                        "print('Внешняя оценка новых весов не выполнялась.')", scope)
                    for name in ("training_history.png", "confusion_model3.png", "dataset_profile.png"):
                        notebook.figure(destination / "experiments" / name)
                    manifest = _read(destination / "data/manifest.json")
                    record["dataset"] = {
                        "mode": dataset_mode, "manifest_sha256": _hash(destination / "data/manifest.json"),
                        "archive_sha256": _hash(destination / "data/raw/phiusiil.zip"),
                        "csv_sha256": manifest["csv_sha256"],
                        "prepared_dataset_sha256": _hash(destination / "data/processed/dataset.npz"),
                        "retained_rows": manifest["retained_rows"], "splits": manifest["splits"],
                    }
                    record["metrics"] = metrics
                    record["comparison_to_local"] = _comparison(source, metrics, destination)
                    record["model_files_sha256"] = {p.name: _hash(p) for p in sorted((destination / "models").glob("*.npz"))}
                print("Обучение и анализ завершены. Исходные артефакты проверяются по SHA-256.", flush=True)
        after = _snapshot(source)
        code_after = {path.relative_to(source).as_posix(): _hash(path) for path in _source_files(source)}
        record["source_artifacts_unchanged"] = after == before and code_after == source_hashes
        if not record["source_artifacts_unchanged"]:
            raise RuntimeError("Исходные файлы изменились во время запуска; протокол не отмечен успешным.")
        record["status"] = "completed"
    except Exception as error:
        record["status"] = "failed"
        record["error"] = {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()}
        code_after = {path.relative_to(source).as_posix(): _hash(path) for path in _source_files(source)}
        record["source_artifacts_unchanged"] = _snapshot(source) == before and code_after == source_hashes
        with (destination / "stdout.log").open("a", encoding="utf-8") as log:
            log.write("\n" + traceback.format_exc())
        raise
    finally:
        record["completed_at_utc"] = _utc()
        record["elapsed_seconds"] = time.perf_counter() - started
        notebook.save(destination / "cloud_executed.ipynb", record["environment"])
        # Старый генератор содержит исторический CPU/числа: новый журнал заменяет
        # только тетрадь отдельного запуска, не тетрадь исходного проекта.
        if (destination / "experiments").is_dir():
            shutil.copyfile(destination / "cloud_executed.ipynb", destination / "experiments/research.ipynb")
        _json(destination / "cloud_run.json", record)
        sys.dont_write_bytecode = previous_bytecode
        for key, value in previous_env.items():
            if value is None:
                os.environ.pop(key, None)
            else:
                os.environ[key] = value
    downloads = _archive(destination)
    print(json.dumps({"status": record["status"], "runtime_kind": runtime_kind,
                      "cloud_execution_confirmed": record["cloud_execution_confirmed"],
                      "elapsed_seconds": record["elapsed_seconds"], "downloads": downloads}, ensure_ascii=False, indent=2))
    return record


def main() -> None:
    parser = argparse.ArgumentParser(description="Изолированное обучение в Colab с журналом фактической среды.")
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--dataset-mode", choices=("download", "cache"), default="download")
    parser.add_argument("--allow-local-smoke", action="store_true")
    args = parser.parse_args()
    run_cloud(args.source, args.run_dir, dataset_mode=args.dataset_mode, allow_local_smoke=args.allow_local_smoke)


if __name__ == "__main__":
    main()
