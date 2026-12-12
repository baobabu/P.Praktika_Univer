"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Диагностика сохраненного эксперимента без переобучения.
"""
from __future__ import annotations

import base64
import io
import json
import shutil
from contextlib import redirect_stdout
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd

from .inference import ModelService
from .train import _plots


def analyze(root: Path, authoring_root: Path | None = None):
    root = Path(root)
    out = root / "experiments"
    metrics = json.loads((out / "metrics.json").read_text(encoding="utf-8"))
    history = json.loads((out / "train_history.json").read_text(encoding="utf-8"))
    manifest = json.loads((root / "data/manifest.json").read_text(encoding="utf-8"))
    metadata = json.loads((root / "models/metadata.json").read_text(encoding="utf-8"))
    frame = pd.read_csv(root / "data/processed/url_features.csv.gz", usecols=["target", "split", "https", "www_prefix", "path_length", "has_query", "has_fragment", "url_length"])
    rows = []
    for target, label in ((0, "legitimate"), (1, "phishing")):
        group = frame[frame.target == target]
        rows.append({"class": label, "rows": len(group), "https_fraction": float(group.https.mean()), "www_fraction": float(group.www_prefix.mean()), "root_path_fraction": float((group.path_length == 1).mean()), "query_fraction": float(group.has_query.mean()), "mean_url_length": float(group.url_length.mean())})
    bias = {"analysis_type": "post-hoc descriptive diagnostic; not used to retune the saved models", "class_profiles": rows, "finding_ru": "Все сохраненные легитимные URL имеют HTTPS, www и корневой путь; тестовая метрика отражает сильные особенности формирования набора.", "new_url_labels_assigned": False}
    (out / "data_bias_analysis.json").write_text(json.dumps(bias, ensure_ascii=False, indent=2), encoding="utf-8")
    service = ModelService(root)
    urls = ["https://docs.python.org/3/library/sqlite3.html", "https://docs.python.org/", "https://www.docs.python.org/", "https://numpy.org/doc/stable/", "https://numpy.org/", "https://www.numpy.org/", "https://example.com/a?x=1", "https://example.com/", "https://www.example.com/"]
    probes = []
    for url in urls:
        row = {"url": url, "verified_ground_truth": None, "network_requested": False}
        for name in (item["id"] for item in metadata["models"]):
            prediction = service.predict(url, model_name=name)
            row[name] = {"phishing_probability": prediction["probability"], "predicted_class": prediction["label"]}
        probes.append(row)
    (out / "url_variant_diagnostics.json").write_text(json.dumps({"purpose_ru": "Диагностика чувствительности к форме URL; это не размеченный независимый тест качества.", "probes": probes}, ensure_ascii=False, indent=2), encoding="utf-8")
    if bias["finding_ru"] not in metadata["limitations"]:
        metadata["limitations"].insert(0, bias["finding_ru"])
    metadata["limitations"] = list(dict.fromkeys(metadata["limitations"]))
    metadata["limitations"] = [item.replace("Тестовая выборка не применялась к обучению, ранней остановке и выбору модели. После получения тестовых метрик конфигурации не менялись.", "Для исходных моделей 1 и 2 test не применялся к обучению, ранней остановке и выбору. Модель 3 разработана позднее; ее оценка на том же test является диагностической.") for item in metadata["limitations"]]
    metadata["training_environment"] = {"cpu": "Intel Core i7-10700KF @ 3.80GHz", "physical_cores": 8, "logical_processors": 16, "OPENBLAS_NUM_THREADS": 2, "OMP_NUM_THREADS": 2, **metrics["environment"], "accelerator": "CPU"}
    (root / "models/metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    _plots(out, metrics["models"], history, None, None)
    if "model3" in metrics["models"]:
        render_model3_confusion(out, metrics["models"]["model3"]["test"])
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.5))
    axes[0].bar(["Легитимные", "Фишинговые"], [rows[0]["rows"], rows[1]["rows"]], color=["#32678b", "#b44b40"])
    axes[0].set(ylabel="Число URL", title="Классы после очистки")
    categories = ["HTTPS", "Префикс www", "Корневой путь"]
    pos = np.arange(3)
    for i, row in enumerate(rows):
        axes[1].bar(pos + (i - .5) * .32, [row["https_fraction"] * 100, row["www_fraction"] * 100, row["root_path_fraction"] * 100], width=.32, label=["Легитимные", "Фишинговые"][i], color=["#32678b", "#b44b40"][i])
    axes[1].set(xticks=pos, xticklabels=categories, ylim=(0, 110), ylabel="Доля URL, %", title="Особенности формирования набора")
    axes[1].legend()
    fig.tight_layout()
    fig.savefig(out / "dataset_profile.png", dpi=160)
    plt.close(fig)
    facts = {"feature_count": 64, "source": manifest, "models": {}, "environment": metadata["training_environment"], "selection": metrics["selection"], "total_training_seconds": metrics["total_training_seconds"], "objective": "mean binary cross entropy + (lambda/2) * sum squared weights; biases not regularized", "optimizer": {"name": "Adam", "beta1": .9, "beta2": .999, "epsilon": 1e-8, "batch_size": 1024}, "early_stopping_patience": 6, "normalization": "Train-only mean/std; std<1e-6 becomes 1; transformed values clipped to [-8,8]", "threshold": .5, "threshold_tuned": False, "bias_analysis": bias}
    for name, result in metrics["models"].items():
        cv = metrics.get("cross_validation") if name != "model3" else metrics.get("model3_cross_validation")
        facts["models"][name] = {**result, "epochs_run": len(history[name]), "cross_validation": cv["models"].get(name) if cv else None}
    facts["engineering_default"] = metrics.get("engineering_default")
    facts["model3_evaluation_status"] = metrics.get("model3_evaluation_status")
    facts["model3_total_seconds"] = metrics.get("model3_total_seconds")
    # Фоновое обучение пишет только в свой каталог эксперимента.
    # Экспорт в папку отчета разрешается исключительно явным аргументом автора.
    target = out
    (target / "chapter2_facts.json").write_text(json.dumps(facts, ensure_ascii=False, indent=2), encoding="utf-8")
    lines = ["# Результаты эксперимента", "", "Исходный этап: модель 2 выбрана по validation PR-AUC до открытия test. Последующий этап: доменная модель 3 добавлена для инвариантности к схеме/www/пути/запросу; ее оценка на прежнем test носит диагностический характер. Модель 3 выбрана в приложении по инженерному требованию устойчивости представления, а не по максимальной точности.", "", "| Модель | Выборка | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |", "|---|---|---:|---:|---:|---:|---:|---:|"]
    for name, result in metrics["models"].items():
        for split in ("train", "validation", "test"):
            value = result[split]
            lines.append(f"| {name} | {split} | {value['accuracy']:.6f} | {value['precision']:.6f} | {value['recall']:.6f} | {value['f1']:.6f} | {value['roc_auc']:.6f} | {value['pr_auc']:.6f} |")
    lines += ["", "Положительный класс — фишинг. Порог 0,5 фиксирован. PR-AUC — average precision.", "", "## Ограничения", *["- " + item for item in metadata["limitations"]]]
    summary = "\n".join(lines)
    summary += "\n\n## Диагностика смещения данных\n\nВсе 134849 легитимных URL после очистки имеют HTTPS, www и корневой путь. Высокую метрику нельзя переносить на обычные глубокие ссылки. Например, сохраненная модель 2 оценивает `https://docs.python.org/3/library/sqlite3.html` как фишинг с вероятностью 0,999976, а вариант `https://www.docs.python.org/` — 0,004968. Адреса не посещались; метки независимой истины им не назначались. Это проверка чувствительности, которая выявила ограничение, а не новый размеченный тест. Исходные модели 1 и 2 не менялись; после проверки добавлена отдельная модель 3. Для эксплуатации нужен независимый корпус с сопоставимым сбором обоих классов.\n\n## Фактическое обучение\n\n"
    for name, result in facts["models"].items():
        summary += f"- {name}: архитектура {result['architecture']}, {result['parameter_count']} параметров, выполнено {result['epochs_run']} эпох, лучшая эпоха {result['best_epoch']}, обучение {result['training_seconds']:.4f} с.\n"
    summary += "\nCPU Intel Core i7-10700KF @3,80 GHz, 8 ядер / 16 логических процессоров; OPENBLAS_NUM_THREADS=2, OMP_NUM_THREADS=2. GPU не использовался.\n"
    summary += "\n## Последующая доменная модель\n\nМодель 3 использует ту же фиксированную архитектуру и параметры, что модель 1, но получает признаки канонической записи HTTPS + имя узла без www + корневой путь. Схема, порт, путь и запрос оригинала исключены. Это снижает зависимость от способа сбора данных и одновременно не позволяет отличать страницы одного узла. На использованном ранее test получены 84,23099% Accuracy и 71,73635% полноты фишинга: 4854 фишинговых адреса пропущены, 1066 легитимных ошибочно отмечены. Варианты docs.python.org получают P=0,469501; numpy.org — 0,047283; example.com — 0,170592 независимо от www, пути и запроса.\n"
    summary += "\n## Разрыв обучение / тест\n\n" + "\n".join(f"- {name}: Accuracy(train) − Accuracy(test) = {value['train_test_accuracy_gap']:.6f}." for name, value in metrics["models"].items())
    (out / "RESULTS.md").write_text(summary, encoding="utf-8")
    render_architecture(out)
    if authoring_root is not None:
        authoring_root = Path(authoring_root)
        (authoring_root / "report_drafts").mkdir(parents=True, exist_ok=True)
        (authoring_root / "report_assets").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out / "chapter2_facts.json", authoring_root / "report_drafts/chapter2_facts.json")
        shutil.copyfile(out / "neural_architecture.png", authoring_root / "report_assets/neural_architecture.png")
        if (out / "confusion_model3.png").exists():
            shutil.copyfile(out / "confusion_model3.png", authoring_root / "report_assets/confusion_model3.png")
    build_notebook(root)
    print(json.dumps({"facts": str(target / "chapter2_facts.json"), "notebook": str(out / "research.ipynb"), "models": {name: {key: value[key] for key in ("epochs_run", "best_epoch", "parameter_count", "training_seconds")} for name, value in facts["models"].items()}}, ensure_ascii=False, indent=2))


def render_architecture(destination: Path):
    """Схема для печати шириной 166 мм; подписи после вставки не мельче 11 пт."""
    destination.mkdir(parents=True, exist_ok=True)
    with plt.rc_context({"font.family": "Times New Roman", "font.size": 12}):
        fig = plt.figure(figsize=(6.7, 3.7))
        ax = fig.add_axes((0, 0, 1, 1))
        ax.set_xlim(0, 6.7)
        ax.set_ylim(0, 3.7)
        ax.axis("off")
        ax.text(3.35, 3.40, "Архитектура глубокой нейронной сети", ha="center", fontsize=15, fontweight="bold")
        ax.text(3.35, 3.02, "Модели 1 и 3: 2753 обучаемых параметра", ha="center", fontsize=13)
        positions = [(.15, "Вход\n64 признака"), (1.46, "Скрытый 1\n32, ReLU"), (2.77, "Скрытый 2\n16, ReLU"), (4.08, "Скрытый 3\n8, ReLU"), (5.39, "Выход: 1\nsigmoid\nP(фишинг)")]
        for i, (x, label) in enumerate(positions):
            patch = FancyBboxPatch((x, 1.78), 1.10, .91, boxstyle="round,pad=0.025,rounding_size=0.025", facecolor="#edf3f7" if i < 4 else "#dceadf", edgecolor="#314b5d", linewidth=1)
            ax.add_patch(patch)
            ax.text(x + .55, 2.235, label, ha="center", va="center", fontsize=12, linespacing=1.25)
            if i < 4:
                ax.annotate("", xy=(positions[i + 1][0] - .035, 2.235), xytext=(x + 1.135, 2.235), arrowprops={"arrowstyle": "->", "color": "#314b5d", "lw": 1.1, "shrinkA": 0, "shrinkB": 0})
        ax.text(3.35, 1.28, "Модель 2: 64 → 96 → 48 → 24 → 1\n12 097 параметров, ReLU / sigmoid", ha="center", va="center", fontsize=13, linespacing=1.3)
        ax.text(3.35, .50, "Модели 1–2: признаки полного URL\nМодель 3: имя узла без www", ha="center", va="center", fontsize=12, linespacing=1.3)
        fig.savefig(destination / "neural_architecture.png", dpi=300)
        plt.close(fig)


def render_model3_confusion(destination: Path, test_metrics: dict):
    """Крупная матрица итогового варианта с явной оговоркой о статусе оценки."""
    destination.mkdir(parents=True, exist_ok=True)
    matrix = np.asarray(test_metrics["confusion_matrix"])
    fig, ax = plt.subplots(figsize=(6.6, 5.3))
    ax.imshow(matrix, cmap="Blues")
    for (i, j), value in np.ndenumerate(matrix):
        ax.text(j, i, f"{value:,}".replace(",", " "), ha="center", va="center", fontsize=20, color="white" if value > matrix.max() / 2 else "black")
    ax.set_xticks([0, 1], labels=["Легитимный", "Фишинговый"], fontsize=13)
    ax.set_yticks([0, 1], labels=["Легитимный", "Фишинговый"], fontsize=13)
    ax.set_xlabel("Предсказанный класс", fontsize=14, labelpad=10)
    ax.set_ylabel("Истинный класс", fontsize=14, labelpad=10)
    ax.set_title("Матрица ошибок доменной модели 3", fontsize=15, pad=15)
    fig.text(.5, .075, "37 542 адреса, фиксированный порог 0,5", ha="center", fontsize=11)
    fig.text(.5, .025, "Последующая диагностика на ранее просмотренной тестовой части", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .13, 1, 1))
    fig.savefig(destination / "confusion_model3.png", dpi=180)
    plt.close(fig)


def build_notebook(root: Path):
    cells = []
    scope = {"__name__": "__notebook__"}
    count = 0

    def markdown(text):
        cells.append({"cell_type": "markdown", "metadata": {}, "source": text.splitlines(keepends=True)})

    def code(source, execution_source=None):
        nonlocal count
        count += 1
        output = io.StringIO()
        with redirect_stdout(output):
            exec(execution_source or source, scope)
        outputs = [{"output_type": "stream", "name": "stdout", "text": output.getvalue().splitlines(keepends=True)}] if output.getvalue() else []
        cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "source": source.splitlines(keepends=True), "outputs": outputs})

    def figure(path, title):
        nonlocal count
        count += 1
        source = f"from IPython.display import display, Image\ndisplay(Image(filename=str(ROOT / 'experiments/{path.name}')))"
        cells.append({"cell_type": "code", "execution_count": count, "metadata": {}, "source": source.splitlines(keepends=True), "outputs": [{"output_type": "display_data", "metadata": {}, "data": {"image/png": base64.b64encode(path.read_bytes()).decode(), "text/plain": [title]}}]})

    markdown("# Интеллектуальный анализ и классификация веб-сайтов\n\n**Бочаров Вадим Сергеевич.** Воспроизводимый эксперимент бинарной классификации URL. Проект — учебный прототип. Исходные данные UCI PhiUSIIL (Prasad, Chandra, 2024), CC BY 4.0.\n\nСохраненные числовые результаты получены реальным запуском `src.ml.prepare` и `src.ml.train`; ячейки ниже прочитаны и выполнены над этими артефактами. Полное переобучение выключено по умолчанию, чтобы просмотр не заменял проверенные файлы. Адреса из набора не посещаются.")
    source = "from pathlib import Path\nimport sys, json\nimport pandas as pd\nROOT = Path.cwd()\nif not (ROOT / 'data/manifest.json').is_file() and (ROOT.parent / 'data/manifest.json').is_file():\n    ROOT = ROOT.parent\nif str(ROOT) not in sys.path:\n    sys.path.insert(0, str(ROOT))\nmanifest = json.loads((ROOT / 'data/manifest.json').read_text(encoding='utf-8'))\nprint('Исходные строки:', manifest['source_rows'])\nprint('После очистки:', manifest['retained_rows'])\nprint('Признаки:', manifest['feature_count'])\nprint('SHA-256 CSV:', manifest['csv_sha256'])"
    # При создании тетради аргумент root уже задан приложением: его нельзя
    # заменять родителем из-за отсутствия исходников в каталоге данных.
    execution_source = source.replace("ROOT = Path.cwd()\nif not (ROOT / 'data/manifest.json').is_file() and (ROOT.parent / 'data/manifest.json').is_file():\n    ROOT = ROOT.parent", f"ROOT = Path({str(root)!r})")
    code(source, execution_source)
    markdown("## Подготовка данных\n\nИспользуются только URL и исходная метка. 1 в исходнике означает легитимный адрес; целевая переменная модели 1 означает фишинг. 64 признака повторно вычисляются из URL. Все готовые признаки UCI исключены. Невалидные адреса, конфликтующие дубликаты и повторные нормализованные URL исключены.\n\nГруппировка по зарегистрированному домену использует офлайн-снимок PSL. GroupShuffleSplit делит группы в пропорциях 70/15/15, seed 42 и 43. Один домен не встречается в разных выборках. Среднее и стандартное отклонение вычисляются только на train.")
    code("print(pd.DataFrame(manifest['splits']).T.to_string())\nprint('Пересечений доменов:', manifest['group_overlap'])\nprint('Исключено невалидных:', manifest['invalid_rows'])\nprint('Конфликтующие строки:', manifest['conflicting_label_rows_removed'])\nprint('Дубликаты:', manifest['duplicate_normalized_urls_removed'])")
    figure(root / "experiments/dataset_profile.png", "Распределение классов и смещение данных")
    markdown("## Математическая модель\n\nСтандартизация: zⱼ = clip((xⱼ − μⱼ) / sⱼ, −8, 8). Три скрытых слоя: hₗ = max(0, hₗ₋₁Wₗ + bₗ). Выход p = sigmoid(h₃W₄ + b₄) оценивает фишинг.\n\nФункция оптимизации: L = −(1/N)Σ[yᵢ ln(pᵢ) + (1−yᵢ)ln(1−pᵢ)] + (λ/2)Σ||Wₗ||². Смещения не регуляризуются. В журнале отображается BCE без L2-добавки; градиенты весов включают λW. Adam: β₁=0,9, β₂=0,999, ε=10⁻⁸, размер пакета 1024. Ранняя остановка по валидационной BCE, ожидание 6 эпох.\n\nБазовая сеть 64–32–16–8–1: скорость обучения 0,001, L2 0,0001. Расширенная 64–96–48–24–1: скорость обучения 0,0007, L2 0,0003. Порог 0,5 фиксирован, не подбирался. Рост емкости не гарантирует улучшения всех показателей.")
    markdown("## Воспроизведение полного эксперимента\n\nУстановите зависимости проекта. Чтобы заново скачать/подготовить данные и обучить сети, измените `REBUILD` на `True`. Будут перезаписаны артефакты. Сетевой доступ нужен только для архива UCI, если его нет локально. Параметры BLAS задаются до запуска Python: OPENBLAS_NUM_THREADS=2, OMP_NUM_THREADS=2.")
    code("REBUILD = False\nif REBUILD:\n    from src.ml.prepare import prepare\n    from src.ml.train import train\n    prepare(ROOT)\n    train(ROOT, run_cv=True)\nelse:\n    print('Показаны сохраненные результаты; обучение не перезапускалось.')")
    markdown("## Кросс-валидация\n\n3-fold GroupKFold на заранее выбранных группах только из train (около 45000 строк). Для каждого fold отдельный scaler, бюджет 8 эпох. Это сокращенный CV для сравнения конфигураций; внешние validation/test не используются.")
    code("metrics = json.loads((ROOT / 'experiments/metrics.json').read_text(encoding='utf-8'))\ncv = metrics['cross_validation']\nif cv is not None:\n    print('Строк CV:', cv['subset_rows'], '; групп:', cv['subset_groups'])\n    print(pd.DataFrame({name: value['mean'] for name, value in cv['models'].items()}).T.to_string())\nelse:\n    print('В данном повторном запуске кросс-валидация пропущена.')")
    markdown("## Финальное обучение и независимая оценка\n\nОбе сети обучены на полном train. По PR-AUC validation выбрана модель 2, затем один раз вычислены тестовые метрики. После просмотра test конфигурации не менялись. Положительный класс — фишинг. PR-AUC рассчитана как average precision.")
    code("rows = []\nfor name, result in metrics['models'].items():\n    for split in ('train', 'validation', 'test'):\n        m = result[split]\n        rows.append({'model': name, 'split': split, **{k: m[k] for k in ('accuracy','precision','recall','f1','roc_auc','pr_auc')}})\nprint(pd.DataFrame(rows).to_string(index=False))\nprint('Выбор:', metrics['selection'])")
    for filename, title in (("training_history.png", "Кривые обучения"), ("roc_pr.png", "ROC и точность–полнота"), ("confusion_matrix.png", "Матрицы ошибок")):
        figure(root / "experiments" / filename, title)
    markdown("## Последующая инженерная итерация: модель 3\n\nПосле изучения исходных результатов обнаружена зависимость от формата URL. Добавлена отдельная модель с каноническим именем узла без www, пути, запроса, схемы и порта оригинала. Архитектура 64–32–16–8–1 и параметры фиксированы как у базовой сети; новый поиск гиперпараметров не проводился. Исходные сети 1 и 2 не изменены.\n\nМодель 3 стала вариантом приложения по умолчанию из-за инвариантности к форме ссылки. Ее показатели на повторно использованном test — **диагностические**, а не независимое доказательство улучшения. Разные страницы одного узла теперь получают одинаковую оценку; атакующие пути и взломанные страницы не различаются.")
    code("diagnostic = json.loads((ROOT / 'experiments/diagnostic_model3.json').read_text(encoding='utf-8'))\nprint('Инвариантность:', diagnostic['variant_invariance_passed'])\nprint('Статус оценки:', diagnostic['test_status_ru'])\nprint('Метрики модели 3:', diagnostic['result']['test'])\nprint(pd.DataFrame([{'url': p['url'], 'P_phishing_model3': p['probability']} for p in diagnostic['probes']]).to_string(index=False))")
    markdown("## Ошибки, устойчивость и ограничения\n\nВ корпусе **все** легитимные URL имеют HTTPS, www и корневой путь. Поэтому высокая точность исходных сетей в test не доказывает полезность для новых реальных сайтов. Диагностические URL не посещались, и им не назначаются неподтвержденные эталонные метки. Для промышленного применения необходим независимый временной набор, где легитимные и фишинговые URL собраны сопоставимо.\n\nМодель 2 немного уступает базовой по тестовой Accuracy/F1, но немного лучше по ROC-AUC/PR-AUC; исходный выбор по validation не меняется задним числом. Отсутствие заметного разрыва train/test не исключает смещение источника.")
    code("analysis = json.loads((ROOT / 'experiments/error_analysis.json').read_text(encoding='utf-8'))\nprint('Ошибки исходной модели 2:', analysis['errors'])\nprint('Ложные пропуски:', analysis['false_negatives'], '; ложные срабатывания:', analysis['false_positives'])\nm3 = metrics['models']['model3']['test']\nprint('Модель 3: ложные пропуски', m3['fn'], '; ложные срабатывания', m3['fp'])\nprobes = json.loads((ROOT / 'experiments/url_variant_diagnostics.json').read_text(encoding='utf-8'))['probes']\nprint(pd.DataFrame([{'url': p['url'], 'P_phishing_model2':p['model2']['phishing_probability']} for p in probes]).to_string(index=False))")
    markdown("## Использование сохраненных моделей\n\nСервис работает локально, без открытия URL. Можно переключать model1/model2/model3 и порог. По умолчанию используется модель 3. Возвращаемая вероятность не прошла отдельную калибровку и не является гарантией безопасности.")
    code("from src.ml.service import ModelService\nservice = ModelService(ROOT)\nresult = service.predict('https://www.example.com/')\nprint({k: result[k] for k in ('normalized_url','label','probability','model_name')})\nprint(' / '.join(result['warnings']))")
    markdown("## Источник\n\nPrasad A., Chandra S. PhiUSIIL Phishing URL (Website). UCI Machine Learning Repository. 2024. DOI: 10.1016/j.cose.2023.103545. https://archive.ics.uci.edu/dataset/967/phiusiil+phishing+url+dataset. Лицензия CC BY 4.0. Метаданные загрузки и SHA-256 сохранены в data/manifest.json.")
    from .research_notebook import append_research_cells
    append_research_cells(root, markdown, code)
    notebook = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": scope['metrics']["environment"]["python"]}}, "nbformat": 4, "nbformat_minor": 5}
    for i, cell in enumerate(cells):
        cell["id"] = f"cell-{i+1:02d}"
    (root / "experiments/research.ipynb").write_text(json.dumps(notebook, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    analyze(Path(__file__).resolve().parents[2])
