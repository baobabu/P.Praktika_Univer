# Отдельный запуск в Google Colab

Автор: Бочаров Вадим Сергеевич. Тема: «Интеллектуальный анализ и классификация веб-сайтов».

Фактический запуск от 12.12.2026 и оба выполненных notebook сохранены в
[experiments/colab_20261212](../experiments/colab_20261212/README.md).
Полный цикл занял 172,01 с; результаты после скачивания проверены независимо.

`src.ml.cloud_run.run_cloud(root_source, run_dir, dataset_mode='download', allow_local_smoke=False)`
загружает официальный архив UCI, готовит признаки и выполняет полный `train(run_cv=True)`:
train-only групповой CV для трех сетей, финальное обучение с ранней остановкой на validation,
диагностические метрики train/validation/test, графики и анализ ошибок. Baseline, эксперимент
очистки и внешняя оценка frozen model3 при этом не запускаются. Новый результат не подменяет
старые отчетные цифры и веса. Знакомое разделение test не является новой независимой оценкой.

Каталог результата должен быть новым и находиться вне дерева исходного проекта. Проверяется
SHA-256 всех исходных data/models/experiments и исходного кода до/после выполнения.
Скрипт не устанавливает пакеты, не посещает URL из набора и не меняет Git.

## Ячейки запуска

Сначала откройте Colab, подключите CPU runtime, клонируйте репозиторий в отдельный каталог
и зафиксируйте используемый commit. Замените `SOURCE` при другом расположении checkout.
Наличие подключенного Colab подтвердите также собственным сохраненным ноутбуком интерфейса.

```python
from pathlib import Path
import os, platform, subprocess, sys
SOURCE = Path('/content/P.Praktika_Univer')
VENV = Path('/content/practice-venv')
print(sys.version, platform.platform())
print(subprocess.check_output(['git', '-C', str(SOURCE), 'rev-parse', 'HEAD'], text=True))
```

Фактически проверенный вариант для Colab без `ensurepip`: создать venv без pip, затем
установить зависимости внешним pip с параметром `--python`. Этот способ не заменяет ядро
Colab и не требует его перезапуска. Последующий runner работает отдельным процессом venv.

```python
subprocess.run([sys.executable, '-m', 'venv', '--without-pip', str(VENV)], check=True)
install = subprocess.run(
    [sys.executable, '-m', 'pip', '--python', str(VENV / 'bin/python'),
     'install', '-r', str(SOURCE / 'requirements.txt')],
    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
print(install.stdout)
install.check_returncode()
```

Закрепленные версии присутствуют в PyPI и имеют CPython 3.12/3.13 Linux x86_64 wheels:
[NumPy 2.5.5](https://pypi.org/project/numpy/2.5.5/),
[pandas 3.1.2](https://pypi.org/project/pandas/3.1.2/),
[scikit-learn 1.10.0](https://pypi.org/project/scikit-learn/1.10.0/),
[Matplotlib 3.11.2](https://pypi.org/project/matplotlib/3.11.2/).
Python 3.12 — минимальная версия текущих NumPy/scikit-learn. Для ML непосредственно нужны
эти четыре пакета, tldextract и их зависимости; threadpoolctl приходит со scikit-learn.
Полный requirements также устанавливает зависимости веб-приложения/документов.
Наличие wheels не заменяет проверку успешной установки: сохраняйте stdout фактического pip.

```python
from datetime import datetime, timezone
RUN = Path('/content') / ('phiusiil_cloud_' + datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ'))
env = dict(os.environ, OPENBLAS_NUM_THREADS='2', OMP_NUM_THREADS='2', MPLBACKEND='Agg',
           PYTHONDONTWRITEBYTECODE='1', PYTHONIOENCODING='utf-8')
command = [str(VENV / 'bin/python'), '-m', 'src.ml.cloud_run',
           '--source', str(SOURCE), '--run-dir', str(RUN), '--dataset-mode', 'download']
print('Command:', command)
run = subprocess.run(command, cwd=SOURCE, env=env, stdout=subprocess.PIPE,
                     stderr=subprocess.STDOUT, text=True)
print(run.stdout)
run.check_returncode()
```

`MPLBACKEND='Agg'` заменяет унаследованный inline-backend Colab, который недоступен в отдельном venv.

`--dataset-mode cache` допустим, только если в source имеется официальный
`data/raw/phiusiil.zip`. Копируется исключительно этот архив; prepare заново проверяет его
SHA-256 и рассчитывает признаки. Чужие модели и внешние протоколы в run_dir не копируются.

```python
import json
record = json.loads((RUN / 'cloud_run.json').read_text())
assert record['status'] == 'completed'
assert record['runtime_kind'] == 'google_colab'
assert record['cloud_execution_confirmed'] and record['source_artifacts_unchanged']
print(record['environment'])
print(record['step_seconds'])
print(record['metrics']['models']['model3']['test'])
from google.colab import files
files.download(str(RUN / 'cloud_run_artifacts.zip'))
files.download(str(RUN / 'cloud_executed.ipynb'))
files.download(str(RUN / 'cloud_downloads.json'))
```

Отдельно сохраните сам ноутбук интерфейса через «Файл → Скачать → Скачать IPYNB»:
он содержит подготовку venv, команду запуска и фактический вывод Colab.

## Артефакты и границы доказательства

- `cloud_run.json`: status, среда, UTC-время, длительности prepare/train_full_cv, commit,
  хеши кода и исходных артефактов, набор/разделение, реальные метрики всех трех моделей,
  сравнение с локальным metrics.json, хеши новых весов.
- `stdout.log`: stdout/stderr подготовки, CV, fit и анализа.
- `cloud_executed.ipynb`: журнал действительно исполненных Python-ячеек этого процесса;
  outputs записаны при исполнении, ошибки тоже сохраняются. Метод исполнения указан в
  notebook.metadata.execution_method. Повторный запуск
  ячеек в существующий RUN_DIR блокируется. Для повторения используйте новый каталог и runner.
- `models/`, `experiments/`, `data/`: только результаты данного запуска; исторические CPU,
  статические цифры RESULTS.md и тетрадь из analyze заменяются фактическими сведениями внутри
  run_dir. Локальный analyze.py и исходные артефакты не редактируются.
- `source_snapshot/`, `installed_packages.txt`: снимок Python-кода, requirements и реально
  установленных пакетов. Транзитивные зависимости фиксируются в installed_packages.txt.
- `cloud_run_artifacts.zip`: полный архив данных, кода, моделей и результатов;
  `cloud_downloads.json` хранится рядом и содержит SHA-256 архива/тетради/манифеста.

`elapsed_seconds` охватывает запуск после первоначального снимка исходных SHA и до упаковки
ZIP; `train_full_cv` включает диагностику и построение графиков. CPU, видимые ОС ядра и
фактические потоки BLAS измеряются, а не берутся из прежнего отчета. В Linux без информации
о физических ядрах поле остается null. GPU не используется. Colab определяется по Linux,
каталогу `/content` и известному маркеру среды; это дополняет наблюдение интерфейса, а не
является криптографическим подтверждением провайдера. Полный env и токены не сохраняются.

Разрешенный локальный smoke: тот же CLI с `--allow-local-smoke`. Он обязательно получает
`runtime_kind='local_smoke'` и `cloud_execution_confirmed=false`; такой результат не доказывает
облачный запуск. Unit tests используют явно обозначенные заглушки вычислений и проверяют
изоляцию/протокол, а не качество модели: `python -m unittest tests.test_cloud_run`.
