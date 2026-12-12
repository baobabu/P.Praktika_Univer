# Отдельный повтор обучения

Тип среды: google_colab.

Это воспроизведение заранее известных конфигураций на прежнем разделении PhiUSIIL. Тест уже изучался при разработке: это проверка воспроизводимости, а не новая независимая оценка. Внешние протоколы и их метрики относятся к прежним локальным весам и сюда не переносятся.

Исходный выбор по validation: model2; вариант приложения: model3. Фиксированный порог: 0,5.

| Модель | Выборка | Accuracy | Precision | Recall | F1 | ROC-AUC | PR-AUC |
|---|---|---:|---:|---:|---:|---:|---:|
| model1 | train | 0.99688061 | 0.99955522 | 0.99283995 | 0.99618627 | 0.99844915 | 0.99863467 |
| model1 | validation | 0.99711052 | 0.99976637 | 0.99396086 | 0.99685516 | 0.99848850 | 0.99888783 |
| model1 | test | 0.99730968 | 0.99964881 | 0.99446838 | 0.99705187 | 0.99844484 | 0.99881328 |

model1: [64, 32, 16, 8, 1]; лучшая эпоха 11; fit 11.258776793000038 с.

| model2 | train | 0.99693687 | 0.99973921 | 0.99279425 | 0.99625462 | 0.99851494 | 0.99868904 |
| model2 | validation | 0.99708377 | 0.99976636 | 0.99390279 | 0.99682595 | 0.99869344 | 0.99898683 |
| model2 | test | 0.99725641 | 0.99982433 | 0.99417724 | 0.99699279 | 0.99846455 | 0.99883955 |

model2: [64, 96, 48, 24, 1]; лучшая эпоха 14; fit 14.428125658999988 с.

| model3 | train | 0.83284052 | 0.90366496 | 0.66335578 | 0.76508416 | 0.87525212 | 0.87889821 |
| model3 | validation | 0.83666426 | 0.91689169 | 0.70983102 | 0.80018329 | 0.89183135 | 0.90824657 |
| model3 | test | 0.84230995 | 0.92036456 | 0.71736346 | 0.80628272 | 0.89031239 | 0.90796976 |

model3: [64, 32, 16, 8, 1]; лучшая эпоха 23; fit 9.610963899000012 с.


Фактическая среда:
```json
{
  "python": "3.13.18",
  "python_executable": "/content/practice-venv/bin/python",
  "platform": "Linux-6.6.159+-x86_64-with-glibc2.39",
  "machine": "x86_64",
  "cpu": "Intel(R) Xeon(R) CPU @ 2.20GHz",
  "physical_cores": 1,
  "logical_processors": 2,
  "affinity_processors": 2,
  "memory_total_kib": 13286932,
  "cpu_count_scope": "processors/cores exposed to this OS; not provider hardware inventory",
  "packages": {
    "numpy": "2.5.5",
    "pandas": "3.1.2",
    "scikit-learn": "1.10.0",
    "scipy": "1.18.1",
    "matplotlib": "3.11.2",
    "tldextract": "5.4.0",
    "threadpoolctl": "3.8.0",
    "joblib": "1.6.0",
    "Flask": "3.1.3"
  },
  "threadpools": [
    {
      "user_api": "blas",
      "internal_api": "openblas",
      "num_threads": 2,
      "prefix": "libscipy_openblas",
      "filepath": "/content/practice-venv/lib/python3.13/site-packages/scipy.libs/libscipy_openblas-5f890258.so",
      "version": "0.3.31.dev",
      "threading_layer": "pthreads",
      "architecture": "Haswell"
    },
    {
      "user_api": "openmp",
      "internal_api": "openmp",
      "num_threads": 2,
      "prefix": "libgomp",
      "filepath": "/content/practice-venv/lib/python3.13/site-packages/scikit_learn.libs/libgomp-6a29c32d.so.1.0.0",
      "version": null
    },
    {
      "user_api": "blas",
      "internal_api": "openblas",
      "num_threads": 2,
      "prefix": "libscipy_openblas",
      "filepath": "/content/practice-venv/lib/python3.13/site-packages/numpy.libs/libscipy_openblas64_-4b78795a.so",
      "version": "0.3.34.237.2",
      "threading_layer": "pthreads",
      "architecture": "Haswell"
    }
  ],
  "blas_threads_max": 2,
  "OPENBLAS_NUM_THREADS": "2",
  "OMP_NUM_THREADS": "2",
  "accelerator": "CPU",
  "gpu_used": false,
  "colab_marker_names": [
    "COLAB_RELEASE_TAG",
    "COLAB_BACKEND_VERSION",
    "COLAB_JUPYTER_IP",
    "COLAB_JUPYTER_TRANSPORT"
  ],
  "colab_runtime_detected": true,
  "provider_detection": "Linux + /content + known Colab environment marker; UI observation retained separately"
}
```

Все три конфигурации прошли train-only 3-fold group CV. Оригинальные артефакты не заменены. GPU не используется. Адреса набора не посещаются. CPU/потоки измерены в этом процессе.