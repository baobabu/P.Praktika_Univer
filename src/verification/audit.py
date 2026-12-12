"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Проверка воспроизводимости артефактов без обучения и изменения базы приложения.
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import platform
import socket
import time
from contextlib import ExitStack
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from .checks import compare_metrics, digest, independent_binary_metrics, require, validate_dataset, validate_schema, validate_weights
from .code_count import count_project


REQUIRED_FILES = (
    'main.py', 'requirements.txt', 'README.md', 'experiments/research.ipynb',
    'data/manifest.json', 'data/raw/phiusiil.zip', 'data/raw/PhiUSIIL_Phishing_URL_Dataset.csv',
    'data/processed/dataset.npz', 'data/processed/domain_features.npz', 'data/processed/url_features.csv.gz',
    'data/processed/excluded.csv', 'models/metadata.json', 'models/model1.npz', 'models/model2.npz',
    'models/model3.npz', 'models/selected.npz', 'experiments/metrics.json',
    'experiments/selection_before_test.json', 'experiments/diagnostic_model3.json', 'src/web/schema.sql',
)


class Audit:
    def __init__(self, root: Path):
        self.root = root.resolve()
        self.checks = []
        self.warnings = []
        self.started = time.perf_counter()

    def check(self, name: str, function):
        start = time.perf_counter()
        try:
            details = function()
            entry = {'name': name, 'status': 'passed', 'details': details}
        except Exception as error:
            entry = {'name': name, 'status': 'failed', 'error': f'{type(error).__name__}: {error}'}
        entry['seconds'] = round(time.perf_counter() - start, 6)
        self.checks.append(entry)
        print(f"[{entry['status']}] {name}", flush=True)
        return entry.get('details')

    def read_json(self, path: str):
        return json.loads((self.root / path).read_text(encoding='utf-8-sig'))

    def required_files(self):
        missing = [name for name in REQUIRED_FILES if not (self.root / name).is_file()]
        require(not missing, f'Отсутствуют файлы: {missing}')
        return {'files': list(REQUIRED_FILES)}

    def imports(self):
        versions = {}
        for name in ('numpy', 'pandas', 'sklearn', 'flask', 'tldextract', 'matplotlib', 'docx', 'threadpoolctl'):
            module = importlib.import_module(name)
            versions[name] = getattr(module, '__version__', 'import OK')
        pinned = {}
        for line in (self.root / 'requirements.txt').read_text(encoding='utf-8-sig').splitlines():
            line = line.strip()
            if not line or line.startswith('#'):
                continue
            require('==' in line, f'Версия зависимости не зафиксирована: {line}')
            package, expected = line.split('==', 1)
            actual = importlib.metadata.version(package)
            require(actual == expected, f'{package}: установлена {actual}, ожидается {expected}')
            pinned[package] = actual
        return {'imported': versions, 'requirements_versions': pinned}

    def hashes(self, manifest, metadata, diagnostic):
        expected = {
            'data/raw/phiusiil.zip': manifest['archive_sha256'],
            'data/raw/PhiUSIIL_Phishing_URL_Dataset.csv': manifest['csv_sha256'],
            'data/processed/url_features.csv.gz': manifest['feature_csv_sha256'],
            'data/processed/domain_features.npz': diagnostic['domain_feature_sha256'],
        }
        expected.update({f'models/{name}.npz': value for name, value in metadata['model_files_sha256'].items()})
        expected['models/selected.npz'] = metadata['model_files_sha256'][metadata['selected_model']]
        actual = {name: digest(self.root / name) for name in expected}
        for name, value in expected.items():
            require(actual[name] == value, f'Не совпал SHA-256: {name}')
        actual['data/processed/dataset.npz'] = digest(self.root / 'data/processed/dataset.npz')
        return {'sha256': actual, 'dataset_npz_note_ru': 'Хеш dataset.npz измерен сейчас; независимый эталон в manifest отсутствует. Содержимое сверяется с CSV.', 'original_models_note_ru': 'model1/model2 совпали с хешами, сохраненными в metadata. Отдельной независимой временной аттестации хешей до model3 нет.'}

    def data(self, manifest):
        with np.load(self.root / 'data/processed/dataset.npz', allow_pickle=False) as archive:
            self.dataset = {key: archive[key] for key in archive.files}
        counts = validate_dataset(self.dataset, manifest['feature_count'])
        compare_metrics(counts, manifest['splits'], 0)
        require(len(self.dataset['y']) == manifest['retained_rows'], 'Число сохраненных строк')
        require(len(set(self.dataset['groups'])) == manifest['unique_registered_domains'], 'Число доменов')
        with np.load(self.root / 'data/processed/domain_features.npz', allow_pickle=False) as archive:
            self.domain_x = archive['x']
        require(self.domain_x.shape == self.dataset['x'].shape and np.isfinite(self.domain_x).all(), 'Неверные доменные признаки')
        return {'splits': counts, 'full_coverage': True, 'row_overlap': 0, 'domain_overlap': 0, 'feature_shape': list(self.dataset['x'].shape), 'domain_feature_shape': list(self.domain_x.shape)}

    def sources(self, manifest):
        from src.ml.features import normalize_url
        source_path = self.root / 'data/raw/PhiUSIIL_Phishing_URL_Dataset.csv'
        source = pd.read_csv(source_path, usecols=['URL', 'label'])
        columns = pd.read_csv(source_path, nrows=0).columns
        require(len(source) == manifest['source_rows'] and len(columns) == manifest['source_columns'], 'Размер исходного CSV')
        require({str(k): int(v) for k, v in source.label.value_counts().items()} == manifest['source_label_counts'], 'Число исходных классов')
        require(manifest['source_labels'] == {'0': 'phishing', '1': 'legitimate'}, 'Исходная семантика меток')
        require(manifest['model_target'] == {'0': 'legitimate', '1': 'phishing'}, 'Семантика model target')
        cleaned = pd.read_csv(self.root / 'data/processed/url_features.csv.gz')
        self.cleaned = cleaned
        indexes = cleaned.original_row.to_numpy()
        require(len(cleaned) == manifest['retained_rows'] and len(set(indexes)) == len(indexes), 'Индексы исходных строк')
        require(((indexes >= 0) & (indexes < len(source))).all(), 'Ссылка на несуществующую исходную строку')
        require(np.array_equal(1 - source.label.to_numpy()[indexes], cleaned.target.to_numpy()), 'Неверное преобразование 1 - source label')
        require(np.array_equal(cleaned.target.to_numpy(), self.dataset['y']), 'Цель CSV/NPZ различается')
        require(np.array_equal(cleaned.group.to_numpy(dtype=str), self.dataset['groups']), 'Группы CSV/NPZ различаются')
        require(np.allclose(cleaned[manifest['feature_names']].to_numpy(dtype=np.float32), self.dataset['x'], rtol=0, atol=1e-6), 'Признаки CSV/NPZ различаются')
        for name in ('train', 'validation', 'test'):
            require((cleaned.iloc[self.dataset[name]]['split'] == name).all(), f'CSV split != NPZ: {name}')
        # Повторяем только учет исключений, не вызывая prepare и не записывая данные.
        normalized, labels, invalid = [], [], []
        for index, (url, label) in enumerate(zip(source.URL, source.label)):
            try:
                require(label in (0, 1), 'Неверная исходная метка')
                normalized.append(normalize_url(str(url)))
                labels.append(int(label))
            except (ValueError, AssertionError):
                invalid.append(index)
        seen = {}
        for url, label in zip(normalized, labels):
            seen.setdefault(url, set()).add(label)
        conflicts = {url for url, values in seen.items() if len(values) > 1}
        conflicting_count = sum(url in conflicts for url in normalized)
        valid = [url for url in normalized if url not in conflicts]
        duplicates = len(valid) - len(set(valid))
        counts = {'invalid_rows': len(invalid), 'conflicting_label_rows_removed': conflicting_count, 'duplicate_normalized_urls_removed': duplicates, 'retained_rows': len(set(valid))}
        compare_metrics(counts, {key: manifest[key] for key in counts}, 0)
        require(sum(counts.values()) == len(source), 'Баланс очистки не сходится')
        excluded = pd.read_csv(self.root / 'data/processed/excluded.csv')
        require(set(excluded.original_row) == set(invalid), 'Протокол исключений отличается')
        require(list(dict.fromkeys(valid)) == cleaned.url.tolist(), 'Порядок или состав очищенных URL отличается')
        return {'source_rows': len(source), 'source_columns': len(columns), 'cleaning': counts, 'every_target_checked': len(cleaned), 'source_to_target': 'target = 1 - source_label', 'feature_csv_matches_npz': True}

    def domain_groups(self):
        import tldextract
        from urllib.parse import urlsplit
        extractor = tldextract.TLDExtract(suffix_list_urls=(), cache_dir=None, include_psl_private_domains=False)
        for index, url in enumerate(self.cleaned.url):
            parsed = extractor(url)
            expected = parsed.top_domain_under_public_suffix or parsed.fqdn or urlsplit(url).hostname or ''
            require(expected == self.dataset['groups'][index], f'Доменная группа не совпала: строка {index}')
        return {'rows_recomputed': len(self.cleaned), 'psl_mode': 'offline bundled ICANN, private domains excluded'}

    def model(self, name, metadata, metrics):
        from src.ml.network import DeepMLP
        from src.ml.metrics import evaluate
        config = next(item for item in metadata['models'] if item['id'] == name)
        path = self.root / 'models' / f'{name}.npz'
        shapes = validate_weights(path, config['architecture'])
        require(shapes['parameter_count'] == metrics['models'][name]['parameter_count'], 'Количество параметров')
        model = DeepMLP.load(path)
        x = self.domain_x if config.get('feature_mode') == 'canonical_hostname' else self.dataset['x']
        train_x = x[self.dataset['train']]
        mean = train_x.mean(axis=0).astype(np.float32)
        scale = train_x.std(axis=0).astype(np.float32)
        scale[scale < 1e-6] = 1.
        require(np.allclose(mean, model.mean, rtol=0, atol=1e-6) and np.allclose(scale, model.scale, rtol=0, atol=1e-6), 'Нормализатор не воспроизводится по train')
        comparisons = {}
        for split in ('train', 'validation', 'test'):
            indexes = self.dataset[split]
            y = self.dataset['y'][indexes]
            probabilities = model.predict_proba(x[indexes])
            recalculated = evaluate(y, probabilities, threshold=.5)
            delta = compare_metrics(recalculated, metrics['models'][name][split])
            independent = independent_binary_metrics(y, probabilities)
            compare_metrics(recalculated, independent)
            comparisons[split] = {'maximum_absolute_metric_difference': delta, 'independent': independent}
        return {'weights': shapes, 'train_only_scaler_reproduced': True, 'splits': comparisons}

    def selection(self, metadata, metrics, diagnostic):
        original = self.read_json('experiments/selection_before_test.json')
        require(original['selected_model'] == metrics['selection']['selected_model'] == metadata['original_validation_selected_model'], 'Исходный выбор модели не согласован')
        require(original['test_used_for_selection'] is False and original['threshold'] == .5, 'Протокол выбора использует test или иной порог')
        expected = max(original['validation_scores'], key=original['validation_scores'].get)
        require(expected == original['selected_model'], 'Исходный выбор не максимизирует validation AP')
        for name, value in original['validation_scores'].items():
            compare_metrics(value, metrics['models'][name]['validation']['pr_auc'])
        selected = metadata['selected_model']
        compare_metrics(metadata['test_metrics'], metrics['models'][selected]['test'])
        compare_metrics(diagnostic['result'], metrics['models']['model3'])
        require(metadata['dataset_sha256'] == self.read_json('data/manifest.json')['csv_sha256'], 'Metadata привязана к другому датасету')
        return {'original_validation_selected_model': expected, 'engineering_default': selected, 'model3_evaluation': 'post_hoc_diagnostic', 'default_test_metrics_consistent': True}

    def features_and_invariance(self, metadata):
        from src.ml.features import FEATURE_NAMES, domain_features, extract_features, vectorize
        from src.ml.inference import ModelService
        require(metadata['feature_names'] == list(FEATURE_NAMES), 'Имена признаков metadata/code')
        # Фиксированная выборка проверяет соответствие кэша живому конвейеру.
        indexes = np.linspace(0, len(self.cleaned) - 1, 257, dtype=int)
        for index in indexes:
            url = self.cleaned.iloc[index].url
            require(np.allclose(vectorize(extract_features(url)[1]), self.dataset['x'][index], rtol=0, atol=1e-6), f'Признаки URL: строка {index}')
            require(np.allclose(vectorize(domain_features(url)[1]), self.domain_x[index], rtol=0, atol=1e-6), f'Доменные признаки: строка {index}')
        service = ModelService(self.root)
        probes = []
        for host in ('example.com', 'docs.python.org', 'numpy.org'):
            variants = [f'https://{host}/', f'http://www.{host}:8080/a/b?login=1#fragment', f'https://{host}/other?x=5']
            results = [service.predict(url, model_name='model3') for url in variants]
            probabilities = [item['probability'] for item in results]
            require(max(probabilities) - min(probabilities) <= 1e-12, f'Инвариантность model3: {host}')
            require(len({item['analyzed_representation'] for item in results}) == 1, 'Разная каноническая строка')
            probes.append({'host': host, 'probabilities': probabilities, 'network_requested': False})
        return {'feature_rows_recomputed': len(indexes), 'model3_variant_invariance': True, 'probes': probes}

    def benchmark(self, metadata):
        from src.ml.inference import ModelService
        service = ModelService(self.root)
        urls = ['https://example.com/a?x=1', 'https://docs.python.org/3/library/sqlite3.html', 'https://numpy.org/doc/stable/']
        results = {}
        for model in metadata['models']:
            name = model['id']
            for index in range(10):
                service.predict(urls[index % len(urls)], model_name=name)
            durations = []
            for index in range(100):
                start = time.perf_counter_ns()
                service.predict(urls[index % len(urls)], model_name=name)
                durations.append((time.perf_counter_ns() - start) / 1e6)
            results[name] = {'warmup_calls': 10, 'measured_calls': 100, 'median_ms': float(np.median(durations)), 'p95_ms': float(np.percentile(durations, 95)), 'min_ms': min(durations), 'max_ms': max(durations)}
        return {'models': results, 'scope_ru': 'Один вызов ModelService.predict: нормализация, признаки, сеть и результат. Веб-запрос, SQLite и загрузка весов не включены.', 'network_access_blocked': True}

    def execute(self):
        self.check('Обязательные файлы', self.required_files)
        self.check('Импорт зависимостей', self.imports)
        manifest = self.check('Чтение manifest', lambda: self.read_json('data/manifest.json'))
        metadata = self.check('Чтение metadata', lambda: self.read_json('models/metadata.json'))
        metrics = self.check('Чтение метрик', lambda: self.read_json('experiments/metrics.json'))
        diagnostic = self.check('Чтение model3', lambda: self.read_json('experiments/diagnostic_model3.json'))
        snapshot = {name: digest(self.root / name) for name in REQUIRED_FILES if (self.root / name).is_file()}
        # Запрещаем исходящие соединения и DNS на время проверок.
        with ExitStack() as stack:
            for target in ('socket.create_connection', 'socket.getaddrinfo', 'socket.socket.connect', 'socket.socket.connect_ex'):
                stack.enter_context(patch(target, side_effect=AssertionError('Сетевые обращения в аудите запрещены')))
            stack.enter_context(threadpool_limits(limits=2))
            self.check('SHA-256 артефактов', lambda: self.hashes(manifest, metadata, diagnostic))
            self.check('Массивы и разбиение', lambda: self.data(manifest))
            self.check('Источник, очистка и семантика цели', lambda: self.sources(manifest))
            self.check('Повторное вычисление доменных групп', self.domain_groups)
            self.check('Согласованность выбора и metadata', lambda: self.selection(metadata, metrics, diagnostic))
            for name in ('model1', 'model2', 'model3'):
                self.check(f'Перезагрузка и метрики {name}', lambda name=name: self.model(name, metadata, metrics))
            self.check('Признаки и инвариантность model3', lambda: self.features_and_invariance(metadata))
            self.check('Задержка одиночного прогноза', lambda: self.benchmark(metadata))
            self.check('Схема SQLite в памяти', lambda: validate_schema(self.root / 'src/web/schema.sql'))
        self.check('Артефакты не изменены аудитом', lambda: self.unchanged(snapshot))
        code = self.check('Подсчет логических строк', lambda: count_project(self.root))
        if code and not code['production_meets_threshold']:
            self.warnings.append(f"Порог 2000 логических строк продуктового Python-кода не достигнут: {code['categories']['production']}. Проверочный и тестовый код приведены отдельно.")
        self.warnings.append('Проверка хешей model1/model2 подтверждает совпадение с сохраненными metadata, но не заменяет независимую временную аттестацию прежнего состояния.')
        self.warnings.append('model3 оценена после изучения исходного test; пересчет подтверждает числа, но не делает эту выборку новым независимым тестом.')
        failures = [item for item in self.checks if item['status'] == 'failed']
        return {'completed_at_utc': datetime.now(timezone.utc).isoformat(), 'root': str(self.root), 'status': 'failed' if failures else 'passed', 'summary_ru': f"Проверок: {len(self.checks)}; успешно: {len(self.checks) - len(failures)}; ошибок: {len(failures)}. Формальные ограничения перечислены отдельно.", 'seconds': time.perf_counter() - self.started, 'environment': {'python': platform.python_version(), 'platform': platform.platform(), 'numpy': np.__version__, 'blas_threads': 2}, 'checks': self.checks, 'warnings_ru': self.warnings, 'formal_requirements': {'production_logical_lines_at_least_2000': bool(code and code['production_meets_threshold']), 'real_git_commit_history_checked': False, 'public_repository_url_checked': False}}

    def unchanged(self, snapshot):
        changed = [name for name, value in snapshot.items() if digest(self.root / name) != value]
        require(not changed, f'Файлы изменились во время аудита: {changed}')
        return {'files_checked': len(snapshot), 'changed': [], 'sha256': snapshot}
