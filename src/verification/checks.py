"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Независимая арифметика метрик, проверка массивов и временной SQLite-схемы.
"""
from __future__ import annotations

import hashlib
import sqlite3
from pathlib import Path

import numpy as np


def digest(path: Path) -> str:
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(chunk)
    return hasher.hexdigest()


def require(condition, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def compare_metrics(actual, expected, tolerance=1e-6, prefix='') -> float:
    """Сравнить вложенные JSON-метрики, включая матрицу и текстовые классы."""
    maximum = 0.0
    if isinstance(expected, dict):
        require(isinstance(actual, dict), f'{prefix}: ожидается объект')
        for key, value in expected.items():
            require(key in actual, f'{prefix}.{key}: нет поля')
            maximum = max(maximum, compare_metrics(actual[key], value, tolerance, f'{prefix}.{key}'))
    elif isinstance(expected, list):
        require(len(actual) == len(expected), f'{prefix}: длина списка')
        for index, value in enumerate(expected):
            maximum = max(maximum, compare_metrics(actual[index], value, tolerance, f'{prefix}[{index}]'))
    elif isinstance(expected, (int, float)) and not isinstance(expected, bool):
        require(np.isfinite(actual) and np.isfinite(expected), f'{prefix}: NaN или бесконечность')
        maximum = abs(float(actual) - float(expected))
        require(maximum <= tolerance, f'{prefix}: {actual} != {expected}; разница {maximum}')
    else:
        require(actual == expected, f'{prefix}: {actual!r} != {expected!r}')
    return maximum


def independent_binary_metrics(y, probability, threshold=.5) -> dict:
    """Не вызывать sklearn или функцию evaluate проекта."""
    y = np.asarray(y)
    probability = np.asarray(probability)
    require(y.ndim == probability.ndim == 1 and len(y) == len(probability) and len(y) > 0, 'Несовместимые векторы метрик')
    require(np.isin(y, [0, 1]).all(), 'Цель не бинарная')
    require(np.isfinite(probability).all() and ((probability >= 0) & (probability <= 1)).all(), 'Вероятности вне [0,1]')
    predicted = probability >= threshold
    tn = int(np.count_nonzero((y == 0) & ~predicted))
    fp = int(np.count_nonzero((y == 0) & predicted))
    fn = int(np.count_nonzero((y == 1) & ~predicted))
    tp = int(np.count_nonzero((y == 1) & predicted))
    return {'confusion_matrix': [[tn, fp], [fn, tp]], 'tn': tn, 'fp': fp, 'fn': fn, 'tp': tp, 'accuracy': (tn + tp) / len(y), 'precision': tp / (tp + fp) if tp + fp else 0., 'recall': tp / (tp + fn) if tp + fn else 0., 'f1': 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.}


def validate_dataset(data: dict, feature_count: int) -> dict:
    x, y, groups = data['x'], data['y'], data['groups']
    require(x.ndim == 2 and x.shape == (len(y), feature_count), 'Неверная размерность x')
    require(y.ndim == groups.ndim == 1 and len(groups) == len(y), 'Размеры y/groups не совпадают')
    require(np.isfinite(x).all() and np.isfinite(y).all(), 'Нечисловые признаки или метки')
    require(np.isin(y, [0, 1]).all(), 'Цель не бинарная')
    require(all(str(value) for value in groups), 'Пустая доменная группа')
    sets, domain_sets, counts = {}, {}, {}
    for name in ('train', 'validation', 'test'):
        indexes = data[name]
        require(indexes.ndim == 1 and np.issubdtype(indexes.dtype, np.integer), f'{name}: индексы не целые')
        require(len(indexes) > 0 and ((indexes >= 0) & (indexes < len(y))).all(), f'{name}: индекс вне массива')
        sets[name] = set(indexes.tolist())
        require(len(sets[name]) == len(indexes), f'{name}: повтор индекса')
        domain_sets[name] = set(groups[indexes].tolist())
        counts[name] = {'rows': len(indexes), 'groups': len(domain_sets[name]), 'phishing': int(y[indexes].sum()), 'legitimate': int((y[indexes] == 0).sum())}
    for left, right in (('train', 'validation'), ('train', 'test'), ('validation', 'test')):
        require(not sets[left] & sets[right], f'Пересечение строк {left}/{right}')
        require(not domain_sets[left] & domain_sets[right], f'Пересечение доменов {left}/{right}')
    require(len(set.union(*sets.values())) == len(y), 'Неполное покрытие строк разбиением')
    return counts


def validate_weights(path: Path, architecture: list[int]) -> dict:
    with np.load(path, allow_pickle=False) as archive:
        data = {key: archive[key] for key in archive.files}
    require(data['sizes'].tolist() == architecture, 'Архитектура весов не совпала')
    require(data['mean'].shape == data['scale'].shape == (architecture[0],), 'Размер нормализатора')
    require((data['scale'] > 0).all(), 'Нулевой/отрицательный масштаб')
    parameters = 0
    for index, (left, right) in enumerate(zip(architecture[:-1], architecture[1:])):
        require(data[f'w{index}'].shape == (left, right), f'w{index}: неверная форма')
        require(data[f'b{index}'].shape == (1, right), f'b{index}: неверная форма')
        parameters += data[f'w{index}'].size + data[f'b{index}'].size
    for key, array in data.items():
        require(np.isfinite(array).all(), f'{key}: NaN/бесконечность')
    return {'parameter_count': parameters, 'arrays': {key: list(value.shape) for key, value in data.items()}}


def validate_schema(path: Path) -> dict:
    """Исполнять DDL только в изолированной базе в памяти."""
    expected = {'roles', 'users', 'user_roles', 'user_settings', 'batches', 'analyses', 'analysis_features', 'favorites', 'feedback', 'audit_events', 'export_events', 'login_attempts', 'training_jobs'}
    with sqlite3.connect(':memory:') as connection:
        connection.executescript(path.read_text(encoding='utf-8'))
        names = {row[0] for row in connection.execute("SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'")}
        require(names == expected, f'Состав таблиц: {sorted(names)}')
        require(connection.execute('PRAGMA foreign_keys').fetchone()[0] == 1, 'FK отключены')
        connection.execute("INSERT INTO users(id,username,password_hash,full_name) VALUES(1,'qa','not-a-password','QA')")
        connection.execute("INSERT INTO roles(id,name) VALUES(1,'analyst')")
        rejected = []
        statements = {
            'foreign_key': 'INSERT INTO user_roles(user_id,role_id) VALUES(999,1)',
            'active_check': 'UPDATE users SET active=2 WHERE id=1',
            'threshold_check': 'INSERT INTO user_settings(user_id,threshold) VALUES(1,2)',
            'role_check': "INSERT INTO roles(name) VALUES('unknown')",
            'unique_username': "INSERT INTO users(username,password_hash,full_name) VALUES('qa','x','QA')",
        }
        for name, sql in statements.items():
            try:
                connection.execute(sql)
            except sqlite3.IntegrityError:
                rejected.append(name)
            else:
                raise AssertionError(f'Ограничение {name} не сработало')
        require(not connection.execute('PRAGMA foreign_key_check').fetchall(), 'Ошибка целостности FK')
    return {'tables': sorted(names), 'table_count': len(names), 'constraints_rejected_invalid_data': rejected, 'database_used': ':memory:'}
