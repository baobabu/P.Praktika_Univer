"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

Воспроизводимый подсчет Python-кода без комментариев и строк документации.
"""
from __future__ import annotations

import ast
import hashlib
import io
import tokenize
from pathlib import Path


def logical_lines(source: str) -> int:
    """Считать логические строки tokenize, разделяя операторы через точку с запятой."""
    tree = ast.parse(source)
    docs = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.body and isinstance(node.body[0], ast.Expr):
                value = node.body[0].value
                if isinstance(value, ast.Constant) and isinstance(value.value, str):
                    docs.add((value.lineno, value.col_offset))
    count, content = 0, False
    ignored = {tokenize.COMMENT, tokenize.NL, tokenize.INDENT, tokenize.DEDENT, tokenize.ENCODING, tokenize.ENDMARKER}
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type == tokenize.STRING and token.start in docs:
            continue
        if token.type == tokenize.NEWLINE or (token.type == tokenize.OP and token.string == ';'):
            count += int(content)
            content = False
        elif token.type not in ignored:
            content = True
    return count + int(content)


def count_project(root: Path) -> dict:
    """Не учитывать библиотеки, HTML, JSON, notebook и сгенерированные артефакты."""
    files = sorted(set((root / 'src').rglob('*.py')) | set((root / 'tests').rglob('*.py')) | set(root.glob('*.py')))
    records, totals = [], {'production': 0, 'verification': 0, 'tests': 0}
    for path in files:
        relative = path.relative_to(root).as_posix()
        category = 'tests' if relative.startswith('tests/') else 'verification' if relative.startswith('src/verification/') or relative == 'verify_project.py' else 'production'
        value = logical_lines(path.read_text(encoding='utf-8-sig'))
        totals[category] += value
        records.append({'file': relative, 'category': category, 'logical_lines': value, 'sha256': hashlib.sha256(path.read_bytes()).hexdigest()})
    total = sum(totals.values())
    return {'method_ru': 'Python tokenize: логическая строка до NEWLINE или ;, без комментариев и docstrings; продолжения строк считаются один раз.', 'categories': totals, 'total': total, 'production_threshold': 2000, 'production_meets_threshold': totals['production'] >= 2000, 'files': records}
