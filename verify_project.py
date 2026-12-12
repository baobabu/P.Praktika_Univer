"""Бочаров Вадим Сергеевич. Интеллектуальный анализ и классификация веб-сайтов.

CLI независимой проверки сохраненных артефактов: python verify_project.py.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from src.verification.audit import Audit


def main(argv=None) -> int:
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8')
    parser = argparse.ArgumentParser(description='Проверить данные, модели, метрики и целостность проекта без обучения и сети.')
    parser.add_argument('--root', type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument('--output', type=Path, default=None)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = args.output.resolve() if args.output else root / 'experiments/verification.json'
    report = Audit(root).execute()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(report['summary_ru'])
    print(f'Протокол: {output}')
    return 1 if report['status'] == 'failed' else 0


if __name__ == '__main__':
    sys.exit(main())
