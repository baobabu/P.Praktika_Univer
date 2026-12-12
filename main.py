"""Локальный запуск «ВебАналитик» без обращения к анализируемым сайтам."""

import argparse
import os
from pathlib import Path
import shutil
import sys
import threading
import webbrowser

# Умеренное число вычислительных потоков сохраняет отзывчивость интерфейса.
# Явно заданные пользователем значения окружения не переопределяются.
os.environ.setdefault('OPENBLAS_NUM_THREADS', '2')
os.environ.setdefault('OMP_NUM_THREADS', '2')

from src.web import create_app


def main():
    parser = argparse.ArgumentParser(description='ВебАналитик: локальный веб-интерфейс')
    parser.add_argument('--no-browser', action='store_true', help='Не открывать браузер')
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--data-dir', type=Path, help='Каталог прикладной SQLite-БД')
    args = parser.parse_args()
    if not 1024 <= args.port <= 65535:
        parser.error('Порт должен быть в диапазоне 1024–65535')
    # PyInstaller распаковывает ресурсы в _MEIPASS. Пользовательская БД должна
    # переживать перезапуск, поэтому хранится рядом с исполняемым файлом.
    resource_root = Path(getattr(sys, '_MEIPASS', Path(__file__).resolve().parent))
    writable_root = Path(sys.executable).parent if getattr(sys, 'frozen', False) else resource_root
    data_dir = args.data_dir or writable_root / 'data'
    if getattr(sys, 'frozen', False):
        # Обученные модели и протоколы не должны исчезать вместе с временным
        # каталогом _MEIPASS. Начальные артефакты копируются лишь один раз.
        workspace = writable_root / 'workspace'
        for relative in ('models', 'experiments', 'data/processed'):
            source = resource_root / relative
            target = workspace / relative
            if source.is_dir() and not target.exists():
                shutil.copytree(source, target)
        manifest = resource_root / 'data' / 'manifest.json'
        target_manifest = workspace / 'data' / 'manifest.json'
        if manifest.is_file() and not target_manifest.exists():
            target_manifest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(manifest, target_manifest)
        resource_root = workspace
    app = create_app(resource_root, data_dir)
    if not args.no_browser:
        timer = threading.Timer(1.2, lambda: webbrowser.open(f'http://127.0.0.1:{args.port}'))
        timer.daemon = True
        timer.start()
    app.run(host='127.0.0.1', port=args.port, debug=False, use_reloader=False)


if __name__ == '__main__':
    main()
