"""Flask: локальный интерфейс, разграничение доступа и прикладное хранилище.

URL здесь — строка для классификатора. Ни один обработчик не делает HTTP-запрос
по пользовательскому URL; это исключает сканирование сети через интерфейс.
"""

from __future__ import annotations

import csv
from datetime import datetime, timedelta, timezone
from functools import wraps
import io
import json
import math
from pathlib import Path
import secrets
import sqlite3
import threading
from urllib.parse import urlsplit

from flask import (
    Flask, abort, flash, g, jsonify, redirect, render_template, request,
    send_file, session, url_for,
)
from werkzeug.security import check_password_hash, generate_password_hash
from werkzeug.utils import secure_filename


ROLE_LABELS = {'admin': 'Администратор', 'analyst': 'Аналитик', 'viewer': 'Наблюдатель'}
LABELS = {'phishing': 'Признаки фишинга', 'legitimate': 'Легитимный адрес'}
DEMO_ACCOUNTS = [
    {'username': 'admin', 'password': 'Admin2026!', 'role': 'admin', 'name': 'Администратор'},
    {'username': 'analyst', 'password': 'Analyst2026!', 'role': 'analyst', 'name': 'Аналитик'},
    {'username': 'viewer', 'password': 'Viewer2026!', 'role': 'viewer', 'name': 'Наблюдатель'},
]
NAV = [
    ('dashboard', 'Обзор'), ('analyze', 'Анализ URL'), ('batch', 'Пакетный анализ'),
    ('history', 'История'), ('favorites', 'Избранное'), ('metrics', 'Качество модели'),
    ('dataset', 'Набор данных'), ('experiments', 'Эксперименты'), ('exports', 'Экспорт'),
    ('profile', 'Профиль'), ('settings', 'Настройки'), ('feedback', 'Обратная связь'),
    ('help_page', 'Справка'), ('users', 'Пользователи'), ('audit', 'Журнал'),
]


def get_db():
    if 'db' not in g:
        g.db = sqlite3.connect(g.app_database, timeout=30)
        g.db.row_factory = sqlite3.Row
        g.db.execute('PRAGMA foreign_keys=ON')
    return g.db


def init_db(app):
    """Создаются только роли и учетные записи, без вымышленных результатов."""
    db = sqlite3.connect(app.config['DATABASE'])
    db.executescript(Path(__file__).with_name('schema.sql').read_text(encoding='utf-8'))
    for role in ROLE_LABELS:
        db.execute('INSERT OR IGNORE INTO roles(name) VALUES (?)', (role,))
    for account in DEMO_ACCOUNTS:
        if not db.execute('SELECT id FROM users WHERE username=?', (account['username'],)).fetchone():
            cur = db.execute(
                'INSERT INTO users(username,password_hash,full_name) VALUES (?,?,?)',
                (account['username'], generate_password_hash(account['password']), account['name']),
            )
            db.execute('INSERT INTO user_roles SELECT ?,id FROM roles WHERE name=?',
                       (cur.lastrowid, account['role']))
            db.execute('INSERT INTO user_settings(user_id) VALUES (?)', (cur.lastrowid,))
    # После аварийного завершения процесса предыдущая задача не может продолжаться.
    db.execute("UPDATE training_jobs SET status='failed',finished_at=CURRENT_TIMESTAMP,"
               "error='Процесс приложения был завершен во время обучения' WHERE status='running'")
    db.commit()
    db.close()


def validate_url(value):
    """Синтаксическая проверка, без DNS и сетевого доступа."""
    value = (value or '').strip()
    if not value or len(value) > 2048:
        raise ValueError('Укажите URL длиной от 1 до 2048 символов.')
    if any(ord(c) < 33 or ord(c) == 127 for c in value):
        raise ValueError('URL не должен содержать пробелы или управляющие символы.')
    if '://' not in value:
        value = 'https://' + value
    try:
        parsed = urlsplit(value)
        if parsed.scheme not in ('http', 'https') or not parsed.hostname:
            raise ValueError
        if parsed.username is not None or parsed.password is not None:
            raise ValueError('URL с логином или паролем не принимается.')
        parsed.hostname.encode('idna')
        port = parsed.port
        if port is not None and not 1 <= port <= 65535:
            raise ValueError
    except (ValueError, UnicodeError) as exc:
        if 'логином' in str(exc):
            raise
        raise ValueError('Некорректный адрес. Используйте http:// или https:// и имя узла.') from exc
    return value


def parse_csv(file):
    """CSV загружается целиком в пределах 2 МБ, проверяется до записи в БД."""
    if not file or not file.filename:
        raise ValueError('Выберите CSV-файл.')
    if not file.filename.lower().endswith('.csv'):
        raise ValueError('Допустим только файл с расширением .csv.')
    raw = file.read(2 * 1024 * 1024 + 1)
    if len(raw) > 2 * 1024 * 1024:
        raise ValueError('CSV-файл превышает 2 МБ.')
    try:
        text = raw.decode('utf-8-sig')
    except UnicodeDecodeError as exc:
        raise ValueError('Сохраните CSV в кодировке UTF-8.') from exc
    if '\x00' in text:
        raise ValueError('CSV содержит нулевые байты.')
    try:
        dialect = csv.Sniffer().sniff(text[:4096], delimiters=',;\t')
    except csv.Error:
        dialect = csv.excel
    reader = csv.DictReader(io.StringIO(text, newline=''), dialect=dialect)
    if not reader.fieldnames or 'url' not in reader.fieldnames:
        raise ValueError('CSV должен содержать столбец с заголовком url.')
    if len(reader.fieldnames) != len(set(reader.fieldnames)):
        raise ValueError('Заголовки столбцов CSV не должны повторяться.')
    urls = []
    try:
        for line, row in enumerate(reader, 2):
            if len(urls) >= 500:
                raise ValueError('Допускается не более 500 строк данных за одну загрузку.')
            if None in row:
                raise ValueError(f'Строка {line}: число полей превышает число заголовков.')
            try:
                urls.append(validate_url(row.get('url')))
            except ValueError as exc:
                raise ValueError(f'Строка {line}: {exc}') from exc
    except csv.Error as exc:
        raise ValueError('CSV поврежден: проверьте кавычки и разделители.') from exc
    if not urls:
        raise ValueError('В CSV нет строк с адресами.')
    return urls


def login_required(view):
    @wraps(view)
    def wrapped(*args, **kwargs):
        if not g.user:
            return redirect(url_for('login'))
        return view(*args, **kwargs)
    return wrapped


def roles_required(*roles):
    def decorator(view):
        @wraps(view)
        @login_required
        def wrapped(*args, **kwargs):
            if g.user['role'] not in roles:
                abort(403)
            return view(*args, **kwargs)
        return wrapped
    return decorator


def csrf_token():
    if '_csrf' not in session:
        session['_csrf'] = secrets.token_urlsafe(32)
    return session['_csrf']


def audit_event(event, details=''):
    get_db().execute('INSERT INTO audit_events(user_id,event,details) VALUES (?,?,?)',
                     (g.user['id'] if g.user else None, event, details[:2000]))


def read_json(path):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return None


def flatten_json(value, prefix=''):
    """Метаданные эксперимента показываются без придуманных чисел и процентов."""
    result = []
    if isinstance(value, dict):
        for key, child in value.items():
            result.extend(flatten_json(child, f'{prefix} / {key}'.strip(' /')))
    elif isinstance(value, list):
        if all(not isinstance(x, (dict, list)) for x in value):
            result.append((prefix, ', '.join(str(x) for x in value)))
        else:
            for i, child in enumerate(value):
                result.extend(flatten_json(child, f'{prefix} / {i + 1}'))
    else:
        result.append((prefix, value))
    return result


def create_app(resource_root=None, data_dir=None, model_service=None, test_config=None):
    root = Path(resource_root or Path(__file__).resolve().parents[2])
    data_dir = Path(data_dir or root / 'data')
    data_dir.mkdir(parents=True, exist_ok=True)
    app = Flask(__name__)
    secret_file = data_dir / '.session_key'
    if not secret_file.exists():
        secret_file.write_text(secrets.token_hex(32), encoding='ascii')
    app.config.update(
        SECRET_KEY=secret_file.read_text(encoding='ascii').strip(),
        DATABASE=str(data_dir / 'application.db'), RESOURCE_ROOT=root,
        MAX_CONTENT_LENGTH=2 * 1024 * 1024 + 16384,
        SESSION_COOKIE_HTTPONLY=True, SESSION_COOKIE_SAMESITE='Lax',
        PERMANENT_SESSION_LIFETIME=3600,
    )
    if test_config:
        app.config.update(test_config)
    init_db(app)
    app.extensions['model_service'] = model_service
    app.extensions['training_lock'] = threading.Lock()

    def model():
        if app.extensions['model_service'] is None:
            from src.ml.service import ModelService
            app.extensions['model_service'] = ModelService(root)
        return app.extensions['model_service']

    def model_meta():
        try:
            return model().metadata(), None
        except Exception as exc:
            app.logger.info('Модель недоступна: %s', type(exc).__name__)
            return None, 'Модель пока недоступна. Проверьте файлы models и результаты обучения.'

    def selected_model():
        value = request.form.get('model_name', '').strip()
        if not value:
            return None
        allowed = {entry['id'] for entry in model().metadata().get('models', [])}
        if value not in allowed:
            raise ValueError('Выбрана неизвестная модель.')
        return value

    def settings_row():
        return get_db().execute('SELECT * FROM user_settings WHERE user_id=?', (g.user['id'],)).fetchone()

    def scope(alias='a'):
        # Даже администратору в обычной истории показываются только собственные
        # адреса. Расширенные права относятся к управлению, а не обходу владельца.
        return f'{alias}.user_id=?', [g.user['id']]

    def owned_analysis(identifier):
        row = get_db().execute('SELECT * FROM analyses WHERE id=? AND user_id=?',
                               (identifier, g.user['id'])).fetchone()
        if row is None:
            abort(404)
        return row

    def save_result(result, original_url, threshold, batch_id=None):
        probability = float(result['probability'])
        if not math.isfinite(probability) or not 0 <= probability <= 1:
            raise ValueError('Модель вернула недопустимую вероятность.')
        label = 'phishing' if probability >= threshold else 'legitimate'
        cur = get_db().execute(
            'INSERT INTO analyses(user_id,batch_id,url,normalized_url,label,probability,'
            'threshold,model_version,warnings_json) VALUES (?,?,?,?,?,?,?,?,?)',
            (g.user['id'], batch_id, original_url, result.get('normalized_url', original_url),
             label, probability, threshold,
             str(result.get('model_version', 'unknown')) + (' / ' + str(result['model_name']) if result.get('model_name') else ''),
             json.dumps(result.get('warnings', []), ensure_ascii=False)),
        )
        for name, value in result.get('features', {}).items():
            number = float(value)
            if math.isfinite(number):
                get_db().execute('INSERT INTO analysis_features VALUES (?,?,?)',
                                 (cur.lastrowid, str(name), number))
        return cur.lastrowid

    @app.before_request
    def load_user_and_protect():
        g.app_database = app.config['DATABASE']
        g.user = None
        if session.get('user_id'):
            g.user = get_db().execute(
                'SELECT u.*,r.name AS role FROM users u JOIN user_roles ur ON ur.user_id=u.id '
                'JOIN roles r ON r.id=ur.role_id WHERE u.id=? AND u.active=1',
                (session['user_id'],),
            ).fetchone()
            if not g.user:
                session.clear()
        if request.method == 'POST':
            token = request.form.get('_csrf') or request.headers.get('X-CSRF-Token', '')
            if not token or not secrets.compare_digest(str(token).encode('utf-8'), session.get('_csrf', '').encode('utf-8')):
                abort(400, description='Срок действия формы истек. Обновите страницу и повторите действие.')

    @app.after_request
    def security_headers(response):
        response.headers['X-Content-Type-Options'] = 'nosniff'
        response.headers['X-Frame-Options'] = 'DENY'
        response.headers['Referrer-Policy'] = 'no-referrer'
        response.headers['Content-Security-Policy'] = (
            "default-src 'self'; style-src 'self'; img-src 'self' data:; "
            "script-src 'self'; form-action 'self'; frame-ancestors 'none'; base-uri 'self'"
        )
        if g.get('user'):
            response.headers['Cache-Control'] = 'no-store'
        return response

    @app.teardown_appcontext
    def close_db(error=None):
        db = g.pop('db', None)
        if db is not None:
            db.close()

    @app.context_processor
    def template_context():
        navigation = [(endpoint, title) for endpoint, title in NAV
                      if endpoint not in ('users', 'audit') or (g.user and g.user['role'] == 'admin')]
        return dict(csrf_token=csrf_token, role_labels=ROLE_LABELS, labels=LABELS,
                    navigation=navigation, author='Бочаров Вадим Сергеевич')

    @app.template_filter('localtime')
    def localtime(value):
        if not value:
            return '—'
        try:
            parsed = datetime.fromisoformat(str(value).replace('Z', '+00:00'))
            timezone = settings_row()['timezone'] if g.user else 'UTC'
            if timezone == 'Europe/Moscow':
                parsed += timedelta(hours=3)
            return parsed.strftime('%d.%m.%Y %H:%M') + (' МСК' if timezone == 'Europe/Moscow' else ' UTC')
        except (ValueError, TypeError):
            return str(value)

    @app.errorhandler(400)
    @app.errorhandler(403)
    @app.errorhandler(404)
    @app.errorhandler(413)
    def error_page(error):
        descriptions = {403: 'У вашей роли нет прав на это действие.',
                        404: 'Страница или запись не найдена.',
                        413: 'Размер файла превышает допустимый предел 2 МБ.'}
        return render_template('error.html', title=f'Ошибка {error.code}', code=error.code,
                               message=descriptions.get(error.code, error.description)), error.code

    @app.route('/')
    def index():
        return redirect(url_for('dashboard' if g.user else 'login'))

    @app.route('/login', methods=['GET', 'POST'])
    def login():
        if request.method == 'POST':
            username = request.form.get('username', '').strip()[:80]
            password = request.form.get('password', '')
            address = request.remote_addr or 'local'
            attempts = get_db().execute(
                "SELECT count(*) FROM login_attempts WHERE remote_addr=? AND success=0 "
                "AND created_at > datetime('now','-5 minutes')", (address,)).fetchone()[0]
            if attempts >= 10:
                flash('Слишком много попыток. Повторите вход через 5 минут.', 'error')
                return render_template('login.html', title='Вход'), 429
            row = get_db().execute('SELECT * FROM users WHERE username=? AND active=1', (username,)).fetchone()
            valid = row is not None and check_password_hash(row['password_hash'], password)
            get_db().execute('INSERT INTO login_attempts(username,remote_addr,success) VALUES (?,?,?)',
                             (username, address, int(valid)))
            get_db().commit()
            if valid:
                session.clear()
                session['user_id'] = row['id']
                session.permanent = True
                return redirect(url_for('dashboard'))
            flash('Неверное имя пользователя или пароль.', 'error')
        return render_template('login.html', title='Вход')

    @app.post('/logout')
    @login_required
    def logout():
        session.clear()
        return redirect(url_for('login'))

    @app.get('/dashboard')
    @login_required
    def dashboard():
        totals = get_db().execute(
            "SELECT count(*) AS total,COALESCE(sum(label='phishing'),0) AS phishing,"
            "COALESCE(sum(label='legitimate'),0) AS legitimate FROM analyses WHERE user_id=?",
            (g.user['id'],)).fetchone()
        recent = get_db().execute('SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 5',
                                 (g.user['id'],)).fetchall()
        metadata, model_error = model_meta()
        return render_template('dashboard.html', title='Обзор', totals=totals, recent=recent,
                               metadata=metadata, model_error=model_error)

    @app.route('/analyze', methods=['GET', 'POST'])
    @login_required
    def analyze():
        if request.method == 'POST':
            if g.user['role'] not in ('admin', 'analyst'):
                abort(403)
            try:
                url = validate_url(request.form.get('url'))
                threshold = float(request.form.get('threshold', settings_row()['threshold']))
                if not math.isfinite(threshold) or not 0 < threshold < 1:
                    raise ValueError('Порог должен быть больше 0 и меньше 1.')
                result = model().predict(url, threshold=threshold, model_name=selected_model())
                identifier = save_result(result, url, threshold)
                audit_event('analysis.created', f'analysis_id={identifier}')
                get_db().commit()
                return redirect(url_for('analysis_detail', identifier=identifier))
            except ValueError as exc:
                get_db().rollback()
                flash(str(exc), 'error')
            except Exception:
                get_db().rollback()
                app.logger.exception('Ошибка применения модели')
                flash('Не удалось применить модель. Проверьте ее наличие на странице экспериментов.', 'error')
        metadata, model_error = model_meta()
        return render_template('analyze.html', title='Анализ URL', settings=settings_row(),
                               metadata=metadata, model_error=model_error)

    @app.route('/batch', methods=['GET', 'POST'])
    @login_required
    def batch():
        if request.method == 'POST':
            if g.user['role'] not in ('admin', 'analyst'):
                abort(403)
            try:
                file = request.files.get('file')
                urls = parse_csv(file)
                threshold = settings_row()['threshold']
                # Сначала выполняются все прогнозы. При ошибке модели частичный
                # пакет не попадает в историю; транзакция сохраняет его целиком.
                model_name = selected_model()
                results = [model().predict(url, threshold=threshold, model_name=model_name) for url in urls]
                cur = get_db().execute('INSERT INTO batches(user_id,filename,total_rows) VALUES (?,?,?)',
                                       (g.user['id'], secure_filename(file.filename) or 'addresses.csv', len(urls)))
                batch_id = cur.lastrowid
                for url, result in zip(urls, results):
                    save_result(result, url, threshold, batch_id)
                audit_event('batch.created', f'batch_id={batch_id}; rows={len(urls)}')
                get_db().commit()
                flash(f'Обработано адресов: {len(urls)}.', 'success')
                return redirect(url_for('history', batch=batch_id))
            except ValueError as exc:
                get_db().rollback()
                flash(str(exc), 'error')
            except Exception:
                get_db().rollback()
                app.logger.exception('Ошибка пакетного анализа')
                flash('Пакет не сохранен: модель недоступна или вернула ошибку.', 'error')
        batches = get_db().execute('SELECT * FROM batches WHERE user_id=? ORDER BY id DESC LIMIT 20',
                                  (g.user['id'],)).fetchall()
        metadata, model_error = model_meta()
        return render_template('batch.html', title='Пакетный анализ', batches=batches,
                               metadata=metadata, model_error=model_error)

    @app.get('/sample.csv')
    @login_required
    def sample_csv():
        return send_file(io.BytesIO(b'url\nhttps://example.org\n'), mimetype='text/csv',
                         as_attachment=True, download_name='addresses_template.csv')

    def history_query(favorites_only=False, limit=None):
        where, params = scope()
        q = request.args.get('q', '').strip()[:200]
        label = request.args.get('label', '')
        if q:
            where += " AND a.url LIKE ? ESCAPE '\\'"
            params.append('%' + q.replace('\\', '\\\\').replace('%', '\\%').replace('_', '\\_') + '%')
        if label in LABELS:
            where += ' AND a.label=?'
            params.append(label)
        batch_id = request.args.get('batch', type=int)
        if batch_id:
            where += ' AND a.batch_id=?'
            params.append(batch_id)
        if favorites_only:
            where += ' AND EXISTS (SELECT 1 FROM favorites f WHERE f.analysis_id=a.id AND f.user_id=?)'
            params.append(g.user['id'])
        sql = 'SELECT a.* FROM analyses a WHERE ' + where + ' ORDER BY a.id DESC'
        if limit:
            sql += ' LIMIT ?'
            params.append(limit)
        return sql, params

    @app.get('/history')
    @login_required
    def history():
        page = max(1, request.args.get('page', 1, type=int) or 1)
        page_size = settings_row()['page_size']
        sql, params = history_query()
        total = get_db().execute('SELECT count(*) FROM (' + sql + ')', params).fetchone()[0]
        page = min(page, max(1, math.ceil(total / page_size)))
        rows = get_db().execute(sql + ' LIMIT ? OFFSET ?', params + [page_size, (page - 1) * page_size]).fetchall()
        return render_template('history.html', title='История', rows=rows, total=total,
                               page=page, pages=max(1, math.ceil(total / page_size)), favorites_only=False)

    @app.get('/analysis/<int:identifier>')
    @login_required
    def analysis_detail(identifier):
        row = owned_analysis(identifier)
        features = get_db().execute('SELECT name,value FROM analysis_features WHERE analysis_id=? ORDER BY name',
                                   (identifier,)).fetchall()
        favorite = get_db().execute('SELECT 1 FROM favorites WHERE user_id=? AND analysis_id=?',
                                   (g.user['id'], identifier)).fetchone()
        metadata, _ = model_meta()
        return render_template('detail.html', title=f'Результат № {identifier}', item=row,
                               features=features, favorite=bool(favorite),
                               warnings=json.loads(row['warnings_json']), settings=settings_row(),
                               feature_names=(metadata or {}).get('feature_names_ru', {}))

    @app.post('/analysis/<int:identifier>/favorite')
    @login_required
    def toggle_favorite(identifier):
        owned_analysis(identifier)
        db = get_db()
        existing = db.execute('SELECT 1 FROM favorites WHERE user_id=? AND analysis_id=?',
                              (g.user['id'], identifier)).fetchone()
        if existing:
            db.execute('DELETE FROM favorites WHERE user_id=? AND analysis_id=?', (g.user['id'], identifier))
        else:
            db.execute('INSERT INTO favorites(user_id,analysis_id) VALUES (?,?)', (g.user['id'], identifier))
        db.commit()
        return redirect(url_for('analysis_detail', identifier=identifier))

    @app.get('/favorites')
    @login_required
    def favorites():
        sql, params = history_query(True)
        rows = get_db().execute(sql, params).fetchall()
        return render_template('history.html', title='Избранное', rows=rows, total=len(rows),
                               page=1, pages=1, favorites_only=True)

    @app.get('/metrics')
    @login_required
    def metrics():
        data = read_json(root / 'experiments' / 'metrics.json')
        metadata, error = model_meta()
        names = {entry['id']: entry.get('name', entry['id']) for entry in (metadata or {}).get('models', [])}
        model_rows = [{'id': key, 'name': names.get(key, key), 'values': value}
                      for key, value in (data or {}).get('models', {}).items()]
        from src.ml.research_summary import load_summary
        research = load_summary(root)
        if research.get('algorithms'):
            baseline_id = 'baseline_logistic_domain'
            model_rows.append({'id': baseline_id, 'name': names.get(baseline_id, 'Логистическая регрессия'),
                               'values': research['algorithms']['final'][baseline_id]})
        return render_template('data.html', title='Качество модели', mode='metrics',
                               data=data, rows=flatten_json(data) if data else [],
                               metadata=metadata, model_error=error, model_rows=model_rows,
                               research=research)

    @app.get('/dataset')
    @login_required
    def dataset():
        paths = [root / 'data' / 'manifest.json', root / 'data' / 'dataset_metadata.json', root / 'data' / 'metadata.json',
                 root / 'datasets' / 'metadata.json', root / 'experiments' / 'dataset.json']
        dataset_info = next((read_json(p) for p in paths if p.exists()), None)
        metadata, error = model_meta()
        if not dataset_info and isinstance(metadata, dict):
            dataset_info = metadata.get('dataset') or metadata.get('data')
        files = []
        for folder in (root / 'data', root / 'datasets'):
            if folder.exists():
                files.extend({'name': p.name, 'bytes': p.stat().st_size} for p in sorted(folder.glob('*.csv')))
        return render_template('data.html', title='Набор данных', mode='dataset', data=dataset_info,
                               rows=flatten_json(dataset_info) if dataset_info else [], files=files,
                               metadata=metadata, model_error=error)

    @app.get('/dataset/manifest.json')
    @login_required
    def dataset_manifest():
        path = root / 'data' / 'manifest.json'
        if not path.is_file():
            abort(404)
        return send_file(path, as_attachment=True, download_name='dataset_manifest.json')

    @app.route('/experiments', methods=['GET', 'POST'])
    @login_required
    def experiments():
        if request.method == 'POST':
            if g.user['role'] != 'admin':
                abort(403)
            action = request.form.get('action', 'train')
            if action not in ('prepare', 'train'):
                abort(400, description='Неизвестный вид операции.')
            if not app.extensions['training_lock'].acquire(blocking=False):
                flash('Подготовка данных или обучение уже выполняется.', 'error')
                return redirect(url_for('experiments'))
            cur = get_db().execute("INSERT INTO training_jobs(user_id,status,log) VALUES (?,'running',?)",
                                   (g.user['id'], 'Подготовка данных UCI запущена.' if action == 'prepare' else 'Обучение моделей 1–3 запущено.'))
            identifier = cur.lastrowid
            audit_event('dataset.prepare_started' if action == 'prepare' else 'training.started', f'job_id={identifier}')
            get_db().commit()

            def work():
                db = sqlite3.connect(app.config['DATABASE'], timeout=30)
                try:
                    if action == 'prepare':
                        from src.ml.prepare import prepare
                        prepare(root)
                        result_message = 'Подготовка завершена. Архив проверен, данные очищены и разделены.'
                    else:
                        if not (root / 'data' / 'processed' / 'dataset.npz').is_file():
                            from src.ml.prepare import prepare
                            prepare(root)
                        from src.ml.train import train
                        train(root, run_cv=True)
                        app.extensions['model_service'] = None
                        result_message = 'Обучение моделей 1–3 завершено. Метрики и диагностика PhiUSIIL сохранены.'
                    db.execute("UPDATE training_jobs SET status='completed',finished_at=CURRENT_TIMESTAMP,"
                               "log=? WHERE id=?", (result_message, identifier))
                except Exception as exc:
                    app.logger.exception('Ошибка обучения')
                    db.execute("UPDATE training_jobs SET status='failed',finished_at=CURRENT_TIMESTAMP,"
                               "error=?,log=? WHERE id=?", (str(exc)[:2000], 'Фоновая операция завершилась ошибкой.', identifier))
                finally:
                    db.commit()
                    db.close()
                    app.extensions['training_lock'].release()
            worker = threading.Thread(target=work, daemon=True, name=f'training-{identifier}')
            worker.start()
            flash('Операция выполняется в фоне. Обновляйте страницу для просмотра состояния.', 'success')
            return redirect(url_for('experiments'))
        jobs = get_db().execute('SELECT t.*,u.username FROM training_jobs t JOIN users u ON u.id=t.user_id '
                                'ORDER BY t.id DESC LIMIT 20').fetchall()
        artifacts = []
        for folder in ('models', 'experiments'):
            directory = root / folder
            if directory.exists():
                artifacts.extend({'name': f'{folder}/{p.name}', 'bytes': p.stat().st_size}
                                 for p in sorted(directory.iterdir())
                                 if p.is_file() and p.suffix in ('.npz', '.json', '.csv', '.png'))
        return render_template('experiments.html', title='Эксперименты', jobs=jobs, artifacts=artifacts)

    @app.get('/artifacts/<folder>/<filename>')
    @login_required
    def artifact_download(folder, filename):
        if folder not in ('models', 'experiments') or Path(filename).name != filename:
            abort(404)
        path = root / folder / filename
        if path.suffix not in ('.npz', '.json', '.csv', '.png') or not path.is_file():
            abort(404)
        return send_file(path, as_attachment=True, download_name=filename)

    @app.route('/exports', methods=['GET', 'POST'])
    @login_required
    def exports():
        if request.method == 'POST':
            format_name = request.form.get('format', '')
            if format_name not in ('csv', 'docx'):
                abort(400, description='Поддерживаются CSV и DOCX.')
            rows = get_db().execute('SELECT * FROM analyses WHERE user_id=? ORDER BY id DESC LIMIT 5000',
                                   (g.user['id'],)).fetchall()
            if not rows:
                flash('Нет результатов для экспорта. Сначала выполните анализ.', 'error')
                return redirect(url_for('exports'))
            if format_name == 'csv':
                output = io.StringIO(newline='')
                writer = csv.writer(output, delimiter=settings_row()['csv_delimiter'])
                writer.writerow(['id', 'url', 'label', 'probability_phishing', 'threshold', 'model_version', 'created_at_utc'])
                for item in rows:
                    # CSV-формулы не должны исполняться при открытии в Excel.
                    values = [item[key] for key in ('id', 'url', 'label', 'probability', 'threshold', 'model_version', 'created_at')]
                    values = ["'" + v if isinstance(v, str) and v.startswith(('=', '+', '-', '@', '\t', '\r')) else v for v in values]
                    writer.writerow(values)
                data = io.BytesIO(output.getvalue().encode('utf-8-sig'))
                mime = 'text/csv; charset=utf-8'
            else:
                from docx import Document
                from docx.shared import Cm, Pt
                document = Document()
                section = document.sections[0]
                section.page_width, section.page_height = Cm(21), Cm(29.7)
                section.left_margin = section.right_margin = Cm(2)
                document.styles['Normal'].font.name = 'Times New Roman'
                document.styles['Normal'].font.size = Pt(11)
                document.add_heading('Результаты анализа URL', 0)
                document.add_paragraph('Учебный сервис «ВебАналитик». Автор: Бочаров Вадим Сергеевич.')
                document.add_paragraph(f'Пользователь: {g.user["full_name"]}. Выгрузка: {datetime.now(timezone.utc):%d.%m.%Y %H:%M} UTC.')
                document.add_paragraph('Вероятность отражает оценку модели по признакам URL; содержимое сайтов не проверяется.')
                table = document.add_table(rows=1, cols=4)
                table.style = 'Table Grid'
                for cell, name in zip(table.rows[0].cells, ['ID / дата UTC', 'URL', 'Класс', 'P(фишинг)']):
                    cell.text = name
                for item in rows:
                    cells = table.add_row().cells
                    for cell, value in zip(cells, [f'{item["id"]}\n{item["created_at"]}', item['url'],
                                                  LABELS[item['label']], f'{item["probability"]:.4f}']):
                        cell.text = str(value)
                data = io.BytesIO()
                document.save(data)
                data.seek(0)
                mime = 'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            get_db().execute('INSERT INTO export_events(user_id,format,row_count) VALUES (?,?,?)',
                             (g.user['id'], format_name, len(rows)))
            audit_event('export.created', f'format={format_name}; rows={len(rows)}')
            get_db().commit()
            return send_file(data, mimetype=mime, as_attachment=True,
                             download_name=f'webanalitik_results.{format_name}')
        logs = get_db().execute('SELECT * FROM export_events WHERE user_id=? ORDER BY id DESC LIMIT 20',
                               (g.user['id'],)).fetchall()
        return render_template('exports.html', title='Экспорт', logs=logs)

    @app.route('/profile', methods=['GET', 'POST'])
    @login_required
    def profile():
        if request.method == 'POST':
            name = request.form.get('full_name', '').strip()
            new_password = request.form.get('new_password', '')
            current_password = request.form.get('current_password', '')
            if not 2 <= len(name) <= 100:
                flash('Имя должно содержать от 2 до 100 символов.', 'error')
            elif new_password and (len(new_password) < 10 or len(new_password) > 128):
                flash('Новый пароль должен содержать от 10 до 128 символов.', 'error')
            elif new_password and not check_password_hash(g.user['password_hash'], current_password):
                flash('Текущий пароль указан неверно.', 'error')
            else:
                get_db().execute('UPDATE users SET full_name=? WHERE id=?', (name, g.user['id']))
                if new_password:
                    get_db().execute('UPDATE users SET password_hash=? WHERE id=?',
                                     (generate_password_hash(new_password), g.user['id']))
                audit_event('profile.updated', 'Изменены данные собственного профиля')
                get_db().commit()
                flash('Профиль сохранен.', 'success')
                return redirect(url_for('profile'))
        return render_template('profile.html', title='Профиль')

    @app.route('/settings', methods=['GET', 'POST'])
    @login_required
    def settings():
        if request.method == 'POST':
            try:
                threshold = float(request.form.get('threshold', ''))
                page_size = int(request.form.get('page_size', ''))
                delimiter = request.form.get('csv_delimiter', '')
                timezone = request.form.get('timezone', '')
                if not math.isfinite(threshold) or not 0 < threshold < 1:
                    raise ValueError('Порог должен быть больше 0 и меньше 1.')
                if page_size not in (10, 20, 50) or delimiter not in (',', ';') or timezone not in ('Europe/Moscow', 'UTC'):
                    raise ValueError('Выберите допустимые параметры из списка.')
                get_db().execute('UPDATE user_settings SET threshold=?,page_size=?,csv_delimiter=?,show_features=?,timezone=? WHERE user_id=?',
                                 (threshold, page_size, delimiter, int('show_features' in request.form), timezone, g.user['id']))
                audit_event('settings.updated')
                get_db().commit()
                flash('Настройки сохранены. Новый порог применяется к следующим анализам.', 'success')
                return redirect(url_for('settings'))
            except ValueError as exc:
                flash(str(exc), 'error')
        return render_template('settings.html', title='Настройки', settings=settings_row())

    @app.route('/users', methods=['GET', 'POST'])
    @roles_required('admin')
    def users():
        if request.method == 'POST':
            action = request.form.get('action')
            if action == 'create':
                username = request.form.get('username', '').strip()
                name = request.form.get('full_name', '').strip()
                password = request.form.get('password', '')
                role = request.form.get('role', '')
                if not (3 <= len(username) <= 40 and username.isascii() and all(c.isalnum() or c in '_-' for c in username)):
                    flash('Логин: 3–40 латинских букв, цифр, символов _ или -.', 'error')
                elif not 2 <= len(name) <= 100 or not 10 <= len(password) <= 128 or role not in ROLE_LABELS:
                    flash('Проверьте имя, роль и пароль (10–128 символов).', 'error')
                else:
                    try:
                        cur = get_db().execute('INSERT INTO users(username,password_hash,full_name) VALUES (?,?,?)',
                                               (username, generate_password_hash(password), name))
                        get_db().execute('INSERT INTO user_roles SELECT ?,id FROM roles WHERE name=?', (cur.lastrowid, role))
                        get_db().execute('INSERT INTO user_settings(user_id) VALUES (?)', (cur.lastrowid,))
                        audit_event('user.created', f'username={username}; role={role}')
                        get_db().commit()
                        flash('Пользователь создан.', 'success')
                    except sqlite3.IntegrityError:
                        get_db().rollback()
                        flash('Такой логин уже существует.', 'error')
            elif action == 'toggle':
                identifier = request.form.get('user_id', type=int)
                if not identifier or identifier == g.user['id']:
                    flash('Нельзя отключить свою учетную запись.', 'error')
                else:
                    get_db().execute('UPDATE users SET active=1-active WHERE id=?', (identifier,))
                    audit_event('user.status_changed', f'user_id={identifier}')
                    get_db().commit()
                    flash('Состояние учетной записи изменено.', 'success')
            else:
                abort(400)
            return redirect(url_for('users'))
        rows = get_db().execute('SELECT u.id,u.username,u.full_name,u.active,r.name AS role FROM users u '
                                'JOIN user_roles ur ON u.id=ur.user_id JOIN roles r ON ur.role_id=r.id ORDER BY u.id').fetchall()
        return render_template('users.html', title='Пользователи', users=rows)

    @app.get('/audit')
    @roles_required('admin')
    def audit():
        rows = get_db().execute('SELECT a.*,u.username FROM audit_events a LEFT JOIN users u ON u.id=a.user_id '
                                'ORDER BY a.id DESC LIMIT 200').fetchall()
        return render_template('audit.html', title='Журнал действий', rows=rows)

    @app.route('/feedback', methods=['GET', 'POST'])
    @login_required
    def feedback():
        if request.method == 'POST':
            if request.form.get('action') == 'review':
                if g.user['role'] != 'admin':
                    abort(403)
                identifier = request.form.get('feedback_id', type=int)
                get_db().execute("UPDATE feedback SET status='reviewed' WHERE id=?", (identifier,))
                get_db().commit()
            else:
                subject = request.form.get('subject', '').strip()
                message = request.form.get('message', '').strip()
                if not 3 <= len(subject) <= 120 or not 10 <= len(message) <= 3000:
                    flash('Тема: 3–120 символов; сообщение: 10–3000 символов.', 'error')
                    return redirect(url_for('feedback'))
                get_db().execute('INSERT INTO feedback(user_id,subject,message) VALUES (?,?,?)',
                                 (g.user['id'], subject, message))
                audit_event('feedback.created')
                get_db().commit()
                flash('Сообщение сохранено локально для администратора.', 'success')
            return redirect(url_for('feedback'))
        sql = 'SELECT f.*,u.username FROM feedback f JOIN users u ON u.id=f.user_id'
        params = []
        if g.user['role'] != 'admin':
            sql += ' WHERE f.user_id=?'
            params.append(g.user['id'])
        rows = get_db().execute(sql + ' ORDER BY f.id DESC LIMIT 100', params).fetchall()
        return render_template('feedback.html', title='Обратная связь', rows=rows)

    @app.get('/help')
    @login_required
    def help_page():
        return render_template('help.html', title='Справка')

    @app.get('/health')
    def health():
        return jsonify(status='ok', application='ВебАналитик')

    return app
