"""Проверки сценария анализа и серверных ограничений веб-интерфейса."""

import io
from contextlib import contextmanager
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from zipfile import ZipFile

from src.web import create_app
from src.web.app import parse_csv, validate_url
from werkzeug.datastructures import FileStorage


class FakeModel:
    def metadata(self):
        return {'models': [{'id': 'model1', 'name': 'Модель 1'}, {'id': 'model2', 'name': 'Модель 2'}],
                'selected_model': 'model2'}

    def predict(self, url, threshold=.5, model_name=None):
        return {'url': url, 'normalized_url': url, 'label': 'phishing',
                'probability': .8, 'features': {'url_length': len(url)},
                'warnings': ['Учебная модель'], 'model_version': model_name or 'model2'}


class WebTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.app = create_app(self.root, self.root / 'db', FakeModel(), {'TESTING': True})
        self.client = self.app.test_client()

    def tearDown(self):
        self.tmp.cleanup()

    def csrf(self, client=None):
        client = client or self.client
        client.get('/login')
        with client.session_transaction() as state:
            return state['_csrf']

    def post(self, endpoint, data=None, client=None, **kwargs):
        client = client or self.client
        payload = dict(data or {})
        payload['_csrf'] = self.csrf(client)
        return client.post(endpoint, data=payload, **kwargs)

    def login(self, username='analyst', password='Analyst2026!', client=None):
        return self.post('/login', {'username': username, 'password': password}, client=client)

    @contextmanager
    def database(self):
        connection = sqlite3.connect(self.app.config['DATABASE'])
        connection.row_factory = sqlite3.Row
        try:
            yield connection
        finally:
            connection.close()

    def test_analysis_history_favorite_and_exports(self):
        self.assertEqual(self.login().status_code, 302)
        response = self.post('/analyze', {'url': 'example.org/test', 'threshold': '.9', 'model_name': 'model1'})
        self.assertEqual(response.status_code, 302)
        detail = self.client.get(response.location)
        self.assertIn('Результат'.encode(), detail.data)
        with self.database() as db:
            row = db.execute('SELECT * FROM analyses').fetchone()
            self.assertEqual(row['label'], 'legitimate')
            self.assertEqual(row['model_version'], 'model1')
            self.assertEqual(row['url'], 'https://example.org/test')
            self.assertEqual(db.execute('SELECT count(*) FROM analysis_features').fetchone()[0], 1)
        self.assertEqual(self.post(f'/analysis/{row["id"]}/favorite').status_code, 302)
        self.assertIn(b'example.org/test', self.client.get('/favorites').data)
        csv_export = self.post('/exports', {'format': 'csv'})
        self.assertEqual(csv_export.status_code, 200)
        self.assertIn(b'example.org/test', csv_export.data)
        docx_export = self.post('/exports', {'format': 'docx'})
        self.assertEqual(docx_export.status_code, 200)
        with ZipFile(io.BytesIO(docx_export.data)) as document:
            self.assertIn(b'example.org/test', document.read('word/document.xml'))
        with self.database() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM export_events').fetchone()[0], 2)

    def test_cross_user_access_and_server_roles(self):
        self.login()
        response = self.post('/analyze', {'url': 'example.org', 'threshold': '.5'})
        record_url = response.location
        viewer = self.app.test_client()
        self.login('viewer', 'Viewer2026!', viewer)
        self.assertEqual(viewer.get(record_url).status_code, 404)
        self.assertEqual(self.post(record_url + '/favorite', client=viewer).status_code, 404)
        self.assertNotIn(b'https://example.org', viewer.get('/history').data)
        self.assertEqual(self.post('/analyze', {'url': 'example.com'}, client=viewer).status_code, 403)
        self.assertEqual(viewer.get('/users').status_code, 403)
        self.assertEqual(self.post('/experiments', client=viewer).status_code, 403)
        self.assertEqual(self.client.get('/audit').status_code, 403)

    def test_csrf_required_for_login_and_mutations(self):
        self.assertEqual(self.client.post('/login', data={'username': 'admin', 'password': 'Admin2026!'}).status_code, 400)
        self.login()
        self.assertEqual(self.client.post('/analyze', data={'url': 'example.org'}).status_code, 400)
        self.assertEqual(self.client.post('/logout').status_code, 400)
        self.assertEqual(self.client.post('/logout', data={'_csrf': 'неверный токен'}).status_code, 400)

    def test_batch_is_atomic_and_limits_are_enforced(self):
        self.login()
        bad = self.post('/batch', {'file': (io.BytesIO(b'url\nhttps://example.org\njavascript:bad\n'), 'urls.csv')})
        self.assertEqual(bad.status_code, 200)
        with self.database() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM analyses').fetchone()[0], 0)
        good = self.post('/batch', {'file': (io.BytesIO(b'url\nhttps://example.org\nhttps://example.com\n'), 'urls.csv'), 'model_name': 'model1'})
        self.assertEqual(good.status_code, 302)
        too_many = ('url\n' + 'https://example.net\n' * 501).encode()
        self.post('/batch', {'file': (io.BytesIO(too_many), 'too_many.csv')})
        with self.database() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM analyses').fetchone()[0], 2)
            self.assertEqual(db.execute('SELECT count(*) FROM batches').fetchone()[0], 1)
        bad_encoding = self.post('/batch', {'file': (io.BytesIO(b'url\n\xff\xfe'), 'urls.csv')})
        self.assertIn(b'UTF-8', bad_encoding.data)

    def test_invalid_inputs_never_persist(self):
        self.login()
        for value in ('javascript:alert(1)', 'https://user:pass@example.org', 'https://x:99999', 'file:///etc/passwd', 'example.org\nother'):
            response = self.post('/analyze', {'url': value, 'threshold': '.5'})
            self.assertEqual(response.status_code, 200)
        for threshold in ('NaN', 'inf', '0', '1', '-1'):
            self.post('/analyze', {'url': 'example.org', 'threshold': threshold})
        self.post('/analyze', {'url': 'example.org', 'threshold': '.5', 'model_name': '../../bad'})
        with self.database() as db:
            self.assertEqual(db.execute('SELECT count(*) FROM analyses').fetchone()[0], 0)

    def test_login_password_hash_and_throttle(self):
        with self.database() as db:
            row = db.execute("SELECT password_hash FROM users WHERE username='admin'").fetchone()
            self.assertNotIn('Admin2026!', row[0])
        for _ in range(10):
            self.post('/login', {'username': 'admin', 'password': 'wrong'})
        self.assertEqual(self.post('/login', {'username': 'admin', 'password': 'wrong'}).status_code, 429)

    def test_settings_change_behavior_and_safe_admin_actions(self):
        self.login('admin', 'Admin2026!')
        self.post('/settings', {'threshold': '.7', 'page_size': '10', 'csv_delimiter': ',', 'timezone': 'UTC'})
        with self.database() as db:
            settings = db.execute('SELECT * FROM user_settings WHERE user_id=1').fetchone()
            self.assertEqual(settings['threshold'], .7)
            self.assertEqual(settings['show_features'], 0)
        self.post('/users', {'action': 'toggle', 'user_id': '1'})
        with self.database() as db:
            self.assertEqual(db.execute('SELECT active FROM users WHERE id=1').fetchone()[0], 1)
        self.post('/users', {'action': 'create', 'username': 'newuser', 'full_name': 'Новый аналитик', 'password': 'NewPassword2026!', 'role': 'analyst'})
        self.assertEqual(self.login('newuser', 'NewPassword2026!').status_code, 302)

    def test_get_all_pages_and_headers(self):
        self.login('admin', 'Admin2026!')
        for endpoint in ('dashboard', 'analyze', 'batch', 'history', 'favorites', 'metrics', 'dataset',
                         'experiments', 'exports', 'profile', 'settings', 'users', 'audit', 'feedback', 'help'):
            response = self.client.get('/' + endpoint)
            self.assertEqual(response.status_code, 200, endpoint)
            self.assertEqual(response.headers['X-Frame-Options'], 'DENY')
        self.assertEqual(self.client.get('/artifacts/other/secrets.txt').status_code, 404)
        self.assertEqual(self.client.get('/sample.csv').status_code, 200)
        self.assertEqual(self.client.get('/history?page=99999999999999999999999999999999').status_code, 200)

    def test_csrf_valid_feedback_is_local_and_scoped(self):
        self.login()
        self.post('/feedback', {'subject': 'Проверка формы', 'message': 'Сообщение для локального администратора'})
        self.assertIn('Проверка формы'.encode(), self.client.get('/feedback').data)
        self.login('viewer', 'Viewer2026!')
        self.assertNotIn('Проверка формы'.encode(), self.client.get('/feedback').data)


if __name__ == '__main__':
    unittest.main()
