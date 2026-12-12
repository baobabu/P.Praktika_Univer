PRAGMA foreign_keys = ON;
CREATE TABLE IF NOT EXISTS roles (
    id INTEGER PRIMARY KEY, name TEXT NOT NULL UNIQUE
        CHECK(name IN ('admin', 'analyst', 'viewer'))
);
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY, username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL, full_name TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1 CHECK(active IN (0, 1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS user_roles (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role_id INTEGER NOT NULL REFERENCES roles(id),
    PRIMARY KEY (user_id, role_id)
);
CREATE TABLE IF NOT EXISTS user_settings (
    user_id INTEGER PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    threshold REAL NOT NULL DEFAULT 0.5 CHECK(threshold > 0 AND threshold < 1),
    page_size INTEGER NOT NULL DEFAULT 20 CHECK(page_size IN (10, 20, 50)),
    csv_delimiter TEXT NOT NULL DEFAULT ';' CHECK(csv_delimiter IN (';', ',')),
    show_features INTEGER NOT NULL DEFAULT 1 CHECK(show_features IN (0, 1)),
    timezone TEXT NOT NULL DEFAULT 'Europe/Moscow'
);
CREATE TABLE IF NOT EXISTS batches (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    filename TEXT NOT NULL, total_rows INTEGER NOT NULL CHECK(total_rows >= 0),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS analyses (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    batch_id INTEGER REFERENCES batches(id), url TEXT NOT NULL,
    normalized_url TEXT NOT NULL, label TEXT NOT NULL CHECK(label IN ('phishing', 'legitimate')),
    probability REAL NOT NULL CHECK(probability >= 0 AND probability <= 1),
    threshold REAL NOT NULL, model_version TEXT NOT NULL,
    warnings_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_analyses_user_date ON analyses(user_id, created_at);
CREATE TABLE IF NOT EXISTS analysis_features (
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    name TEXT NOT NULL, value REAL NOT NULL,
    PRIMARY KEY(analysis_id, name)
);
CREATE TABLE IF NOT EXISTS favorites (
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    analysis_id INTEGER NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    PRIMARY KEY(user_id, analysis_id)
);
CREATE TABLE IF NOT EXISTS feedback (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    subject TEXT NOT NULL, message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new' CHECK(status IN ('new','reviewed')),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS audit_events (
    id INTEGER PRIMARY KEY, user_id INTEGER REFERENCES users(id),
    event TEXT NOT NULL, details TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS export_events (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    format TEXT NOT NULL CHECK(format IN ('csv','docx')),
    row_count INTEGER NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE IF NOT EXISTS login_attempts (
    id INTEGER PRIMARY KEY, username TEXT NOT NULL, remote_addr TEXT NOT NULL,
    success INTEGER NOT NULL CHECK(success IN (0,1)),
    created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX IF NOT EXISTS idx_login_attempts ON login_attempts(remote_addr, created_at);
CREATE TABLE IF NOT EXISTS training_jobs (
    id INTEGER PRIMARY KEY, user_id INTEGER NOT NULL REFERENCES users(id),
    status TEXT NOT NULL CHECK(status IN ('running','completed','failed')),
    started_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
    finished_at TEXT, log TEXT NOT NULL DEFAULT '', error TEXT
);
