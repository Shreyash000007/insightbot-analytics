"""Opt-in SQLite continuation store for trusted, private local directories."""
import hashlib
import json
import os
from pathlib import Path
import secrets
import sqlite3
from threading import Lock
import time
from contextlib import closing


def digest(value):
    return hashlib.sha256(value.encode()).hexdigest()


def snapshot(df):
    # Content-bound across restarts. Stream rows to bound transient memory.
    h = hashlib.sha256()
    h.update(repr(list(zip(df.columns, map(str, df.dtypes)))).encode())
    for row in df.itertuples(index=True, name=None):
        h.update(repr(row).encode())
        h.update(b'\n')
    return h.hexdigest()


class PersistentMemory:
    def __init__(self, path, ttl=900, limit=256):
        self._writer = Lock()
        self.path = Path(path)
        if not self.path.is_absolute() or not self.path.parent.is_dir():
            raise ValueError('Choose an absolute path inside a private directory')
        self.ttl, self.limit = ttl, limit
        if not self.path.exists():
            try:
                os.close(os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600))
            except FileExistsError:
                pass
        with closing(self.connect()) as db, db:
            db.execute('CREATE TABLE IF NOT EXISTS turns (token TEXT PRIMARY KEY, owner TEXT, dataset TEXT, expires REAL, body TEXT)')

    def connect(self):
        db = sqlite3.connect(self.path, timeout=5)
        db.execute('PRAGMA secure_delete=ON')
        return db

    def save(self, owner, df, turn):
        key = secrets.token_urlsafe(24)
        body = json.dumps(turn, allow_nan=False)
        version = snapshot(df)
        # Serialize local writers. SQLite still coordinates separate processes.
        with self._writer, closing(self.connect()) as db, db:
            now = time.time()
            db.execute('DELETE FROM turns WHERE expires<=?', (now,))
            db.execute('INSERT INTO turns VALUES(?,?,?,?,?)',
                       (digest(key), digest(owner), version, now+self.ttl, body))
            db.execute('DELETE FROM turns WHERE rowid IN (SELECT rowid FROM turns ORDER BY rowid DESC LIMIT -1 OFFSET ?)', (self.limit,))
        return key

    def read(self, owner, df, key):
        with closing(self.connect()) as db, db:
            row = db.execute('SELECT dataset,body,expires FROM turns WHERE token=? AND owner=?',
                             (digest(key), digest(owner))).fetchone()
            if not row or row[0] != snapshot(df) or row[2] <= time.time():
                raise LookupError('Conversation unavailable')
            return json.loads(row[1])

