"""SQLite storage for local profiles, sign-ins and conversation transcripts."""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from time import time

LOGIN_SECONDS = 7 * 24 * 3600

SCHEMA = """
CREATE TABLE IF NOT EXISTS profiles (
    id TEXT PRIMARY KEY, name TEXT NOT NULL UNIQUE COLLATE NOCASE,
    salt BLOB NOT NULL, password_hash BLOB NOT NULL
);
CREATE TABLE IF NOT EXISTS logins (
    token_hash TEXT PRIMARY KEY, profile TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    expires INTEGER NOT NULL
);
CREATE TABLE IF NOT EXISTS conversations (
    id TEXT PRIMARY KEY, profile TEXT NOT NULL REFERENCES profiles(id) ON DELETE CASCADE,
    title TEXT NOT NULL, updated INTEGER NOT NULL
);
CREATE INDEX IF NOT EXISTS conversations_by_profile ON conversations(profile, updated DESC);
CREATE TABLE IF NOT EXISTS turns (
    id INTEGER PRIMARY KEY, conversation TEXT NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    question TEXT NOT NULL, response TEXT NOT NULL, display TEXT NOT NULL, scope TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS turns_by_conversation ON turns(conversation, id);
CREATE TABLE IF NOT EXISTS settings (name TEXT PRIMARY KEY, value BLOB NOT NULL);
"""


class ConversationMissing(LookupError):
    pass


class HistoryStore:
    def __init__(self, directory: Path):
        directory.mkdir(parents=True, exist_ok=True)
        self.path = directory / "history.sqlite3"
        self.path.touch(mode=0o600, exist_ok=True)
        with self.connect() as db:
            db.executescript(SCHEMA)
            db.execute("INSERT OR IGNORE INTO settings VALUES ('memory_salt', ?)", (secrets.token_bytes(32),))
            self.memory_salt = db.execute("SELECT value FROM settings WHERE name='memory_salt'").fetchone()[0]

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys = ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    @staticmethod
    def password_hash(password: str, salt: bytes) -> bytes:
        return hashlib.scrypt(password.encode(), salt=salt, n=2**15, r=8, p=1, maxmem=64 * 1024**2)

    def register(self, name: str, password: str) -> dict | None:
        profile = {"id": secrets.token_hex(16), "name": name}
        salt = secrets.token_bytes(16)
        digest = self.password_hash(password, salt)
        with self.connect() as db:
            created = db.execute(
                "INSERT OR IGNORE INTO profiles VALUES (?, ?, ?, ?)", (profile["id"], name, salt, digest),
            )
            return profile if created.rowcount else None

    def authenticate(self, name: str, password: str) -> dict | None:
        with self.connect() as db:
            row = db.execute("SELECT * FROM profiles WHERE name = ?", (name,)).fetchone()
        digest = self.password_hash(password, row["salt"] if row else bytes(16))
        if row and hmac.compare_digest(row["password_hash"], digest):
            return {"id": row["id"], "name": row["name"]}
        return None

    @staticmethod
    def _digest(token: str) -> str:
        return hashlib.sha256(token.encode()).hexdigest()

    def sign_in(self, profile: str, previous: str | None = None) -> str:
        token = secrets.token_urlsafe(32)
        now = int(time())
        with self.connect() as db:
            db.execute("DELETE FROM logins WHERE expires <= ? OR token_hash = ?", (now, self._digest(previous or "")))
            db.execute("INSERT INTO logins VALUES (?, ?, ?)", (self._digest(token), profile, now + LOGIN_SECONDS))
        return token

    def profile(self, token: str | None) -> dict | None:
        if token:
            with self.connect() as db:
                row = db.execute(
                    "SELECT id, name FROM profiles JOIN logins ON profiles.id=logins.profile "
                    "WHERE token_hash=? AND expires > ?", (self._digest(token), int(time())),
                ).fetchone()
            if row:
                return dict(row)
        return None

    def sign_out(self, token: str):
        with self.connect() as db:
            db.execute("DELETE FROM logins WHERE token_hash=?", (self._digest(token),))

    def conversations(self, profile: str) -> list[dict]:
        with self.connect() as db:
            rows = db.execute(
                "SELECT id, title, updated FROM conversations WHERE profile=? ORDER BY updated DESC, rowid DESC",
                (profile,),
            ).fetchall()
        return [dict(row) for row in rows]

    @staticmethod
    def _conversation(db, profile: str, conversation: str):
        row = db.execute(
            "SELECT id, title, updated FROM conversations WHERE id=? AND profile=?", (conversation, profile),
        ).fetchone()
        if not row:
            raise ConversationMissing
        return row

    def open(self, profile: str, conversation: str) -> dict:
        with self.connect() as db:
            row = self._conversation(db, profile, conversation)
            turns = db.execute(
                "SELECT question, display FROM turns WHERE conversation=? ORDER BY id", (conversation,),
            ).fetchall()
        return {**dict(row), "turns": [{"question": t["question"], "reply": json.loads(t["display"])} for t in turns]}

    def recent(self, profile: str, conversation: str, scope: str, limit: int) -> list[tuple[str, str]]:
        with self.connect() as db:
            self._conversation(db, profile, conversation)
            rows = db.execute(
                "SELECT question, response FROM turns WHERE conversation=? AND scope=? ORDER BY id DESC LIMIT ?",
                (conversation, scope, limit),
            ).fetchall()
        return [(row["question"], row["response"]) for row in reversed(rows)]

    def append(self, profile: str, conversation: str | None, question: str, reply: dict, scope: str) -> str:
        now = time()
        with self.connect() as db:
            if conversation is None:
                conversation = secrets.token_hex(16)
                title = " ".join(question.split())[:100]
                db.execute("INSERT INTO conversations VALUES (?, ?, ?, ?)", (conversation, profile, title, now))
            else:
                self._conversation(db, profile, conversation)
                db.execute("UPDATE conversations SET updated=? WHERE id=?", (now, conversation))
            db.execute(
                "INSERT INTO turns (conversation, question, response, display, scope) VALUES (?, ?, ?, ?, ?)",
                (conversation, question, reply["answer"], json.dumps(reply, ensure_ascii=False), scope),
            )
        return conversation
