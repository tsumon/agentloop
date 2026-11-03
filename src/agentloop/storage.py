"""Local SQLite audit history. Recovery records interruption, never replays work.

One process owns each database. This is an audit log, not a durable workflow
engine or a transaction coordinator for external business side effects.
"""
from __future__ import annotations

import json
import os
import sqlite3
from pathlib import Path
from typing import Any


class RunStore:
    def __init__(self, path: str | Path = ":memory:") -> None:
        self.path = str(path)
        self._lock_file = None
        if self.path != ":memory:":
            target = Path(path).expanduser().resolve()
            target.parent.mkdir(parents=True, exist_ok=True)
            self.path = str(target)
            fd = os.open(self.path, os.O_CREAT | os.O_WRONLY, 0o600)
            os.close(fd)
            os.chmod(self.path, 0o600)
            # Fail closed rather than marking another worker's live work interrupted.
            import fcntl
            self._lock_file = open(str(target) + ".lock", "a+")
            try:
                fcntl.flock(self._lock_file, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                self._lock_file.close()
                raise RuntimeError("run database already owned by another process") from None
        self.db = sqlite3.connect(self.path, check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.db.executescript('''
            PRAGMA journal_mode=WAL;
            CREATE TABLE IF NOT EXISTS runs (
                id TEXT PRIMARY KEY, status TEXT NOT NULL, task TEXT NOT NULL,
                created_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
                updated_at TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
            );
            CREATE TABLE IF NOT EXISTS events (
                sequence INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT NOT NULL, payload TEXT NOT NULL
            );
            CREATE INDEX IF NOT EXISTS events_run ON events(run_id, sequence);
            CREATE TABLE IF NOT EXISTS approvals (
                run_id TEXT NOT NULL, call_id TEXT NOT NULL, status TEXT NOT NULL,
                PRIMARY KEY (run_id, call_id)
            );
        ''')
        with self.db:
            self.db.execute("UPDATE runs SET status='interrupted' WHERE status='running'")
            self.db.execute("UPDATE approvals SET status='expired' WHERE status='pending'")

    def start(self, run_id: str, task: str) -> None:
        with self.db:
            self.db.execute("INSERT INTO runs(id,status,task) VALUES (?, 'running', ?)", (run_id, task))

    def append(self, run_id: str, event: dict[str, Any]) -> None:
        with self.db:
            self.db.execute("INSERT INTO events(run_id,payload) VALUES (?,?)",
                            (run_id, json.dumps(event, ensure_ascii=False)))
            if event["type"] == "run_end":
                self.db.execute("UPDATE runs SET status=?, updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE id=?",
                                (event["data"]["stop_reason"], run_id))

    def approval(self, run_id: str, call_id: str, status: str) -> None:
        with self.db:
            self.db.execute("INSERT INTO approvals VALUES (?,?,?) ON CONFLICT(run_id,call_id) DO UPDATE SET status=excluded.status",
                            (run_id, call_id, status))

    def interrupt(self, run_id: str) -> None:
        with self.db:
            self.db.execute("UPDATE runs SET status='interrupted' WHERE id=? AND status='running'", (run_id,))
            self.db.execute("UPDATE approvals SET status='expired' WHERE run_id=? AND status='pending'", (run_id,))

    def get(self, run_id: str) -> dict[str, Any] | None:
        row = self.db.execute("SELECT * FROM runs WHERE id=?", (run_id,)).fetchone()
        if row is None:
            return None
        result = dict(row)
        result["events"] = [dict(sequence=r[0], event=json.loads(r[1])) for r in
                            self.db.execute("SELECT sequence,payload FROM events WHERE run_id=? ORDER BY sequence", (run_id,))]
        result["approvals"] = [dict(r) for r in self.db.execute("SELECT call_id,status FROM approvals WHERE run_id=?", (run_id,))]
        return result

    def recent(self, limit: int = 50) -> list[dict[str, Any]]:
        return [dict(row) for row in self.db.execute("SELECT * FROM runs ORDER BY rowid DESC LIMIT ?", (limit,))]

    def close(self) -> None:
        self.db.close()
        if self._lock_file:
            self._lock_file.close()
