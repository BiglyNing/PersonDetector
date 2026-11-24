"""SQLite storage: people, templates, meetings, attendance, sightings.

One file (data/crabcam.db), no server. Two constraints carry the design:

  meetings.date is UNIQUE            -> a restart reopens today's meeting
  attendance UNIQUE(meeting, person) -> one row per person per meeting,
                                        written with an upsert

Face crops are written as image files under data/crops/ and referenced by a
path relative to the data folder. Each template stores its 112x112 aligned crop
and the model name, so the gallery can be re-embedded if the model changes.

All access goes through one connection guarded by a lock: the vision thread
and the web server both call in, and SQLite is fast enough for this load.
"""

from __future__ import annotations

import sqlite3
import threading
import uuid
from datetime import date, datetime
from pathlib import Path

import cv2
import numpy as np

SCHEMA = """
CREATE TABLE IF NOT EXISTS people (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    name        TEXT NOT NULL,
    role        TEXT NOT NULL DEFAULT 'member',
    active      INTEGER NOT NULL DEFAULT 1,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS templates (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    person_id   INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    vector      BLOB NOT NULL,             -- float32, unit length
    dim         INTEGER NOT NULL,
    model       TEXT NOT NULL,             -- vectors from different models don't compare
    crop_path   TEXT NOT NULL,             -- aligned 112x112 crop, relative to data/
    source      TEXT NOT NULL,             -- upload | camera | review
    quality     REAL,
    created_at  TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS meetings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    date        TEXT NOT NULL UNIQUE,      -- one meeting per day
    started_at  TEXT NOT NULL,
    ended_at    TEXT
);
CREATE TABLE IF NOT EXISTS attendance (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id     INTEGER NOT NULL REFERENCES meetings(id),
    person_id      INTEGER NOT NULL REFERENCES people(id) ON DELETE CASCADE,
    first_seen     TEXT NOT NULL,
    last_seen      TEXT NOT NULL,
    best_score     REAL,
    thumbnail_path TEXT,
    method         TEXT NOT NULL,          -- auto | manual | second_look
    flagged        INTEGER NOT NULL DEFAULT 0,  -- a later re-check disagreed
    delay_s        REAL,                   -- second_look: seconds after the person left
    UNIQUE (meeting_id, person_id)
);
CREATE TABLE IF NOT EXISTS sightings (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    meeting_id  INTEGER REFERENCES meetings(id),
    ts          TEXT NOT NULL,
    track_id    INTEGER,
    kind        TEXT NOT NULL,             -- confirmed | unknown | conflict | disputed
    person_id   INTEGER REFERENCES people(id) ON DELETE SET NULL,
    score       REAL,
    crop_path   TEXT,
    embedding   BLOB,
    model       TEXT,
    resolved    INTEGER NOT NULL DEFAULT 0
);
"""


def now_iso() -> str:
    return datetime.now().isoformat(timespec="seconds")


class Database:
    def __init__(self, path: Path, data_dir: Path | None = None):
        self.path = Path(path)
        self.data_dir = Path(data_dir) if data_dir else self.path.parent
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self.conn = sqlite3.connect(str(self.path), check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self.conn.execute("PRAGMA foreign_keys = ON")
        self.conn.executescript(SCHEMA)
        self._migrate()
        self.conn.commit()

    def _migrate(self) -> None:
        """Add columns introduced after a database was created (keeps old data)."""
        cols = {r[1] for r in self.conn.execute("PRAGMA table_info(attendance)").fetchall()}
        if "delay_s" not in cols:
            self.conn.execute("ALTER TABLE attendance ADD COLUMN delay_s REAL")

    def close(self) -> None:
        with self._lock:
            self.conn.close()

    # ---------------------------------------------------------------- helpers

    def _exec(self, sql: str, params: tuple = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self.conn.execute(sql, params)
            self.conn.commit()
            return cur

    def _query(self, sql: str, params: tuple = ()) -> list[dict]:
        with self._lock:
            return [dict(r) for r in self.conn.execute(sql, params).fetchall()]

    def save_image(self, folder: str, img: np.ndarray, ext: str = ".png") -> str:
        """Write an image under data/crops/<folder>/ and return its relative path."""
        rel = Path("crops") / folder / f"{uuid.uuid4().hex}{ext}"
        full = self.data_dir / rel
        full.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(full), img)
        return rel.as_posix()

    def abs_path(self, rel: str) -> Path:
        return self.data_dir / rel

    def _delete_file(self, rel: str | None) -> None:
        if rel:
            try:
                (self.data_dir / rel).unlink(missing_ok=True)
            except OSError:
                pass

    # ----------------------------------------------------------------- people

    def add_person(self, name: str, role: str = "member") -> int:
        cur = self._exec("INSERT INTO people (name, role, created_at) VALUES (?, ?, ?)",
                         (name.strip(), role, now_iso()))
        return int(cur.lastrowid)

    def get_person(self, person_id: int) -> dict | None:
        rows = self._query("SELECT * FROM people WHERE id = ?", (person_id,))
        return rows[0] if rows else None

    def list_people(self) -> list[dict]:
        return self._query("""
            SELECT p.*, COUNT(t.id) AS n_templates, MIN(t.crop_path) AS crop_path
            FROM people p LEFT JOIN templates t ON t.person_id = p.id
            WHERE p.active = 1 GROUP BY p.id ORDER BY p.name COLLATE NOCASE""")

    def rename_person(self, person_id: int, name: str) -> None:
        self._exec("UPDATE people SET name = ? WHERE id = ?", (name.strip(), person_id))

    def delete_person(self, person_id: int) -> None:
        """Delete a person, their templates and attendance, and their crop files."""
        with self._lock:
            files = [r["crop_path"] for r in self._query(
                "SELECT crop_path FROM templates WHERE person_id = ?", (person_id,))]
            files += [r["thumbnail_path"] for r in self._query(
                "SELECT thumbnail_path FROM attendance WHERE person_id = ?", (person_id,))]
            self._exec("DELETE FROM people WHERE id = ?", (person_id,))
        for f in files:
            self._delete_file(f)

    # -------------------------------------------------------------- templates

    def add_template(self, person_id: int, vector: np.ndarray, model: str, crop: np.ndarray,
                     source: str, quality: float | None = None) -> int:
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        crop_path = self.save_image("templates", crop)
        cur = self._exec(
            "INSERT INTO templates (person_id, vector, dim, model, crop_path, source, quality, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (person_id, vec.tobytes(), vec.size, model, crop_path, source, quality, now_iso()))
        return int(cur.lastrowid)

    def add_template_vector(self, person_id: int, vector: np.ndarray, model: str, crop_path: str,
                            source: str, quality: float | None = None) -> int:
        """Like add_template, but reuses an existing crop file (re-embedding)."""
        vec = np.asarray(vector, dtype=np.float32).reshape(-1)
        cur = self._exec(
            "INSERT INTO templates (person_id, vector, dim, model, crop_path, source, quality, created_at)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?)",
            (person_id, vec.tobytes(), vec.size, model, crop_path, source, quality, now_iso()))
        return int(cur.lastrowid)

    def templates(self, model: str | None = None) -> list[dict]:
        sql = ("SELECT t.*, p.name FROM templates t JOIN people p ON p.id = t.person_id "
               "WHERE p.active = 1")
        params: tuple = ()
        if model is not None:
            sql += " AND t.model = ?"
            params = (model,)
        rows = self._query(sql + " ORDER BY t.id", params)
        for r in rows:
            r["vector"] = np.frombuffer(r["vector"], dtype=np.float32).copy()
        return rows

    def templates_for_person(self, person_id: int) -> list[dict]:
        return [r for r in self.templates() if r["person_id"] == person_id]

    # --------------------------------------------------------------- meetings

    def meeting_for(self, day: date | None = None) -> int:
        """The meeting for a date, created on first use. Restarts reopen it."""
        d = (day or date.today()).isoformat()
        with self._lock:
            self.conn.execute("INSERT OR IGNORE INTO meetings (date, started_at) VALUES (?, ?)",
                              (d, now_iso()))
            self.conn.commit()
            return int(self.conn.execute("SELECT id FROM meetings WHERE date = ?", (d,)).fetchone()[0])

    def list_meetings(self) -> list[dict]:
        return self._query("""
            SELECT m.*, COUNT(a.id) AS n_present FROM meetings m
            LEFT JOIN attendance a ON a.meeting_id = m.id
            GROUP BY m.id ORDER BY m.date DESC""")

    # ------------------------------------------------------------- attendance

    def upsert_attendance(self, meeting_id: int, person_id: int, seen_at: str,
                          score: float | None, thumbnail_path: str | None, method: str,
                          delay_s: float | None = None, touch_only: bool = False) -> bool:
        """Insert the row, or update last_seen / best_score if it exists.

        Returns True if a new row was created. UNIQUE(meeting_id, person_id)
        guarantees one row per person per meeting even across restarts.
        ``touch_only`` (late second-look check-ins): an existing row only gets
        its last_seen updated, nothing else.
        """
        with self._lock:
            existed = self.conn.execute(
                "SELECT 1 FROM attendance WHERE meeting_id = ? AND person_id = ?",
                (meeting_id, person_id)).fetchone() is not None
            on_conflict = ("last_seen = MAX(attendance.last_seen, excluded.last_seen)" if touch_only else
                           """last_seen  = excluded.last_seen,
                    best_score = MAX(COALESCE(attendance.best_score, -1),
                                     COALESCE(excluded.best_score, -1))""")
            self.conn.execute(f"""
                INSERT INTO attendance (meeting_id, person_id, first_seen, last_seen,
                                        best_score, thumbnail_path, method, delay_s)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT (meeting_id, person_id) DO UPDATE SET {on_conflict}""",
                (meeting_id, person_id, seen_at, seen_at, score, thumbnail_path, method, delay_s))
            self.conn.commit()
            return not existed

    def attendance(self, meeting_id: int) -> list[dict]:
        return self._query("""
            SELECT a.*, p.name FROM attendance a JOIN people p ON p.id = a.person_id
            WHERE a.meeting_id = ? ORDER BY a.first_seen""", (meeting_id,))

    def count_attendance(self, meeting_id: int | None = None) -> int:
        if meeting_id is None:
            return int(self._query("SELECT COUNT(*) AS n FROM attendance")[0]["n"])
        return int(self._query("SELECT COUNT(*) AS n FROM attendance WHERE meeting_id = ?",
                               (meeting_id,))[0]["n"])

    def delete_attendance(self, meeting_id: int, person_id: int) -> None:
        self._exec("DELETE FROM attendance WHERE meeting_id = ? AND person_id = ?",
                   (meeting_id, person_id))

    def flag_attendance(self, meeting_id: int, person_id: int) -> None:
        self._exec("UPDATE attendance SET flagged = 1 WHERE meeting_id = ? AND person_id = ?",
                   (meeting_id, person_id))

    # -------------------------------------------------------------- sightings

    def add_sighting(self, meeting_id: int | None, kind: str, track_id: int | None,
                     person_id: int | None, score: float | None, crop: np.ndarray | None,
                     embedding: np.ndarray | None, model: str | None) -> int:
        crop_path = self.save_image("sightings", crop, ".jpg") if crop is not None else None
        emb = np.asarray(embedding, dtype=np.float32).tobytes() if embedding is not None else None
        cur = self._exec(
            "INSERT INTO sightings (meeting_id, ts, track_id, kind, person_id, score, crop_path,"
            " embedding, model) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (meeting_id, now_iso(), track_id, kind, person_id, score, crop_path, emb, model))
        return int(cur.lastrowid)

    def sightings(self, unresolved_only: bool = True, limit: int = 200) -> list[dict]:
        sql = ("SELECT s.id, s.meeting_id, s.ts, s.track_id, s.kind, s.person_id, s.score,"
               " s.crop_path, s.model, s.resolved, p.name FROM sightings s"
               " LEFT JOIN people p ON p.id = s.person_id")
        if unresolved_only:
            sql += " WHERE s.resolved = 0"
        return self._query(sql + " ORDER BY s.id DESC LIMIT ?", (limit,))

    def get_sighting(self, sighting_id: int) -> dict | None:
        rows = self._query("SELECT * FROM sightings WHERE id = ?", (sighting_id,))
        if not rows:
            return None
        r = rows[0]
        if r["embedding"] is not None:
            r["embedding"] = np.frombuffer(r["embedding"], dtype=np.float32).copy()
        return r

    def resolve_sighting(self, sighting_id: int) -> None:
        """Mark a Review item done and delete its face crop and vector.

        A visitor's face shouldn't linger once a human has looked at it; if the
        crop was added to someone, the template keeps its own copy.
        """
        rows = self._query("SELECT crop_path FROM sightings WHERE id = ?", (sighting_id,))
        self._exec("UPDATE sightings SET resolved = 1, crop_path = NULL, embedding = NULL WHERE id = ?",
                   (sighting_id,))
        if rows:
            self._delete_file(rows[0]["crop_path"])
