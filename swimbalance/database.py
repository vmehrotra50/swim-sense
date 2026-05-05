import sqlite3
import uuid
import csv
import io
from datetime import datetime
from typing import List, Optional, Dict, Any
from dataclasses import dataclass


@dataclass
class SessionSummary:
    id: str
    start_time: str
    end_time: Optional[str]
    duration_seconds: int
    strokes_left: int
    strokes_right: int
    avg_duration_left_ms: float
    avg_duration_right_ms: float
    asymmetry_percent: float
    notes: str


class Database:
    def __init__(self, db_path: str = "swimbalance.db"):
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path, check_same_thread=False)
        self.conn.row_factory = sqlite3.Row
        self._create_tables()

    def _create_tables(self):
        cursor = self.conn.cursor()
        cursor.executescript("""
            CREATE TABLE IF NOT EXISTS sessions (
                id TEXT PRIMARY KEY,
                start_time DATETIME,
                end_time DATETIME,
                duration_seconds INTEGER,
                strokes_left INTEGER DEFAULT 0,
                strokes_right INTEGER DEFAULT 0,
                avg_duration_left_ms REAL DEFAULT 0.0,
                avg_duration_right_ms REAL DEFAULT 0.0,
                asymmetry_percent REAL DEFAULT 0.0,
                notes TEXT DEFAULT ''
            );

            CREATE TABLE IF NOT EXISTS raw_data (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                hand TEXT,
                timestamp_ms INTEGER,
                accel_x REAL,
                accel_y REAL,
                accel_z REAL,
                gyro_x REAL,
                gyro_y REAL,
                gyro_z REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );

            CREATE TABLE IF NOT EXISTS strokes (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                session_id TEXT,
                hand TEXT,
                stroke_number INTEGER,
                start_time_ms INTEGER,
                end_time_ms INTEGER,
                duration_ms INTEGER,
                peak_accel_g REAL,
                FOREIGN KEY (session_id) REFERENCES sessions(id)
            );

            CREATE INDEX IF NOT EXISTS idx_raw_data_session ON raw_data(session_id);
            CREATE INDEX IF NOT EXISTS idx_strokes_session ON strokes(session_id);
        """)
        self.conn.commit()

    def create_session(self) -> str:
        session_id = str(uuid.uuid4())
        now = datetime.now().isoformat()
        self.conn.execute(
            "INSERT INTO sessions (id, start_time, duration_seconds) VALUES (?, ?, 0)",
            (session_id, now),
        )
        self.conn.commit()
        return session_id

    def end_session(
        self,
        session_id: str,
        strokes_left: int,
        strokes_right: int,
        avg_duration_left_ms: float,
        avg_duration_right_ms: float,
        asymmetry_percent: float,
    ):
        now = datetime.now().isoformat()
        row = self.conn.execute(
            "SELECT start_time FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if row:
            start = datetime.fromisoformat(row["start_time"])
            duration = int((datetime.now() - start).total_seconds())
        else:
            duration = 0

        self.conn.execute(
            """UPDATE sessions SET
                end_time = ?, duration_seconds = ?,
                strokes_left = ?, strokes_right = ?,
                avg_duration_left_ms = ?, avg_duration_right_ms = ?,
                asymmetry_percent = ?
            WHERE id = ?""",
            (
                now, duration,
                strokes_left, strokes_right,
                avg_duration_left_ms, avg_duration_right_ms,
                asymmetry_percent,
                session_id,
            ),
        )
        self.conn.commit()

    def insert_raw_data_batch(self, rows: List[tuple]):
        self.conn.executemany(
            """INSERT INTO raw_data
               (session_id, hand, timestamp_ms, accel_x, accel_y, accel_z, gyro_x, gyro_y, gyro_z)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.conn.commit()

    def insert_strokes(self, session_id: str, hand: str, strokes: List[Dict[str, Any]]):
        rows = [
            (
                session_id, hand,
                s["stroke_number"], s["start_time_ms"], s["end_time_ms"],
                s["duration_ms"], s["peak_accel_g"],
            )
            for s in strokes
        ]
        self.conn.executemany(
            """INSERT INTO strokes
               (session_id, hand, stroke_number, start_time_ms, end_time_ms, duration_ms, peak_accel_g)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        self.conn.commit()

    def list_sessions(self) -> List[SessionSummary]:
        rows = self.conn.execute(
            "SELECT * FROM sessions ORDER BY start_time DESC"
        ).fetchall()
        return [
            SessionSummary(
                id=r["id"],
                start_time=r["start_time"],
                end_time=r["end_time"],
                duration_seconds=r["duration_seconds"],
                strokes_left=r["strokes_left"],
                strokes_right=r["strokes_right"],
                avg_duration_left_ms=r["avg_duration_left_ms"],
                avg_duration_right_ms=r["avg_duration_right_ms"],
                asymmetry_percent=r["asymmetry_percent"],
                notes=r["notes"] or "",
            )
            for r in rows
        ]

    def get_session(self, session_id: str) -> Optional[SessionSummary]:
        r = self.conn.execute(
            "SELECT * FROM sessions WHERE id = ?", (session_id,)
        ).fetchone()
        if not r:
            return None
        return SessionSummary(
            id=r["id"],
            start_time=r["start_time"],
            end_time=r["end_time"],
            duration_seconds=r["duration_seconds"],
            strokes_left=r["strokes_left"],
            strokes_right=r["strokes_right"],
            avg_duration_left_ms=r["avg_duration_left_ms"],
            avg_duration_right_ms=r["avg_duration_right_ms"],
            asymmetry_percent=r["asymmetry_percent"],
            notes=r["notes"] or "",
        )

    def get_strokes(self, session_id: str, hand: Optional[str] = None) -> List[dict]:
        if hand:
            rows = self.conn.execute(
                "SELECT * FROM strokes WHERE session_id = ? AND hand = ? ORDER BY stroke_number",
                (session_id, hand),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM strokes WHERE session_id = ? ORDER BY hand, stroke_number",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def get_raw_data(self, session_id: str, hand: Optional[str] = None) -> List[dict]:
        if hand:
            rows = self.conn.execute(
                "SELECT * FROM raw_data WHERE session_id = ? AND hand = ? ORDER BY timestamp_ms",
                (session_id, hand),
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM raw_data WHERE session_id = ? ORDER BY timestamp_ms",
                (session_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    def export_session_csv(self, session_id: str) -> str:
        rows = self.get_raw_data(session_id)
        output = io.StringIO()
        writer = csv.writer(output)
        writer.writerow(["hand", "timestamp_ms", "accel_x", "accel_y", "accel_z", "gyro_x", "gyro_y", "gyro_z"])
        for r in rows:
            writer.writerow([
                r["hand"], r["timestamp_ms"],
                r["accel_x"], r["accel_y"], r["accel_z"],
                r["gyro_x"], r["gyro_y"], r["gyro_z"],
            ])
        return output.getvalue()

    def delete_session(self, session_id: str):
        self.conn.execute("DELETE FROM raw_data WHERE session_id = ?", (session_id,))
        self.conn.execute("DELETE FROM strokes WHERE session_id = ?", (session_id,))
        self.conn.execute("DELETE FROM sessions WHERE id = ?", (session_id,))
        self.conn.commit()

    def close(self):
        self.conn.close()
