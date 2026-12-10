"""SQLite is the source of truth. Partial and failed runs are never cache hits."""

import json
import sqlite3
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from .schemas import Detection, Observation

SCHEMA = """
CREATE TABLE videos(
 id TEXT PRIMARY KEY, sha256 TEXT NOT NULL UNIQUE, name TEXT NOT NULL, path TEXT NOT NULL,
 width INTEGER NOT NULL, height INTEGER NOT NULL, fps REAL, duration REAL NOT NULL,
 created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE runs(
 id TEXT PRIMARY KEY, video_id TEXT NOT NULL REFERENCES videos ON DELETE CASCADE,
 fingerprint TEXT NOT NULL, profile TEXT NOT NULL, status TEXT NOT NULL,
 options TEXT NOT NULL, metrics TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX runs_cache ON runs(video_id, fingerprint, status);
CREATE TABLE frames(
 run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE, frame_id INTEGER NOT NULL,
 time REAL NOT NULL, PRIMARY KEY(run_id, frame_id)
);
CREATE INDEX frames_time ON frames(run_id, time);
CREATE TABLE tracks(
 run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE, track_id INTEGER NOT NULL,
 label TEXT NOT NULL, first_time REAL NOT NULL, last_time REAL NOT NULL, status TEXT NOT NULL,
 PRIMARY KEY(run_id, track_id)
);
CREATE TABLE detections(
 run_id TEXT NOT NULL, frame_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,
 class_id INTEGER NOT NULL, label TEXT NOT NULL, box TEXT NOT NULL, confidence REAL NOT NULL,
 PRIMARY KEY(run_id, frame_id, ordinal),
 FOREIGN KEY(run_id, frame_id) REFERENCES frames ON DELETE CASCADE
);
CREATE TABLE track_observations(
 run_id TEXT NOT NULL, frame_id INTEGER NOT NULL, ordinal INTEGER NOT NULL,
 track_id INTEGER NOT NULL, cx REAL NOT NULL, cy REAL NOT NULL,
 PRIMARY KEY(run_id, frame_id, ordinal),
 FOREIGN KEY(run_id, frame_id, ordinal) REFERENCES detections ON DELETE CASCADE,
 FOREIGN KEY(run_id, track_id) REFERENCES tracks ON DELETE CASCADE
);
CREATE INDEX track_history ON track_observations(run_id, track_id, frame_id);
CREATE TABLE pose_keypoints(
 run_id TEXT NOT NULL, frame_id INTEGER NOT NULL, ordinal INTEGER NOT NULL, keypoints TEXT NOT NULL,
 PRIMARY KEY(run_id, frame_id, ordinal),
 FOREIGN KEY(run_id, frame_id, ordinal) REFERENCES detections ON DELETE CASCADE
);
CREATE TABLE segments(
 id INTEGER PRIMARY KEY, run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE,
 start_time REAL NOT NULL, end_time REAL NOT NULL, representative_time REAL NOT NULL,
 kind TEXT NOT NULL
);
CREATE INDEX segment_time ON segments(run_id, start_time);
CREATE TABLE embedding_refs(
 run_id TEXT NOT NULL REFERENCES runs ON DELETE CASCADE, vector_id INTEGER NOT NULL,
 segment_id INTEGER NOT NULL REFERENCES segments ON DELETE CASCADE, PRIMARY KEY(run_id, vector_id)
);
CREATE TABLE queries(
 id TEXT PRIMARY KEY, video_id TEXT NOT NULL REFERENCES videos ON DELETE CASCADE,
 request TEXT NOT NULL, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE INDEX queries_video ON queries(video_id);
CREATE TABLE query_results(
 query_id TEXT PRIMARY KEY REFERENCES queries ON DELETE CASCADE, answer TEXT NOT NULL
);
CREATE TABLE activities(
 query_id TEXT NOT NULL REFERENCES queries ON DELETE CASCADE, ordinal INTEGER NOT NULL,
 start_time REAL NOT NULL, end_time REAL NOT NULL, event TEXT NOT NULL, PRIMARY KEY(query_id, ordinal)
);
CREATE INDEX activity_time ON activities(query_id, start_time, end_time);
CREATE TABLE benchmarks(
 id TEXT PRIMARY KEY, status TEXT NOT NULL, result TEXT, created_at TEXT DEFAULT CURRENT_TIMESTAMP
);
CREATE TABLE provider_cache(key TEXT PRIMARY KEY, response TEXT NOT NULL);
"""


class Database:
    def __init__(self, path: Path):
        self.path = path
        with self.connect() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            version = conn.execute("PRAGMA user_version").fetchone()[0]
            if version == 0:
                conn.executescript(f"BEGIN;{SCHEMA}PRAGMA user_version=1;COMMIT;")
            elif version != 1:
                raise RuntimeError(f"Unsupported database schema {version}")
            conn.execute("DELETE FROM runs WHERE status IN ('queued','running')")
            conn.execute("UPDATE benchmarks SET status='interrupted' WHERE status IN ('queued','running')")

    @contextmanager
    def connect(self):
        conn = sqlite3.connect(self.path, timeout=30)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys=ON")
        try:
            with conn:
                yield conn
        finally:
            conn.close()

    def one(self, sql, args=()):
        with self.connect() as conn:
            row = conn.execute(sql, args).fetchone()
            return dict(row) if row is not None else None

    def all(self, sql, args=()):
        with self.connect() as conn:
            return [dict(row) for row in conn.execute(sql, args)]

    def execute(self, sql, args=()):
        with self.connect() as conn:
            conn.execute(sql, args)

    def write_observations(self, run_id, observations):
        with self.connect() as conn:
            for observation in observations:
                frame_key = (run_id, observation.frame_id)
                conn.execute("INSERT INTO frames VALUES (?,?,?)", (*frame_key, observation.time))
                for index, item in enumerate(observation.detections):
                    key = (*frame_key, index)
                    conn.execute(
                        "INSERT INTO detections VALUES (?,?,?,?,?,?,?)",
                        (*key, item.class_id, item.label, json.dumps(item.box), item.confidence),
                    )
                    if item.track_id is not None:
                        conn.execute(
                            """
                            INSERT INTO tracks VALUES (?,?,?,?,?,'active')
                            ON CONFLICT(run_id,track_id) DO UPDATE SET last_time=excluded.last_time
                            """,
                            (run_id, item.track_id, item.label, observation.time, observation.time),
                        )
                        x1, y1, x2, y2 = item.box
                        conn.execute(
                            "INSERT INTO track_observations VALUES (?,?,?,?,?,?)",
                            (*key, item.track_id, (x1 + x2) / 2, (y1 + y2) / 2),
                        )
                    if item.pose:
                        conn.execute(
                            "INSERT INTO pose_keypoints VALUES (?,?,?,?)", (*key, json.dumps(item.pose))
                        )

    def observations(self, run_id, start=0.0, end=float("inf")):
        sql = """
            SELECT f.frame_id, f.time, d.class_id, d.label, d.box, d.confidence, t.track_id, p.keypoints
            FROM frames f LEFT JOIN detections d USING(run_id,frame_id)
            LEFT JOIN track_observations t USING(run_id,frame_id,ordinal)
            LEFT JOIN pose_keypoints p USING(run_id,frame_id,ordinal)
            WHERE f.run_id=? AND f.time BETWEEN ? AND ? ORDER BY f.time,d.ordinal
        """
        with self.connect() as conn:
            current = None
            for row in conn.execute(sql, (run_id, start, end)):
                if current is None or current.frame_id != row["frame_id"]:
                    if current is not None:
                        yield current
                    current = Observation(row["frame_id"], row["time"], [])
                if row["class_id"] is not None:
                    current.detections.append(
                        Detection(
                            tuple(json.loads(row["box"])),
                            row["class_id"],
                            row["label"],
                            row["confidence"],
                            row["track_id"],
                            json.loads(row["keypoints"]) if row["keypoints"] else [],
                        )
                    )
            if current is not None:
                yield current

    def save_answer(self, request, answer):
        with self.connect() as conn:
            conn.execute(
                "INSERT INTO queries(id,video_id,request) VALUES (?,?,?)",
                (answer.query_id, request.video_id, request.model_dump_json()),
            )
            conn.execute(
                "INSERT INTO query_results VALUES (?,?)", (answer.query_id, answer.model_dump_json())
            )
            conn.executemany(
                "INSERT INTO activities VALUES (?,?,?,?,?)",
                (
                    (answer.query_id, idx, event.start_time, event.end_time, event.model_dump_json())
                    for idx, event in enumerate(answer.events)
                ),
            )

    def tracks(self, run_id, *, history=False):
        rows = self.all(
            """SELECT *, last_time-first_time AS duration FROM tracks WHERE run_id=?
                           ORDER BY track_id""",
            (run_id,),
        )
        if history:
            by_id = {row["track_id"]: row for row in rows}
            for row in rows:
                row["observations"] = []
            for observation in self.observations(run_id):
                for item in observation.detections:
                    if item.track_id is None:
                        continue
                    x1, y1, x2, y2 = item.box
                    by_id[item.track_id]["observations"].append(
                        dict(
                            time=observation.time,
                            frame_id=observation.frame_id,
                            centroid=[(x1 + x2) / 2, (y1 + y2) / 2],
                            **asdict(item),
                        )
                    )
        return rows
