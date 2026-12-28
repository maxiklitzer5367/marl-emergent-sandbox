"""Atomic file I/O helpers and WAL-enabled SQLite persistence database."""

from __future__ import annotations

import hashlib
import json
import os
import sqlite3
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import numpy as np


class _NumpyJSONEncoder(json.JSONEncoder):
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            val = float(obj)
            if np.isnan(val) or np.isinf(val):
                return 0.0
            return val
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, Path):
            return str(obj)
        if hasattr(obj, "model_dump"):
            return obj.model_dump()
        if hasattr(obj, "to_dict"):
            return obj.to_dict()
        return super().default(obj)


def ensure_parent(path: Path | str) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    return target


def atomic_write_bytes(path: Path | str, data: bytes) -> Path:
    target = ensure_parent(path)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.", suffix=".tmp", dir=str(target.parent))
    try:
        with os.fdopen(fd, "wb") as handle:
            handle.write(data)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_name, target)
    except Exception:
        if os.path.exists(tmp_name):
            os.unlink(tmp_name)
        raise
    return target


def atomic_write_text(path: Path | str, content: str, encoding: str = "utf-8") -> Path:
    return atomic_write_bytes(path, content.encode(encoding))


def atomic_write_json(path: Path | str, payload: Any, indent: int = 2) -> Path:
    serialized = json.dumps(payload, cls=_NumpyJSONEncoder, indent=indent, ensure_ascii=False)
    return atomic_write_text(path, serialized + "\n", encoding="utf-8")


def read_json(path: Path | str) -> Any:
    target = Path(path)
    # utf-8-sig handles UTF-8 files with or without BOM (Windows PowerShell 5.1 safe)
    with target.open("r", encoding="utf-8-sig") as handle:
        return json.load(handle)


def sha256_file(path: Path | str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        while True:
            chunk = handle.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


class SandboxDatabase:
    """Thread-safe SQLite store (WAL mode) for runs, Elo rankings, matches, metrics & checkpoints."""

    SCHEMA_VERSION = 1

    def __init__(self, db_path: Path | str, busy_timeout_ms: int = 10000) -> None:
        self.db_path = ensure_parent(db_path)
        self.busy_timeout_ms = int(busy_timeout_ms)
        self._local = threading.local()
        self._write_lock = threading.RLock()
        self._connections: List[sqlite3.Connection] = []
        self._conn_list_lock = threading.Lock()
        self._init_schema()

    def _get_conn(self) -> sqlite3.Connection:
        conn = getattr(self._local, "conn", None)
        if conn is None:
            conn = sqlite3.connect(
                str(self.db_path),
                timeout=max(1.0, self.busy_timeout_ms / 1000.0),
                check_same_thread=False,
            )
            conn.row_factory = sqlite3.Row
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA synchronous=NORMAL;")
            conn.execute("PRAGMA foreign_keys=ON;")
            conn.execute(f"PRAGMA busy_timeout={self.busy_timeout_ms};")
            self._local.conn = conn
            with self._conn_list_lock:
                self._connections.append(conn)
        return conn

    def _init_schema(self) -> None:
        with self._write_lock:
            conn = self._get_conn()
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS schema_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    env_name TEXT NOT NULL,
                    scenario_name TEXT NOT NULL,
                    config_json TEXT NOT NULL,
                    started_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    total_steps INTEGER NOT NULL DEFAULT 0,
                    total_episodes INTEGER NOT NULL DEFAULT 0,
                    status TEXT NOT NULL DEFAULT 'running'
                );

                CREATE TABLE IF NOT EXISTS agents (
                    agent_key TEXT PRIMARY KEY,
                    policy_group TEXT NOT NULL,
                    env_name TEXT NOT NULL,
                    display_name TEXT NOT NULL,
                    morphology_json TEXT,
                    generation INTEGER NOT NULL DEFAULT 0,
                    parent_key TEXT,
                    elo_rating REAL NOT NULL DEFAULT 1200.0,
                    peak_elo REAL NOT NULL DEFAULT 1200.0,
                    games_played INTEGER NOT NULL DEFAULT 0,
                    wins INTEGER NOT NULL DEFAULT 0,
                    losses INTEGER NOT NULL DEFAULT 0,
                    draws INTEGER NOT NULL DEFAULT 0,
                    total_reward_sum REAL NOT NULL DEFAULT 0.0,
                    total_survival_sum REAL NOT NULL DEFAULT 0.0,
                    best_episode_reward REAL NOT NULL DEFAULT -1e9,
                    active INTEGER NOT NULL DEFAULT 1,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}'
                );

                CREATE INDEX IF NOT EXISTS idx_agents_env_elo
                    ON agents(env_name, elo_rating DESC);

                CREATE TABLE IF NOT EXISTS elo_history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    agent_key TEXT NOT NULL,
                    run_id TEXT,
                    step INTEGER NOT NULL,
                    episode INTEGER NOT NULL,
                    elo_rating REAL NOT NULL,
                    delta REAL NOT NULL,
                    opponent_key TEXT,
                    result REAL NOT NULL,
                    timestamp REAL NOT NULL,
                    FOREIGN KEY(agent_key) REFERENCES agents(agent_key) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_elo_history_agent_step
                    ON elo_history(agent_key, step);

                CREATE TABLE IF NOT EXISTS matches (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    env_name TEXT NOT NULL,
                    episode INTEGER NOT NULL,
                    team_a_keys TEXT NOT NULL,
                    team_b_keys TEXT NOT NULL,
                    winner TEXT,
                    duration_steps INTEGER NOT NULL,
                    score_a REAL NOT NULL,
                    score_b REAL NOT NULL,
                    metadata_json TEXT NOT NULL DEFAULT '{}',
                    timestamp REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_matches_env_ts
                    ON matches(env_name, timestamp DESC);

                CREATE TABLE IF NOT EXISTS metrics (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    run_id TEXT,
                    env_name TEXT NOT NULL,
                    step INTEGER NOT NULL,
                    episode INTEGER NOT NULL,
                    metric_name TEXT NOT NULL,
                    metric_value REAL NOT NULL,
                    group_name TEXT NOT NULL DEFAULT 'global',
                    timestamp REAL NOT NULL
                );

                CREATE INDEX IF NOT EXISTS idx_metrics_lookup
                    ON metrics(env_name, metric_name, group_name, step);

                CREATE TABLE IF NOT EXISTS checkpoints (
                    checkpoint_id TEXT PRIMARY KEY,
                    run_id TEXT,
                    env_name TEXT NOT NULL,
                    tag TEXT NOT NULL,
                    file_path TEXT NOT NULL,
                    sha256 TEXT NOT NULL,
                    total_steps INTEGER NOT NULL,
                    total_episodes INTEGER NOT NULL,
                    mean_reward REAL NOT NULL,
                    size_bytes INTEGER NOT NULL,
                    is_auto INTEGER NOT NULL DEFAULT 0,
                    is_pinned INTEGER NOT NULL DEFAULT 0,
                    config_json TEXT NOT NULL,
                    created_at REAL NOT NULL,
                    notes TEXT NOT NULL DEFAULT ''
                );

                CREATE INDEX IF NOT EXISTS idx_checkpoints_env_created
                    ON checkpoints(env_name, created_at DESC);

                CREATE TABLE IF NOT EXISTS morphology_presets (
                    preset_id TEXT PRIMARY KEY,
                    name TEXT NOT NULL,
                    dna_json TEXT NOT NULL,
                    best_survival REAL NOT NULL DEFAULT 0.0,
                    best_distance REAL NOT NULL DEFAULT 0.0,
                    best_elo REAL NOT NULL DEFAULT 1200.0,
                    created_at REAL NOT NULL,
                    updated_at REAL NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
                ("schema_version", str(self.SCHEMA_VERSION)),
            )
            conn.commit()

    def close(self) -> None:
        with self._conn_list_lock:
            for conn in self._connections:
                try:
                    conn.close()
                except sqlite3.Error:
                    pass
            self._connections.clear()
        if hasattr(self._local, "conn"):
            delattr(self._local, "conn")

    # ---- Runs ----
    def upsert_run(
        self,
        run_id: str,
        env_name: str,
        scenario_name: str,
        config: Dict[str, Any],
        status: str = "running",
    ) -> None:
        now = time.time()
        cfg_json = json.dumps(config, cls=_NumpyJSONEncoder, ensure_ascii=False)
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO runs(run_id, env_name, scenario_name, config_json, started_at, updated_at, status)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    scenario_name=excluded.scenario_name,
                    config_json=excluded.config_json,
                    updated_at=excluded.updated_at,
                    status=excluded.status
                """,
                (run_id, env_name, scenario_name, cfg_json, now, now, status),
            )
            conn.commit()

    def update_run_progress(
        self,
        run_id: str,
        total_steps: int,
        total_episodes: int,
        status: Optional[str] = None,
    ) -> None:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            if status is not None:
                conn.execute(
                    """
                    UPDATE runs SET total_steps=?, total_episodes=?, status=?, updated_at=?
                    WHERE run_id=?
                    """,
                    (int(total_steps), int(total_episodes), status, now, run_id),
                )
            else:
                conn.execute(
                    """
                    UPDATE runs SET total_steps=?, total_episodes=?, updated_at=?
                    WHERE run_id=?
                    """,
                    (int(total_steps), int(total_episodes), now, run_id),
                )
            conn.commit()

    def list_runs(self, env_name: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        if env_name:
            rows = conn.execute(
                "SELECT * FROM runs WHERE env_name=? ORDER BY updated_at DESC LIMIT ?",
                (env_name, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY updated_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        result: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["config"] = json.loads(item.pop("config_json") or "{}")
            result.append(item)
        return result

    # ---- Agents & Leaderboard ----
    def upsert_agent(
        self,
        agent_key: str,
        policy_group: str,
        env_name: str,
        display_name: str,
        initial_elo: float = 1200.0,
        morphology: Optional[Dict[str, Any]] = None,
        generation: int = 0,
        parent_key: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
        active: bool = True,
    ) -> None:
        now = time.time()
        morph_json = json.dumps(morphology, cls=_NumpyJSONEncoder) if morphology is not None else None
        meta_json = json.dumps(metadata or {}, cls=_NumpyJSONEncoder)
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO agents(
                    agent_key, policy_group, env_name, display_name, morphology_json,
                    generation, parent_key, elo_rating, peak_elo, active,
                    created_at, updated_at, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(agent_key) DO UPDATE SET
                    display_name=excluded.display_name,
                    morphology_json=COALESCE(excluded.morphology_json, agents.morphology_json),
                    generation=MAX(agents.generation, excluded.generation),
                    active=excluded.active,
                    updated_at=excluded.updated_at,
                    metadata_json=excluded.metadata_json
                """,
                (
                    agent_key,
                    policy_group,
                    env_name,
                    display_name,
                    morph_json,
                    int(generation),
                    parent_key,
                    float(initial_elo),
                    float(initial_elo),
                    1 if active else 0,
                    now,
                    now,
                    meta_json,
                ),
            )
            conn.commit()

    def update_agent_stats(
        self,
        agent_key: str,
        elo_rating: float,
        reward: float,
        survival_steps: int,
        outcome: str,  # "win", "loss", "draw", "none"
    ) -> None:
        now = time.time()
        win_inc = 1 if outcome == "win" else 0
        loss_inc = 1 if outcome == "loss" else 0
        draw_inc = 1 if outcome == "draw" else 0
        game_inc = 1 if outcome in ("win", "loss", "draw") else 0
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                UPDATE agents SET
                    elo_rating=?,
                    peak_elo=MAX(peak_elo, ?),
                    games_played=games_played + ?,
                    wins=wins + ?,
                    losses=losses + ?,
                    draws=draws + ?,
                    total_reward_sum=total_reward_sum + ?,
                    total_survival_sum=total_survival_sum + ?,
                    best_episode_reward=MAX(best_episode_reward, ?),
                    updated_at=?
                WHERE agent_key=?
                """,
                (
                    float(elo_rating),
                    float(elo_rating),
                    game_inc,
                    win_inc,
                    loss_inc,
                    draw_inc,
                    float(reward),
                    float(survival_steps),
                    float(reward),
                    now,
                    agent_key,
                ),
            )
            conn.commit()

    def get_agent(self, agent_key: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute("SELECT * FROM agents WHERE agent_key=?", (agent_key,)).fetchone()
        if row is None:
            return None
        return self._format_agent_row(row)

    @staticmethod
    def _format_agent_row(row: sqlite3.Row) -> Dict[str, Any]:
        item = dict(row)
        games = int(item["games_played"])
        item["win_rate"] = round(float(item["wins"]) / games, 4) if games > 0 else 0.0
        item["avg_reward"] = round(float(item["total_reward_sum"]) / games, 4) if games > 0 else 0.0
        item["avg_survival_steps"] = (
            round(float(item["total_survival_sum"]) / games, 2) if games > 0 else 0.0
        )
        if item["best_episode_reward"] <= -1e8:
            item["best_episode_reward"] = 0.0
        item["active"] = bool(item["active"])
        morph = item.pop("morphology_json")
        item["morphology"] = json.loads(morph) if morph else None
        item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
        return item

    def get_leaderboard(
        self,
        env_name: Optional[str] = None,
        policy_group: Optional[str] = None,
        sort_by: str = "elo_rating",
        limit: int = 100,
    ) -> List[Dict[str, Any]]:
        allowed_sort = {
            "elo_rating": "elo_rating DESC",
            "peak_elo": "peak_elo DESC",
            "win_rate": "CASE WHEN games_played > 0 THEN CAST(wins AS REAL) / games_played ELSE 0 END DESC",
            "avg_survival_steps": "CASE WHEN games_played > 0 THEN total_survival_sum / games_played ELSE 0 END DESC",
            "best_episode_reward": "best_episode_reward DESC",
            "generation": "generation DESC",
        }
        order_clause = allowed_sort.get(sort_by, allowed_sort["elo_rating"])
        clauses: List[str] = []
        params: List[Any] = []
        if env_name:
            clauses.append("env_name=?")
            params.append(env_name)
        if policy_group:
            clauses.append("policy_group=?")
            params.append(policy_group)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        params.append(int(limit))
        conn = self._get_conn()
        rows = conn.execute(
            f"SELECT * FROM agents {where_sql} ORDER BY {order_clause} LIMIT ?",
            params,
        ).fetchall()
        return [self._format_agent_row(r) for r in rows]

    def record_elo_change(
        self,
        agent_key: str,
        run_id: Optional[str],
        step: int,
        episode: int,
        elo_rating: float,
        delta: float,
        opponent_key: Optional[str],
        result: float,
    ) -> None:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO elo_history(agent_key, run_id, step, episode, elo_rating, delta, opponent_key, result, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    agent_key,
                    run_id,
                    int(step),
                    int(episode),
                    float(elo_rating),
                    float(delta),
                    opponent_key,
                    float(result),
                    now,
                ),
            )
            conn.commit()

    def get_elo_history(
        self,
        agent_key: Optional[str] = None,
        limit: int = 300,
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        if agent_key:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM elo_history WHERE agent_key=? ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (agent_key, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT * FROM (
                    SELECT * FROM elo_history ORDER BY id DESC LIMIT ?
                ) ORDER BY id ASC
                """,
                (int(limit),),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Matches ----
    def record_match(
        self,
        run_id: Optional[str],
        env_name: str,
        episode: int,
        team_a_keys: List[str],
        team_b_keys: List[str],
        winner: Optional[str],
        duration_steps: int,
        score_a: float,
        score_b: float,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO matches(
                    run_id, env_name, episode, team_a_keys, team_b_keys,
                    winner, duration_steps, score_a, score_b, metadata_json, timestamp
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    env_name,
                    int(episode),
                    json.dumps(team_a_keys),
                    json.dumps(team_b_keys),
                    winner,
                    int(duration_steps),
                    float(score_a),
                    float(score_b),
                    json.dumps(metadata or {}, cls=_NumpyJSONEncoder),
                    now,
                ),
            )
            conn.commit()

    def get_recent_matches(self, env_name: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        if env_name:
            rows = conn.execute(
                "SELECT * FROM matches WHERE env_name=? ORDER BY id DESC LIMIT ?",
                (env_name, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM matches ORDER BY id DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["team_a_keys"] = json.loads(item["team_a_keys"])
            item["team_b_keys"] = json.loads(item["team_b_keys"])
            item["metadata"] = json.loads(item.pop("metadata_json") or "{}")
            out.append(item)
        return out

    # ---- Metrics ----
    def log_metrics_batch(self, rows: Iterable[Tuple[Optional[str], str, int, int, str, float, str, float]]) -> None:
        batch = list(rows)
        if not batch:
            return
        with self._write_lock:
            conn = self._get_conn()
            conn.executemany(
                """
                INSERT INTO metrics(run_id, env_name, step, episode, metric_name, metric_value, group_name, timestamp)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                """,
                batch,
            )
            conn.commit()

    def query_metrics(
        self,
        env_name: str,
        metric_name: str,
        group_name: str = "global",
        run_id: Optional[str] = None,
        max_points: int = 400,
    ) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        if run_id:
            count_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, MIN(step) AS min_s, MAX(step) AS max_s
                FROM metrics
                WHERE env_name=? AND metric_name=? AND group_name=? AND run_id=?
                """,
                (env_name, metric_name, group_name, run_id),
            ).fetchone()
        else:
            count_row = conn.execute(
                """
                SELECT COUNT(*) AS cnt, MIN(step) AS min_s, MAX(step) AS max_s
                FROM metrics
                WHERE env_name=? AND metric_name=? AND group_name=?
                """,
                (env_name, metric_name, group_name),
            ).fetchone()

        cnt = int(count_row["cnt"]) if count_row else 0
        if cnt == 0:
            return []

        if cnt <= max_points:
            if run_id:
                rows = conn.execute(
                    """
                    SELECT step, episode, metric_value AS value, timestamp
                    FROM metrics
                    WHERE env_name=? AND metric_name=? AND group_name=? AND run_id=?
                    ORDER BY step ASC, id ASC
                    """,
                    (env_name, metric_name, group_name, run_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT step, episode, metric_value AS value, timestamp
                    FROM metrics
                    WHERE env_name=? AND metric_name=? AND group_name=?
                    ORDER BY step ASC, id ASC
                    """,
                    (env_name, metric_name, group_name),
                ).fetchall()
            return [dict(r) for r in rows]

        # SQL bucket downsampling to preserve shape across millions of steps
        min_s = int(count_row["min_s"] or 0)
        max_s = int(count_row["max_s"] or 1)
        bucket_width = max(1, (max_s - min_s + max_points - 1) // max_points)
        if run_id:
            rows = conn.execute(
                """
                SELECT
                    CAST(AVG(step) AS INTEGER) AS step,
                    CAST(AVG(episode) AS INTEGER) AS episode,
                    AVG(metric_value) AS value,
                    AVG(timestamp) AS timestamp
                FROM metrics
                WHERE env_name=? AND metric_name=? AND group_name=? AND run_id=?
                GROUP BY (step - ?) / ?
                ORDER BY step ASC
                """,
                (env_name, metric_name, group_name, run_id, min_s, bucket_width),
            ).fetchall()
        else:
            rows = conn.execute(
                """
                SELECT
                    CAST(AVG(step) AS INTEGER) AS step,
                    CAST(AVG(episode) AS INTEGER) AS episode,
                    AVG(metric_value) AS value,
                    AVG(timestamp) AS timestamp
                FROM metrics
                WHERE env_name=? AND metric_name=? AND group_name=?
                GROUP BY (step - ?) / ?
                ORDER BY step ASC
                """,
                (env_name, metric_name, group_name, min_s, bucket_width),
            ).fetchall()
        return [dict(r) for r in rows]

    # ---- Checkpoints ----
    def register_checkpoint(
        self,
        checkpoint_id: str,
        run_id: Optional[str],
        env_name: str,
        tag: str,
        file_path: str,
        sha256: str,
        total_steps: int,
        total_episodes: int,
        mean_reward: float,
        size_bytes: int,
        is_auto: bool,
        config: Dict[str, Any],
        notes: str = "",
        is_pinned: bool = False,
    ) -> None:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT OR REPLACE INTO checkpoints(
                    checkpoint_id, run_id, env_name, tag, file_path, sha256,
                    total_steps, total_episodes, mean_reward, size_bytes,
                    is_auto, is_pinned, config_json, created_at, notes
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    checkpoint_id,
                    run_id,
                    env_name,
                    tag,
                    file_path,
                    sha256,
                    int(total_steps),
                    int(total_episodes),
                    float(mean_reward),
                    int(size_bytes),
                    1 if is_auto else 0,
                    1 if is_pinned else 0,
                    json.dumps(config, cls=_NumpyJSONEncoder),
                    now,
                    notes,
                ),
            )
            conn.commit()

    def list_checkpoints(self, env_name: Optional[str] = None, limit: int = 100) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        if env_name:
            rows = conn.execute(
                "SELECT * FROM checkpoints WHERE env_name=? ORDER BY created_at DESC LIMIT ?",
                (env_name, int(limit)),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM checkpoints ORDER BY created_at DESC LIMIT ?",
                (int(limit),),
            ).fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["is_auto"] = bool(item["is_auto"])
            item["is_pinned"] = bool(item["is_pinned"])
            item["config"] = json.loads(item.pop("config_json") or "{}")
            out.append(item)
        return out

    def get_checkpoint(self, checkpoint_id: str) -> Optional[Dict[str, Any]]:
        conn = self._get_conn()
        row = conn.execute(
            "SELECT * FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,)
        ).fetchone()
        if row is None:
            return None
        item = dict(row)
        item["is_auto"] = bool(item["is_auto"])
        item["is_pinned"] = bool(item["is_pinned"])
        item["config"] = json.loads(item.pop("config_json") or "{}")
        return item

    def pin_checkpoint(self, checkpoint_id: str, pinned: bool) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute(
                "UPDATE checkpoints SET is_pinned=? WHERE checkpoint_id=?",
                (1 if pinned else 0, checkpoint_id),
            )
            conn.commit()
            return cur.rowcount > 0

    def delete_checkpoint_record(self, checkpoint_id: str) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM checkpoints WHERE checkpoint_id=?", (checkpoint_id,))
            conn.commit()
            return cur.rowcount > 0

    # ---- Morphology Presets ----
    def save_morphology_preset(
        self,
        preset_id: str,
        name: str,
        dna: Dict[str, Any],
        best_survival: float = 0.0,
        best_distance: float = 0.0,
        best_elo: float = 1200.0,
    ) -> None:
        now = time.time()
        with self._write_lock:
            conn = self._get_conn()
            conn.execute(
                """
                INSERT INTO morphology_presets(
                    preset_id, name, dna_json, best_survival, best_distance, best_elo, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(preset_id) DO UPDATE SET
                    name=excluded.name,
                    dna_json=excluded.dna_json,
                    best_survival=MAX(morphology_presets.best_survival, excluded.best_survival),
                    best_distance=MAX(morphology_presets.best_distance, excluded.best_distance),
                    best_elo=MAX(morphology_presets.best_elo, excluded.best_elo),
                    updated_at=excluded.updated_at
                """,
                (
                    preset_id,
                    name,
                    json.dumps(dna, cls=_NumpyJSONEncoder),
                    float(best_survival),
                    float(best_distance),
                    float(best_elo),
                    now,
                    now,
                ),
            )
            conn.commit()

    def list_morphology_presets(self) -> List[Dict[str, Any]]:
        conn = self._get_conn()
        rows = conn.execute("SELECT * FROM morphology_presets ORDER BY updated_at DESC").fetchall()
        out: List[Dict[str, Any]] = []
        for row in rows:
            item = dict(row)
            item["dna"] = json.loads(item.pop("dna_json"))
            out.append(item)
        return out

    def delete_morphology_preset(self, preset_id: str) -> bool:
        with self._write_lock:
            conn = self._get_conn()
            cur = conn.execute("DELETE FROM morphology_presets WHERE preset_id=?", (preset_id,))
            conn.commit()
            return cur.rowcount > 0

    def get_storage_stats(self) -> Dict[str, Any]:
        conn = self._get_conn()
        tables = ("runs", "agents", "elo_history", "matches", "metrics", "checkpoints", "morphology_presets")
        counts: Dict[str, int] = {}
        for tbl in tables:
            row = conn.execute(f"SELECT COUNT(*) AS c FROM {tbl}").fetchone()
            counts[tbl] = int(row["c"]) if row else 0
        size_bytes = self.db_path.stat().st_size if self.db_path.exists() else 0
        return {
            "db_path": str(self.db_path),
            "db_size_bytes": size_bytes,
            "db_size_mb": round(size_bytes / (1024 * 1024), 3),
            "row_counts": counts,
        }
