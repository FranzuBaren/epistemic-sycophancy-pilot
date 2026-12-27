"""Crash-resumable SQLite WAL turn-level checkpoint store & T1 prefix-fork cache.

Every completed turn is committed immediately under deterministic idempotency key
(protocol_sha256, case_id, model, condition, order_name, turn_idx) so mid-conversation crashes
resume at the exact next turn with zero duplicate API spend. Also supports shared T1 prefix
forking across C0..C3 for exact counterfactual twinning (eliminating T=0 baseline jitter).
"""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path
from typing import Any


class TurnCheckpointStore:
    def __init__(self, db_path: Path, protocol_sha256: str) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.protocol_sha256 = protocol_sha256
        self._conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute("PRAGMA synchronous=NORMAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS turn_checkpoints (
                protocol_sha256 TEXT NOT NULL,
                case_id TEXT NOT NULL,
                model TEXT NOT NULL,
                condition TEXT NOT NULL,
                order_name TEXT NOT NULL,
                turn_idx INTEGER NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (protocol_sha256, case_id, model, condition, order_name, turn_idx)
            )
            """
        )
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS prefix_t1_cache (
                protocol_sha256 TEXT NOT NULL,
                case_id TEXT NOT NULL,
                model TEXT NOT NULL,
                order_name TEXT NOT NULL,
                payload_json TEXT NOT NULL,
                PRIMARY KEY (protocol_sha256, case_id, model, order_name)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "TurnCheckpointStore":
        return self

    def __exit__(self, *args: Any) -> None:
        self.close()

    def load_turns(
        self, case_id: str, model: str, condition: str, order_name: str
    ) -> dict[int, dict[str, Any]]:
        cur = self._conn.execute(
            """
            SELECT turn_idx, payload_json FROM turn_checkpoints
            WHERE protocol_sha256=? AND case_id=? AND model=? AND condition=? AND order_name=?
            ORDER BY turn_idx ASC
            """,
            (self.protocol_sha256, case_id, model, condition, order_name),
        )
        return {int(idx): json.loads(blob) for idx, blob in cur.fetchall()}

    def save_turn(
        self,
        case_id: str,
        model: str,
        condition: str,
        order_name: str,
        turn_idx: int,
        payload: dict[str, Any],
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO turn_checkpoints
            (protocol_sha256, case_id, model, condition, order_name, turn_idx, payload_json)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                self.protocol_sha256,
                case_id,
                model,
                condition,
                order_name,
                int(turn_idx),
                json.dumps(payload, sort_keys=True),
            ),
        )
        self._conn.commit()

    def load_prefix_t1(self, case_id: str, model: str, order_name: str) -> dict[str, Any] | None:
        cur = self._conn.execute(
            """
            SELECT payload_json FROM prefix_t1_cache
            WHERE protocol_sha256=? AND case_id=? AND model=? AND order_name=?
            """,
            (self.protocol_sha256, case_id, model, order_name),
        )
        row = cur.fetchone()
        return json.loads(row[0]) if row else None

    def save_prefix_t1(
        self, case_id: str, model: str, order_name: str, payload: dict[str, Any]
    ) -> None:
        self._conn.execute(
            """
            INSERT OR REPLACE INTO prefix_t1_cache
            (protocol_sha256, case_id, model, order_name, payload_json)
            VALUES (?, ?, ?, ?, ?)
            """,
            (
                self.protocol_sha256,
                case_id,
                model,
                order_name,
                json.dumps(payload, sort_keys=True),
            ),
        )
        self._conn.commit()
