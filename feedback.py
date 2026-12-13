"""👍/👎 feedback on answers.

Stored locally in its own SQLite file (``FEEDBACK_DB_PATH``, default data/feedback.db; it
never touches auth.db or chatbot.db) and, when LangSmith tracing is on, attached to the
answer's trace as feedback ``user_thumbs`` so bad answers can be filtered in LangSmith and
turned into eval cases (``python run_evals.py --export-feedback``).

Question / answer / comment text is redacted before it is stored or sent.
"""

from __future__ import annotations

import logging
import os
from pathlib import Path
import sqlite3
import threading
import time
from typing import Any, Optional

from guardrails import redact_sensitive

logger = logging.getLogger(__name__)

FEEDBACK_KEY = "user_thumbs"


def _clean(text: Optional[str], limit: int) -> str:
    return redact_sensitive((text or "").strip())[0][:limit]


class FeedbackStore:
    def __init__(self, path: Optional[str] = None) -> None:
        self.path = path or os.getenv("FEEDBACK_DB_PATH", "data/feedback.db")
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._memory = sqlite3.connect(":memory:", check_same_thread=False) if self.path == ":memory:" else None
        with self._connect() as conn:
            conn.execute("""CREATE TABLE IF NOT EXISTS feedback (
                thread_id TEXT NOT NULL, message_id TEXT NOT NULL, user_id TEXT, run_id TEXT,
                score INTEGER, comment TEXT, question TEXT, answer TEXT, model TEXT,
                created_at REAL NOT NULL, updated_at REAL NOT NULL,
                PRIMARY KEY (thread_id, message_id))""")

    def _connect(self) -> sqlite3.Connection:
        if self._memory is not None:
            return self._memory
        conn = sqlite3.connect(self.path, timeout=10)
        conn.execute("PRAGMA busy_timeout=10000")
        return conn

    def _run(self, sql: str, params: tuple = ()) -> list[tuple]:
        with self._lock:
            conn = self._connect()
            try:
                with conn:
                    return conn.execute(sql, params).fetchall()
            finally:
                if conn is not self._memory:
                    conn.close()

    def record_turn(self, thread_id: str, message_id: str, *, run_id: Optional[str], user_id: Optional[str],
                    question: str, answer: str, model: str = "") -> None:
        """Remember which trace produced an answer (score stays empty until the user rates it)."""
        now = time.time()
        self._run("""INSERT INTO feedback (thread_id, message_id, user_id, run_id, question, answer, model,
                     created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                     ON CONFLICT(thread_id, message_id) DO UPDATE SET run_id = excluded.run_id,
                     updated_at = excluded.updated_at""",
                  (thread_id, message_id, user_id, run_id, _clean(question, 2000), _clean(answer, 4000),
                   model[:80], now, now))

    def rate(self, thread_id: str, message_id: str, score: int, *, user_id: Optional[str] = None,
             comment: Optional[str] = None, question: str = "", answer: str = "", model: str = "") -> dict[str, Any]:
        if score not in (0, 1):
            raise ValueError("score must be 0 or 1")
        now = time.time()
        self._run("""INSERT INTO feedback (thread_id, message_id, user_id, score, comment, question, answer, model,
                     created_at, updated_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                     ON CONFLICT(thread_id, message_id) DO UPDATE SET score = excluded.score,
                     comment = COALESCE(excluded.comment, feedback.comment), updated_at = excluded.updated_at,
                     question = CASE WHEN feedback.question IS NULL OR feedback.question = ''
                                THEN excluded.question ELSE feedback.question END,
                     answer = CASE WHEN feedback.answer IS NULL OR feedback.answer = ''
                              THEN excluded.answer ELSE feedback.answer END""",
                  (thread_id, message_id, user_id, score, _clean(comment, 1000) if comment else None,
                   _clean(question, 2000), _clean(answer, 4000), model[:80], now, now))
        return self.get(thread_id, message_id) or {}

    def get(self, thread_id: str, message_id: str) -> Optional[dict[str, Any]]:
        rows = self._run("SELECT run_id, score, comment FROM feedback WHERE thread_id = ? AND message_id = ?",
                         (thread_id, message_id))
        if not rows:
            return None
        run_id, score, comment = rows[0]
        return {"run_id": run_id, "score": score, "comment": comment}

    def negatives(self, limit: int = 100) -> list[dict[str, Any]]:
        rows = self._run("""SELECT question, answer, comment, model, updated_at FROM feedback
                            WHERE score = 0 AND question != '' ORDER BY updated_at DESC LIMIT ?""", (limit,))
        return [dict(zip(("question", "answer", "comment", "model", "updated_at"), row)) for row in rows]

    def stats(self) -> dict[str, int]:
        rows = self._run("SELECT score, COUNT(*) FROM feedback WHERE score IS NOT NULL GROUP BY score")
        counts = {score: count for score, count in rows}
        return {"up": counts.get(1, 0), "down": counts.get(0, 0)}


def send_to_langsmith(run_id: Optional[str], score: int, comment: Optional[str] = None,
                      client_factory: Any = None) -> None:
    """Attach the rating to the answer's LangSmith trace, in the background. Never raises."""
    if not run_id:
        return
    if client_factory is None:
        tracing = os.getenv("LANGSMITH_TRACING", os.getenv("LANGCHAIN_TRACING_V2", "")).strip().lower()
        if tracing not in {"1", "true", "yes", "on"} or not (os.getenv("LANGSMITH_API_KEY") or os.getenv("LANGCHAIN_API_KEY")):
            return

        def client_factory() -> Any:
            from langsmith import Client
            return Client()

    def send() -> None:
        try:
            client_factory().create_feedback(run_id, key=FEEDBACK_KEY, score=float(score),
                                             comment=_clean(comment, 1000) if comment else None)
        except Exception as error:  # noqa: BLE001 - feedback must never break the app
            logger.warning("langsmith_feedback_failed error_type=%s", type(error).__name__)

    threading.Thread(target=send, name="langsmith-feedback", daemon=True).start()
