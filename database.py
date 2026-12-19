import os
import sqlite3
import threading
from datetime import datetime

DEFAULT_DB_PATH = os.getenv("MATHBOT_DB", "mathbot.db")


class HistoryDB:
    """Хранилище истории решений в SQLite.

    Таблица history:
        id          — первичный ключ;
        user_id     — идентификатор пользователя ВКонтакте;
        source      — способ ввода: 'photo' (распознано с фото) или 'text';
        input_text  — формула в LaTeX (распознанная или введённая);
        task_type   — тип задачи (limit, integral, ..., simplify);
        answer      — краткий ответ в LaTeX;
        created_at  — дата и время решения.
    """

    def __init__(self, db_path: str = None):
        self.db_path = db_path or DEFAULT_DB_PATH
        self._lock = threading.Lock()
        self._init_db()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path, timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS history (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id INTEGER NOT NULL,
                    source TEXT NOT NULL,
                    input_text TEXT NOT NULL,
                    task_type TEXT NOT NULL,
                    answer TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                "CREATE INDEX IF NOT EXISTS idx_history_user "
                "ON history (user_id, id DESC)"
            )

    def add_record(
        self,
        user_id: int,
        source: str,
        input_text: str,
        task_type: str,
        answer: str,
    ) -> None:
        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with self._lock, self._connect() as conn:
            conn.execute(
                "INSERT INTO history "
                "(user_id, source, input_text, task_type, answer, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?)",
                (user_id, source, input_text, task_type, answer, created_at),
            )

    def get_history(self, user_id: int, limit: int = 10) -> list:
        with self._lock, self._connect() as conn:
            rows = conn.execute(
                "SELECT source, input_text, task_type, answer, created_at "
                "FROM history WHERE user_id = ? ORDER BY id DESC LIMIT ?",
                (user_id, limit),
            ).fetchall()
        return [dict(row) for row in rows]

    def get_stats(self, user_id: int) -> dict:
        with self._lock, self._connect() as conn:
            total = conn.execute(
                "SELECT COUNT(*) FROM history WHERE user_id = ?", (user_id,)
            ).fetchone()[0]
            by_type = conn.execute(
                "SELECT task_type, COUNT(*) AS cnt FROM history "
                "WHERE user_id = ? GROUP BY task_type ORDER BY cnt DESC",
                (user_id,),
            ).fetchall()
            first_last = conn.execute(
                "SELECT MIN(created_at), MAX(created_at) FROM history "
                "WHERE user_id = ?",
                (user_id,),
            ).fetchone()
        return {
            "total": total,
            "by_type": {row["task_type"]: row["cnt"] for row in by_type},
            "first_at": first_last[0],
            "last_at": first_last[1],
        }

    def clear_history(self, user_id: int) -> int:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "DELETE FROM history WHERE user_id = ?", (user_id,)
            )
            return cur.rowcount
