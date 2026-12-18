"""Private Telegram identity bindings and update claims in the existing SQLite store."""

from pathlib import Path
from dataclasses import dataclass
from time import time
from typing import Literal
from uuid import UUID

from ledgerflow.agents.memory import ConversationAccessError, ConversationStore, Session


RequestStage = Literal["received", "planning", "executing", "verifying", "rendering", "delivering",
                       "clarification_required", "completed", "failed", "cancelled"]
ACTIVE_STAGES = {"received", "planning", "executing", "verifying", "rendering", "delivering"}


@dataclass(frozen=True)
class RequestState:
    identifier: str
    stage: RequestStage


class TelegramSessions(ConversationStore):
    def __init__(self, path: Path, *, history_limit: int = 12):
        super().__init__(path, history_limit=history_limit)
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS telegram_session (
                    bot_id INTEGER NOT NULL, user_id INTEGER NOT NULL, owner_id TEXT NOT NULL,
                    conversation_id TEXT NOT NULL REFERENCES conversation(id),
                    PRIMARY KEY (bot_id, user_id)
                );
                CREATE TABLE IF NOT EXISTS telegram_update (
                    bot_id INTEGER NOT NULL, update_id INTEGER NOT NULL, seen_at INTEGER NOT NULL,
                    PRIMARY KEY (bot_id, update_id)
                );
                CREATE INDEX IF NOT EXISTS telegram_update_seen ON telegram_update (seen_at);
                CREATE TABLE IF NOT EXISTS telegram_request (
                    position INTEGER PRIMARY KEY, id TEXT NOT NULL UNIQUE,
                    conversation_id TEXT NOT NULL REFERENCES conversation(id),
                    stage TEXT NOT NULL, clarification TEXT, topic TEXT
                );
                CREATE INDEX IF NOT EXISTS telegram_request_scope ON telegram_request(conversation_id, position);
            """)
            columns = {row[1] for row in db.execute("PRAGMA table_info(telegram_request)")}
            if "clarification" not in columns:
                db.execute("ALTER TABLE telegram_request ADD COLUMN clarification TEXT")
            if "topic" not in columns:
                db.execute("ALTER TABLE telegram_request ADD COLUMN topic TEXT")

    def begin_request(self, session: Session, identifier: str) -> None:
        with self._connection() as db:
            new = db.execute("""
                INSERT INTO telegram_request (id, conversation_id, stage)
                SELECT ?, c.id, 'received' FROM conversation c WHERE c.id = ? AND c.owner_hash = ?
            """, (identifier, *session.key()))
            if new.rowcount != 1:
                raise ConversationAccessError("Conversation is unavailable.")
            db.execute("""
                DELETE FROM telegram_request WHERE conversation_id = ? AND position NOT IN (
                    SELECT position FROM telegram_request WHERE conversation_id = ? ORDER BY position DESC LIMIT ?
                )
            """, (session.key()[0], session.key()[0], max(5, self.history_limit)))

    def stage_request(self, session: Session, identifier: str, stage: RequestStage) -> None:
        with self._connection() as db:
            db.execute("""
                UPDATE telegram_request SET stage = ? WHERE id = ? AND stage NOT IN
                ('completed', 'failed', 'cancelled', 'clarification_required') AND conversation_id IN (
                    SELECT id FROM conversation WHERE id = ? AND owner_hash = ?
                )
            """, (stage, identifier, *session.key()))

    def remember_clarification(self, session: Session, identifier: str, reason: str, topic: str) -> None:
        if reason not in {"dates", "date_basis", "platform"} or len(topic) > 512:
            return
        with self._connection() as db:
            db.execute("""
                UPDATE telegram_request SET clarification = ?, topic = ? WHERE id = ? AND conversation_id IN (
                    SELECT id FROM conversation WHERE id = ? AND owner_hash = ?)
            """, (reason, topic, identifier, *session.key()))

    def complete_retry(self, session: Session, identifier: str) -> None:
        """Complete only the authorized request whose verified document was retried."""
        with self._connection() as db:
            db.execute("""UPDATE telegram_request SET stage = 'completed' WHERE id = ? AND stage = 'failed'
                          AND conversation_id IN (SELECT id FROM conversation WHERE id = ? AND owner_hash = ?)""",
                       (identifier, *session.key()))

    def preceding_clarification(self, session: Session, identifier: str) -> tuple[str, str] | None:
        with self._connection() as db:
            latest = db.execute("""
                SELECT earlier.stage, earlier.clarification, earlier.topic FROM telegram_request earlier
                JOIN telegram_request current ON current.conversation_id = earlier.conversation_id
                JOIN conversation c ON c.id = current.conversation_id
                WHERE current.id = ? AND c.id = ? AND c.owner_hash = ? AND earlier.position < current.position
                ORDER BY earlier.position DESC LIMIT 1
            """, (identifier, *session.key())).fetchone()
        if latest and latest[0] == "clarification_required" and latest[1] and latest[2]:
            return latest[1], latest[2]
        return None

    def drop_candidate(self, session: Session, identifier: str) -> None:
        """An authorized voice message proved to be a read-only export or citation request."""
        with self._connection() as db:
            db.execute("""DELETE FROM telegram_request WHERE id = ? AND stage = 'received' AND conversation_id IN (
                SELECT id FROM conversation WHERE id = ? AND owner_hash = ?)""", (identifier, *session.key()))

    def latest_request(self, session: Session) -> RequestState | None:
        with self._connection() as db:
            found = db.execute("""
                SELECT r.id, r.stage FROM telegram_request r JOIN conversation c ON c.id = r.conversation_id
                WHERE c.id = ? AND c.owner_hash = ? ORDER BY r.position DESC LIMIT 1
            """, session.key()).fetchone()
        return RequestState(*found) if found else None

    def reset(self, session: Session, queued: tuple[str, ...] = ()) -> None:
        with self._connection() as db:
            self._reset(db, session)
            if queued:
                parameters = ", ".join("?" for _ in queued)
                db.execute(f"DELETE FROM telegram_request WHERE conversation_id = ? AND id NOT IN ({parameters})",
                           (session.key()[0], *queued))
            else:
                db.execute("DELETE FROM telegram_request WHERE conversation_id = ?", (session.key()[0],))

    def for_user(self, bot_id: int, user_id: int) -> Session:
        with self._connection() as db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute("""
                SELECT owner_id, conversation_id FROM telegram_session WHERE bot_id = ? AND user_id = ?
            """, (bot_id, user_id)).fetchone()
            if row:
                return Session(UUID(row[0]), UUID(row[1]))
            session = self._create(db)
            db.execute("INSERT INTO telegram_session VALUES (?, ?, ?, ?)",
                       (bot_id, user_id, str(session.owner_id), str(session.conversation_id)))
            return session

    def claim(self, bot_id: int, update_id: int) -> bool:
        now = int(time())
        with self._connection() as db:
            db.execute("DELETE FROM telegram_update WHERE seen_at < ?", (now - 172_800,))
            row = db.execute("INSERT OR IGNORE INTO telegram_update VALUES (?, ?, ?)", (bot_id, update_id, now))
            return row.rowcount == 1
