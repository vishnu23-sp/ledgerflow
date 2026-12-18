"""Store completed LangGraph turns as compact, owner-scoped SQLite checkpoints."""

from contextlib import closing, contextmanager
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import sqlite3
from uuid import UUID, uuid4

from ledgerflow.agents.contracts import Contract
from ledgerflow.agents.intent import ProposedCall


@dataclass(frozen=True)
class Session:
    owner_id: UUID
    conversation_id: UUID

    def key(self) -> tuple[str, str]:
        return str(self.conversation_id), sha256(self.owner_id.bytes).hexdigest()


class ConversationAccessError(ValueError):
    """The session is unavailable or its checkpoint changed during the turn."""


class Checkpoint(Contract):
    workbook_id: str | None
    intent: str
    status: str
    calls: tuple[ProposedCall, ...] = ()
    partial_selection: bool = False
    request_id: str | None = None
    export_calls: tuple[ProposedCall, ...] = ()


class ConversationStore:
    def __init__(self, path: Path, *, history_limit: int = 12):
        if not 1 <= history_limit <= 100:
            raise ValueError("Conversation history must retain between one and 100 turns.")
        self.path = path
        self.history_limit = history_limit
        with self._connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS conversation (
                    id TEXT PRIMARY KEY, owner_hash TEXT NOT NULL, revision INTEGER NOT NULL DEFAULT 0
                );
                CREATE TABLE IF NOT EXISTS conversation_turn (
                    conversation_id TEXT NOT NULL REFERENCES conversation(id),
                    revision INTEGER NOT NULL,
                    checkpoint TEXT NOT NULL,
                    PRIMARY KEY (conversation_id, revision)
                );
            """)

    @contextmanager
    def _connection(self):
        with closing(sqlite3.connect(self.path, timeout=5)) as db, db:
            db.execute("PRAGMA foreign_keys = ON")
            yield db

    def create(self, owner_id: UUID | None = None) -> Session:
        with self._connection() as db:
            return self._create(db, owner_id)

    @staticmethod
    def _create(db: sqlite3.Connection, owner_id: UUID | None = None) -> Session:
        session = Session(owner_id or uuid4(), uuid4())
        db.execute("INSERT INTO conversation (id, owner_hash) VALUES (?, ?)", session.key())
        return session

    def latest(self, session: Session) -> tuple[int, Checkpoint | None]:
        with self._connection() as db:
            row = db.execute("""
                SELECT c.revision, t.checkpoint FROM conversation c LEFT JOIN conversation_turn t
                ON (c.id, c.revision) = (t.conversation_id, t.revision)
                WHERE c.id = ? AND c.owner_hash = ?
            """, session.key()).fetchone()
        if row is None:
            raise ConversationAccessError("Conversation is unavailable.")
        return row[0], Checkpoint.model_validate_json(row[1]) if row[1] is not None else None

    def previous(self, session: Session, revision: int) -> Checkpoint | None:
        with self._connection() as db:
            row = db.execute("""
                SELECT t.checkpoint FROM conversation c JOIN conversation_turn t ON t.conversation_id = c.id
                WHERE c.id = ? AND c.owner_hash = ? AND c.revision = ? AND t.revision = c.revision - 1
            """, (*session.key(), revision)).fetchone()
        return Checkpoint.model_validate_json(row[0]) if row else None

    def history(self, session: Session) -> tuple[Checkpoint, ...]:
        with self._connection() as db:
            db.execute("BEGIN")
            owned = db.execute("SELECT 1 FROM conversation WHERE id = ? AND owner_hash = ?", session.key()).fetchone()
            if not owned:
                raise ConversationAccessError("Conversation is unavailable.")
            rows = db.execute("""
                SELECT checkpoint FROM conversation_turn t JOIN conversation c ON c.id = t.conversation_id
                WHERE c.id = ? AND c.owner_hash = ? ORDER BY t.revision DESC LIMIT ?
            """, (*session.key(), self.history_limit)).fetchall()
        return tuple(Checkpoint.model_validate_json(row[0]) for row in reversed(rows))

    def append(self, session: Session, revision: int, checkpoint: Checkpoint) -> None:
        with self._connection() as db:
            updated = db.execute("""
                UPDATE conversation SET revision = revision + 1 WHERE id = ? AND owner_hash = ? AND revision = ?
            """, (*session.key(), revision))
            if updated.rowcount != 1:
                raise ConversationAccessError("Conversation is unavailable or changed during this turn.")
            db.execute("INSERT INTO conversation_turn VALUES (?, ?, ?)",
                       (str(session.conversation_id), revision + 1, checkpoint.model_dump_json()))
            db.execute("DELETE FROM conversation_turn WHERE conversation_id = ? AND revision <= ?",
                       (str(session.conversation_id), revision + 1 - self.history_limit))

    def reset(self, session: Session) -> None:
        with self._connection() as db:
            self._reset(db, session)

    @staticmethod
    def _reset(db: sqlite3.Connection, session: Session) -> None:
        updated = db.execute("""
            UPDATE conversation SET revision = revision + 1 WHERE id = ? AND owner_hash = ?
        """, session.key())
        if updated.rowcount != 1:
            raise ConversationAccessError("Conversation is unavailable.")
        db.execute("DELETE FROM conversation_turn WHERE conversation_id = ?", (str(session.conversation_id),))
