"""SQLite persistence layer for the Mini Ticket Tracker starter repo.

All SQL queries live in this file so `app/main.py` (FastAPI) and `ui/streamlit_app.py`
(Streamlit) stay clean and never write raw SQL directly.
"""

import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def _connect(db_path: Path) -> sqlite3.Connection:
    """Open a connection to the SQLite `.db` file (creates it if it does not exist yet)."""
    conn = sqlite3.connect(db_path)
    # `sqlite3.Row` lets us read columns by name (`row["title"]`) and convert rows with `dict(row)`.
    conn.row_factory = sqlite3.Row
    return conn


def init_db(db_path: Path) -> None:
    """Create the `tickets` table if it does not exist."""
    db_path.parent.mkdir(parents=True, exist_ok=True)
    with _connect(db_path) as conn:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS tickets (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                title TEXT NOT NULL,
                description TEXT NOT NULL DEFAULT '',
                priority TEXT NOT NULL DEFAULT 'medium',
                status TEXT NOT NULL DEFAULT 'open',
                created_at TEXT NOT NULL
            )
            """
        )
        conn.commit()


def create_ticket(
    db_path: Path,
    title: str,
    description: str = "",
    priority: str = "medium",
) -> dict[str, Any]:
    """Insert a ticket using parameterized `?` SQL and return the created row."""
    created_at = datetime.now(UTC).isoformat()
    with _connect(db_path) as conn:
        # `cursor` is the handle returned by `conn.execute(...)` that tracks the SQL statement.
        cursor = conn.execute(
            """
            INSERT INTO tickets (title, description, priority, status, created_at)
            VALUES (?, ?, ?, 'open', ?)
            """,
            (title.strip(), description.strip(), priority, created_at),
        )
        conn.commit()
        # `cursor.lastrowid` holds the auto-incremented `id` SQLite just assigned.
        ticket_id = cursor.lastrowid
        # `(ticket_id,)` has a trailing comma to make a 1-item tuple.
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return dict(row)


def list_tickets(
    db_path: Path,
    status: str | None = None,
    priority: str | None = None,
) -> list[dict[str, Any]]:
    """Return tickets ordered newest first, optionally filtered by status/priority.

    The WHERE clause is assembled from fixed strings and every value is passed as a
    bound parameter, so user input is never interpolated into the SQL itself.
    """
    clauses: list[str] = []
    params: list[str] = []
    if status is not None:
        clauses.append("status = ?")
        params.append(status)
    if priority is not None:
        clauses.append("priority = ?")
        params.append(priority)

    where = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    with _connect(db_path) as conn:
        # `.fetchall()` reads all matching rows from the cursor into a list.
        rows = conn.execute(
            f"SELECT * FROM tickets{where} ORDER BY id DESC", params
        ).fetchall()
    return [dict(row) for row in rows]


def get_ticket(db_path: Path, ticket_id: int) -> dict[str, Any] | None:
    """Return a single ticket by ID, or None if not found."""
    with _connect(db_path) as conn:
        # `.fetchone()` returns one sqlite3.Row, or None if no row matched.
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return dict(row) if row is not None else None


def update_ticket(
    db_path: Path,
    ticket_id: int,
    title: str | None = None,
    description: str | None = None,
    status: str | None = None,
    priority: str | None = None,
) -> dict[str, Any] | None:
    """Update any fields of a ticket in SQLite.

    Fields passed as ``None`` keep their current value, which lets callers PATCH a
    single field or the whole ticket. Returns the updated row as a dict, or
    ``None`` when the ticket ID does not exist.
    """
    existing = get_ticket(db_path, ticket_id)
    if existing is None:
        return None

    new_title = title if title is not None else existing["title"]
    new_description = description if description is not None else existing["description"]
    new_status = status if status is not None else existing["status"]
    new_priority = priority if priority is not None else existing["priority"]

    with _connect(db_path) as conn:
        conn.execute(
            """
            UPDATE tickets
            SET title = ?, description = ?, status = ?, priority = ?
            WHERE id = ?
            """,
            (new_title, new_description, new_status, new_priority, ticket_id),
        )
        conn.commit()
        row = conn.execute("SELECT * FROM tickets WHERE id = ?", (ticket_id,)).fetchone()
    return dict(row) if row is not None else None


def delete_ticket(db_path: Path, ticket_id: int) -> bool:
    """Delete a ticket by ID. Returns True when a row was removed, False otherwise."""
    with _connect(db_path) as conn:
        cursor = conn.execute("DELETE FROM tickets WHERE id = ?", (ticket_id,))
        conn.commit()
        return cursor.rowcount > 0

