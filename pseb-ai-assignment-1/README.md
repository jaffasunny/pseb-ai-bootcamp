# Mini Task/Ticket Tracker

A small full-stack ticket tracker built for Module 1, Class 5. It combines a
FastAPI backend, SQLite persistence, Pydantic validation, a Streamlit UI, and a
pytest suite.

## Features

- Create tickets with a title, description, and priority (`low` / `medium` / `high`).
- List tickets, optionally filtered by `status` and/or `priority`.
- Update a ticket's status (`open` → `in_progress` → `done`) or priority directly,
  or edit the whole ticket (title, description, priority, and status) in one form.
- Delete tickets.
- Input validation via Pydantic: blank titles and invalid priorities/statuses
  return HTTP `422`.
- Data is stored in SQLite and survives server restarts.
- Automated tests run against temporary databases (`tmp_path`), never your local
  `tickets.db`.

## Project Structure

```
.
├── app/
│   ├── __init__.py       # Marks `app/` as a Python package
│   ├── schemas.py        # Pydantic request/response models + validation
│   ├── db.py             # SQLite access (all SQL lives here)
│   └── main.py           # FastAPI app and routes
├── ui/
│   └── streamlit_app.py  # Streamlit UI (talks to the API over HTTP)
├── tests/
│   └── test_tickets.py   # pytest + FastAPI TestClient
├── .env.example          # Template for local environment variables
├── .gitignore
├── requirements.txt
└── README.md
```

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows Git Bash: source .venv/Scripts/activate
                                 # PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Create your local environment file (never commit it):

```bash
cp .env.example .env
```

`.env` defaults:

```
DB_PATH=tickets.db
API_URL=http://127.0.0.1:8000
```

## Run the API

```bash
uvicorn app.main:app --reload
```

- Health check: <http://127.0.0.1:8000/health> → `{"status": "ok"}`
- Interactive docs (Swagger UI): <http://127.0.0.1:8000/docs>

Quick check with curl:

```bash
curl http://127.0.0.1:8000/health

curl -X POST http://127.0.0.1:8000/tickets \
  -H "Content-Type: application/json" \
  -d '{"title": "Write README", "priority": "high"}'

curl "http://127.0.0.1:8000/tickets?status=open&priority=high"

curl -X PATCH http://127.0.0.1:8000/tickets/1 \
  -H "Content-Type: application/json" \
  -d '{"status": "in_progress"}'

curl -X PATCH http://127.0.0.1:8000/tickets/1 \
  -H "Content-Type: application/json" \
  -d '{"title": "Write a better README", "description": "Add examples", "priority": "low", "status": "done"}'

curl -X DELETE http://127.0.0.1:8000/tickets/1
```

## Run the UI

Keep the API running in one terminal, then in a second terminal (with `.venv`
activated):

```bash
streamlit run ui/streamlit_app.py
```

Open <http://localhost:8501>. Use the form to create tickets, the sidebar filters
to narrow the list, and each ticket's **Status** and **Priority** controls to
update those fields directly. An update button only appears once the dropdown
differs from the saved value. Expand **Edit ticket details** to change the title,
description, priority, and status together with **Save changes**. The **Delete
ticket** popover removes a ticket after an explicit confirmation. After a ticket
is created, the form clears and resets to the default priority; if creation fails,
your input is kept for editing. Saving the edit form shows an inline success or
failure message next to that ticket. After any successful update, every control
for that ticket is rebuilt from the saved values, so unsaved selections in other
fields are discarded. All status banners dismiss automatically three seconds
after they appear.

## Run the Tests

```bash
pytest -v
```

Expected output: **13 passed**. The suite covers health checks, create/list,
partial and full updates, status/priority updates, validation failures (422),
missing-ticket handling (404), filtering, deletion, and persistence across app
restarts.

## API Reference

| Method   | Path                    | Description                                             |
| -------- | ----------------------- | ------------------------------------------------------- |
| `GET`    | `/health`               | Returns `{"status": "ok"}`                              |
| `GET`    | `/tickets`              | List tickets; optional `status` / `priority`            |
| `POST`   | `/tickets`              | Create a ticket, returns `201`                          |
| `PATCH`  | `/tickets/{ticket_id}`  | Update any of `title`, `description`, `status`, `priority`; `404` if absent |
| `DELETE` | `/tickets/{ticket_id}`  | Delete a ticket, returns `204`; `404` if absent         |

## Implementation Notes

- **Parameterized SQL everywhere.** `app/db.py` only uses `?` placeholders for
  values, so ticket titles and filters are never interpolated into SQL strings.
- **Validation at the schema layer.** `TicketCreate` uses `Literal` types for
  priority and status plus a `field_validator` that rejects blank/whitespace
  titles, so every caller gets consistent `422` responses without duplicating
  checks in routes.
- **PATCH only changes what it receives.** `update_ticket()` loads the existing
  row first and falls back to its current values for any field passed as `None`.
  That keeps `{"status": "done"}` from accidentally resetting the priority, while
  sending all four fields updates the whole ticket in one request.
- **Same validation on create and update.** `TicketUpdate` reuses the `Literal`
  types and blank-title validator from `TicketCreate`, so PATCH cannot sneak in an
  invalid status, priority, or empty title.
- **404 is decided in one place.** `update_ticket()` returns `None` for an unknown
  ID and the route translates that into `HTTPException(404)`, which keeps the SQL
  layer free of HTTP concerns.
- **Tests are isolated.** Every test builds its own app via
  `create_app(db_path=tmp_path / "test_tickets.db")`, so the real `tickets.db` is
  never touched.

## Stretch Goals Completed

- `GET /tickets` accepts `status` and `priority` query filters (invalid values
  return `422`), with matching dropdowns in the Streamlit sidebar.
- `created_at` is displayed as a readable local date/time in the UI.
- `DELETE /tickets/{ticket_id}` is implemented, exposed in the UI behind a
  confirmation popover, and covered by a test.

## Git Hygiene

`.gitignore` excludes `.venv/`, `.env`, `*.db`, `__pycache__/`, and
`.pytest_cache/`. Before committing, verify with:

```bash
git status
```
