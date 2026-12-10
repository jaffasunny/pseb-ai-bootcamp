"""Pytest suite for the Mini Ticket Tracker.

Uses pytest's built-in `tmp_path` fixture so every test runs against its own
brand-new temporary SQLite file and never touches your real `tickets.db`.
"""

import sys
from pathlib import Path

from fastapi.testclient import TestClient

# Add the project root to `sys.path` so `from app.main import create_app` works.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.main import create_app


def _make_client(tmp_path: Path) -> TestClient:
    """Create a TestClient backed by a fresh temporary SQLite file."""
    app = create_app(db_path=tmp_path / "test_tickets.db")
    return TestClient(app)


def test_health(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json() == {"status": "ok"}


def test_create_and_list_ticket(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    create_resp = client.post(
        "/tickets",
        json={"title": "Finish Class 5 starter", "description": "Implement PATCH", "priority": "high"},
    )
    assert create_resp.status_code == 201
    created = create_resp.json()
    assert created["title"] == "Finish Class 5 starter"
    assert created["status"] == "open"

    list_resp = client.get("/tickets")
    assert list_resp.status_code == 200
    items = list_resp.json()
    assert len(items) == 1
    assert items[0]["id"] == created["id"]


def test_update_ticket_status(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post("/tickets", json={"title": "Update me"}).json()

    resp = client.patch(f"/tickets/{created['id']}", json={"status": "done"})
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["status"] == "done"
    # The fields that were not part of the PATCH must be preserved.
    assert updated["title"] == created["title"]
    assert updated["priority"] == created["priority"]


def test_update_ticket_priority_only_keeps_status(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post("/tickets", json={"title": "Priority only", "priority": "low"}).json()

    resp = client.patch(f"/tickets/{created['id']}", json={"priority": "high"})
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["priority"] == "high"
    assert updated["status"] == "open"


def test_update_whole_ticket(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post(
        "/tickets",
        json={"title": "Original", "description": "Old text", "priority": "medium"},
    ).json()

    resp = client.patch(
        f"/tickets/{created['id']}",
        json={
            "title": "Renamed ticket",
            "description": "New text",
            "status": "in_progress",
            "priority": "high",
        },
    )
    assert resp.status_code == 200
    updated = resp.json()
    assert updated["title"] == "Renamed ticket"
    assert updated["description"] == "New text"
    assert updated["status"] == "in_progress"
    assert updated["priority"] == "high"

    # The full update is persisted, not just reflected in the response.
    listed = client.get("/tickets").json()[0]
    assert listed["title"] == "Renamed ticket"
    assert listed["description"] == "New text"
    assert listed["status"] == "in_progress"
    assert listed["priority"] == "high"


def test_update_ticket_blank_title(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post("/tickets", json={"title": "Keep my title"}).json()

    resp = client.patch(f"/tickets/{created['id']}", json={"title": "   "})
    assert resp.status_code == 422
    assert client.get("/tickets").json()[0]["title"] == "Keep my title"


def test_create_ticket_invalid_priority(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.post("/tickets", json={"title": "Bad priority", "priority": "critical"})
    assert resp.status_code == 422


def test_create_ticket_blank_title(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    for blank_title in ("", "   "):
        resp = client.post("/tickets", json={"title": blank_title})
        assert resp.status_code == 422


def test_update_ticket_invalid_status(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post("/tickets", json={"title": "Bad status"}).json()

    resp = client.patch(f"/tickets/{created['id']}", json={"status": "archived"})
    assert resp.status_code == 422


def test_update_missing_ticket_returns_404(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    resp = client.patch("/tickets/9999", json={"status": "done"})
    assert resp.status_code == 404
    assert resp.json()["detail"] == "Ticket not found"


def test_filter_tickets_by_status_and_priority(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    first = client.post("/tickets", json={"title": "High open", "priority": "high"}).json()
    client.post("/tickets", json={"title": "Low open", "priority": "low"})
    client.patch(f"/tickets/{first['id']}", json={"status": "done"})

    done = client.get("/tickets", params={"status": "done"}).json()
    assert [ticket["id"] for ticket in done] == [first["id"]]

    high_open = client.get("/tickets", params={"status": "open", "priority": "high"}).json()
    assert high_open == []

    invalid = client.get("/tickets", params={"status": "archived"})
    assert invalid.status_code == 422


def test_delete_ticket(tmp_path: Path) -> None:
    client = _make_client(tmp_path)
    created = client.post("/tickets", json={"title": "Delete me"}).json()

    delete_resp = client.delete(f"/tickets/{created['id']}")
    assert delete_resp.status_code == 204
    assert client.get("/tickets").json() == []

    # A deleted ticket can no longer be updated.
    patch_resp = client.patch(f"/tickets/{created['id']}", json={"status": "done"})
    assert patch_resp.status_code == 404

    missing_resp = client.delete(f"/tickets/{created['id']}")
    assert missing_resp.status_code == 404


def test_tickets_persist_across_restarts(tmp_path: Path) -> None:
    db_path = tmp_path / "persistent.db"

    first_client = TestClient(create_app(db_path=db_path))
    created = first_client.post("/tickets", json={"title": "Survives restart"}).json()

    # A brand-new app instance pointed at the same file must see the saved row.
    second_client = TestClient(create_app(db_path=db_path))
    items = second_client.get("/tickets").json()
    assert [ticket["id"] for ticket in items] == [created["id"]]
