"""Streamlit UI for the Mini Ticket Tracker.

Run the FastAPI backend first (`uvicorn app.main:app --reload`) and then start this
UI with `streamlit run ui/streamlit_app.py`. Every action here talks to the backend
over HTTP, so the UI never touches SQLite directly.
"""

import os
from datetime import datetime

import httpx  # HTTP client library used to call FastAPI endpoints
import streamlit as st
from dotenv import load_dotenv

# Load `.env` variables (like API_URL) before calling `os.getenv(...)`.
load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
TIMEOUT = 5.0
STATUS_OPTIONS = ["open", "in_progress", "done"]
PRIORITY_OPTIONS = ["low", "medium", "high"]


def format_created_at(value: str) -> str:
    """Convert the stored UTC ISO timestamp into a readable local date/time."""
    try:
        return datetime.fromisoformat(value).astimezone().strftime("%d %b %Y, %H:%M")
    except (TypeError, ValueError):
        return value


def humanize(value: str) -> str:
    """Turn `in_progress` into `in progress` for display."""
    return value.replace("_", " ")


def error_message(resp: httpx.Response) -> str:
    """Extract a readable message from a FastAPI error response."""
    try:
        detail = resp.json().get("detail")
    except ValueError:
        return resp.text
    if isinstance(detail, list):
        return "; ".join(str(item.get("msg", item)) for item in detail)
    return str(detail or resp.text)


def fetch_tickets(status: str | None, priority: str | None) -> list[dict]:
    """GET /tickets with optional filters."""
    params = {}
    if status:
        params["status"] = status
    if priority:
        params["priority"] = priority
    resp = httpx.get(f"{API_URL}/tickets", params=params, timeout=TIMEOUT)
    resp.raise_for_status()
    return resp.json()


def flash(message: str, kind: str = "success") -> None:
    """Queue a message so it survives the `st.rerun()` that follows a write."""
    st.session_state["flash"] = (kind, message)


def set_ticket_feedback(ticket_id: int, kind: str, message: str) -> None:
    """Queue inline feedback for one ticket so it survives `st.rerun()`."""
    st.session_state[f"ticket_feedback_{ticket_id}"] = (kind, message)


TICKET_WIDGET_FIELDS = (
    "status",
    "priority",
    "edit_title",
    "edit_description",
    "edit_priority",
    "edit_status",
)


def ticket_widget_key(field: str, ticket_id: int) -> str:
    """Build a versioned widget key for a ticket control.

    Rotating the version after a successful write gives Streamlit brand-new
    widgets, discarding any unsaved selections in the browser. Popping session
    state alone is not enough because the frontend can send the old value back.
    """
    version = st.session_state.get(f"controls_version_{ticket_id}", 0)
    return f"{field}_{ticket_id}_{version}"


def reset_ticket_widgets(ticket_id: int) -> None:
    """Bump the ticket's control version and drop the old widget keys."""
    old_version = st.session_state.get(f"controls_version_{ticket_id}", 0)
    st.session_state[f"controls_version_{ticket_id}"] = old_version + 1
    for field in TICKET_WIDGET_FIELDS:
        st.session_state.pop(f"{field}_{ticket_id}_{old_version}", None)


st.set_page_config(page_title="Mini Ticket Tracker", layout="centered")

# Every Streamlit status banner (success/error/info/warning) disappears three
# seconds after it renders. It fades near the end, then collapses out of layout.
st.markdown(
    """
    <style>
    @keyframes ticket-alert-fade {
        0%, 90% { opacity: 1; }
        100% { opacity: 0; }
    }
    @keyframes ticket-alert-collapse {
        to {
            display: none;
            height: 0;
            margin: 0;
            padding: 0;
            border: 0;
        }
    }
    div[data-testid="stAlert"] {
        animation:
            ticket-alert-fade 3s ease forwards,
            ticket-alert-collapse 0s linear 3s forwards;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Mini Ticket Tracker")
st.caption(f"Connected to {API_URL}")

if "flash" in st.session_state:
    flash_kind, flash_message = st.session_state.pop("flash")
    getattr(st, flash_kind)(flash_message)

# 1. Sidebar filters (stretch goal: filter by priority/status)
with st.sidebar:
    st.header("Filters")
    status_choice = st.selectbox("Status", ["all", *STATUS_OPTIONS], format_func=humanize)
    priority_choice = st.selectbox("Priority", ["all", *PRIORITY_OPTIONS])
    if st.button("Refresh", use_container_width=True):
        st.rerun()

status_filter = None if status_choice == "all" else status_choice
priority_filter = None if priority_choice == "all" else priority_choice

# 2. Form to create a new ticket via POST /tickets
# After a successful POST we rotate the form's widget keys on the next run.
# Creating fresh widgets is the cleanest way to reset them: Streamlit forbids
# mutating a widget's session state once it has been instantiated, and this also
# avoids the "default value + Session State API" warning.
if st.session_state.pop("clear_ticket_form", False):
    previous_version = st.session_state.get("form_version", 0)
    st.session_state["form_version"] = previous_version + 1
    for field in ("new_title", "new_description", "new_priority"):
        st.session_state.pop(f"{field}_{previous_version}", None)

form_version = st.session_state.get("form_version", 0)

with st.form("create_ticket"):
    st.subheader("New Ticket")
    title = st.text_input(
        "Title",
        placeholder="Add PATCH endpoint for ticket status",
        key=f"new_title_{form_version}",
    )
    description = st.text_area(
        "Description",
        placeholder="Optional context",
        key=f"new_description_{form_version}",
    )
    priority = st.selectbox(
        "Priority",
        options=PRIORITY_OPTIONS,
        index=1,
        key=f"new_priority_{form_version}",
    )
    submitted = st.form_submit_button("Create Ticket")

    if submitted:
        if not title.strip():
            st.error("Title is required.")
        else:
            try:
                resp = httpx.post(
                    f"{API_URL}/tickets",
                    json={"title": title, "description": description, "priority": priority},
                    timeout=TIMEOUT,
                )
                if resp.status_code == 201:
                    # Clear the form only on success; bad input stays visible for editing.
                    st.session_state["clear_ticket_form"] = True
                    flash(f"Ticket #{resp.json()['id']} created.")
                    st.rerun()
                else:
                    st.error(f"Error ({resp.status_code}): {error_message(resp)}")
            except httpx.HTTPError as exc:
                st.error(f"API request failed: {exc}")

# 3. Fetch and display all tickets via GET /tickets
st.subheader("All Tickets")
try:
    tickets = fetch_tickets(status_filter, priority_filter)
except httpx.HTTPError as exc:
    st.warning(f"Could not load tickets from {API_URL}: {exc}")
    st.info("Start the backend with: uvicorn app.main:app --reload")
    tickets = []

if not tickets:
    st.info("No tickets yet.")
else:
    for ticket in tickets:
        ticket_id = ticket["id"]

        # Any successful write flags this ticket's controls for a reset. Widget
        # keys are dropped before they are re-created so dropdowns and the edit
        # form always mirror the values that are actually saved.
        if st.session_state.pop(f"reset_ticket_{ticket_id}", False):
            reset_ticket_widgets(ticket_id)

        with st.container(border=True):
            info_col, action_col = st.columns([3, 2])

            with info_col:
                st.markdown(f"**#{ticket_id} · {ticket['title']}**")
                st.caption(
                    f"Priority: **{ticket['priority']}** · "
                    f"Status: **{humanize(ticket['status'])}** · "
                    f"Created {format_created_at(ticket['created_at'])}"
                )
                if ticket["description"]:
                    st.write(ticket["description"])

            with action_col:
                # 4. Quick status update -> PATCH /tickets/{id}
                new_status = st.selectbox(
                    "Status",
                    options=STATUS_OPTIONS,
                    index=STATUS_OPTIONS.index(ticket["status"]),
                    key=ticket_widget_key("status", ticket_id),
                    format_func=humanize,
                )
                # Only show the action when the dropdown no longer matches the
                # saved status, so there is never a no-op update button.
                if new_status != ticket["status"]:
                    if st.button("Update status", key=f"update_status_{ticket_id}"):
                        try:
                            resp = httpx.patch(
                                f"{API_URL}/tickets/{ticket_id}",
                                json={"status": new_status},
                                timeout=TIMEOUT,
                            )
                            if resp.status_code == 200:
                                st.session_state[f"reset_ticket_{ticket_id}"] = True
                                flash(f"Ticket #{ticket_id} is now {humanize(new_status)}.")
                                st.rerun()
                            else:
                                st.error(f"Error ({resp.status_code}): {error_message(resp)}")
                        except httpx.HTTPError as exc:
                            st.error(f"API request failed: {exc}")

                # 5. Quick priority update -> PATCH /tickets/{id}
                new_priority = st.selectbox(
                    "Priority",
                    options=PRIORITY_OPTIONS,
                    index=PRIORITY_OPTIONS.index(ticket["priority"]),
                    key=ticket_widget_key("priority", ticket_id),
                )
                if new_priority != ticket["priority"]:
                    if st.button("Update priority", key=f"update_priority_{ticket_id}"):
                        try:
                            resp = httpx.patch(
                                f"{API_URL}/tickets/{ticket_id}",
                                json={"priority": new_priority},
                                timeout=TIMEOUT,
                            )
                            if resp.status_code == 200:
                                st.session_state[f"reset_ticket_{ticket_id}"] = True
                                flash(f"Ticket #{ticket_id} priority is now {new_priority}.")
                                st.rerun()
                            else:
                                st.error(f"Error ({resp.status_code}): {error_message(resp)}")
                        except httpx.HTTPError as exc:
                            st.error(f"API request failed: {exc}")

                # 6. Delete control -> DELETE /tickets/{id} (stretch goal).
                # A popover keeps the destructive action behind an explicit confirmation.
                with st.popover("Delete ticket", use_container_width=True):
                    st.caption("This permanently removes the ticket.")
                    if st.button(
                        "Confirm delete",
                        key=f"confirm_delete_{ticket_id}",
                        type="primary",
                    ):
                        try:
                            resp = httpx.delete(
                                f"{API_URL}/tickets/{ticket_id}",
                                timeout=TIMEOUT,
                            )
                            if resp.status_code == 204:
                                flash(f"Ticket #{ticket_id} deleted.")
                                st.rerun()
                            else:
                                st.error(f"Error ({resp.status_code}): {error_message(resp)}")
                        except httpx.HTTPError as exc:
                            st.error(f"API request failed: {exc}")

            # Show the result of the last full edit right above the editor.
            ticket_feedback = st.session_state.pop(f"ticket_feedback_{ticket_id}", None)
            if ticket_feedback is not None:
                feedback_kind, feedback_message = ticket_feedback
                getattr(st, feedback_kind)(feedback_message)

            # 7. Full ticket editor -> PATCH with every field.
            with st.expander("Edit ticket details"):
                with st.form(f"edit_ticket_{ticket_id}"):
                    edit_title = st.text_input(
                        "Title",
                        value=ticket["title"],
                        key=ticket_widget_key("edit_title", ticket_id),
                    )
                    edit_description = st.text_area(
                        "Description",
                        value=ticket["description"],
                        key=ticket_widget_key("edit_description", ticket_id),
                    )
                    edit_priority_col, edit_status_col = st.columns(2)
                    with edit_priority_col:
                        edit_priority = st.selectbox(
                            "Priority",
                            options=PRIORITY_OPTIONS,
                            index=PRIORITY_OPTIONS.index(ticket["priority"]),
                            key=ticket_widget_key("edit_priority", ticket_id),
                        )
                    with edit_status_col:
                        edit_status = st.selectbox(
                            "Status",
                            options=STATUS_OPTIONS,
                            index=STATUS_OPTIONS.index(ticket["status"]),
                            key=ticket_widget_key("edit_status", ticket_id),
                            format_func=humanize,
                        )
                    save_changes = st.form_submit_button("Save changes")

                    if save_changes:
                        payload = {
                            "title": edit_title.strip(),
                            "description": edit_description.strip(),
                            "priority": edit_priority,
                            "status": edit_status,
                        }
                        current = {key: ticket[key] for key in payload}
                        if not payload["title"]:
                            st.error("Title is required.")
                        elif payload == current:
                            st.info("No changes to save.")
                        else:
                            try:
                                resp = httpx.patch(
                                    f"{API_URL}/tickets/{ticket_id}",
                                    json=payload,
                                    timeout=TIMEOUT,
                                )
                                if resp.status_code == 200:
                                    st.session_state[f"reset_ticket_{ticket_id}"] = True
                                    set_ticket_feedback(
                                        ticket_id,
                                        "success",
                                        f"Ticket #{ticket_id} updated successfully.",
                                    )
                                    st.rerun()
                                else:
                                    st.error(
                                        f"Could not update ticket "
                                        f"({resp.status_code}): {error_message(resp)}"
                                    )
                            except httpx.HTTPError as exc:
                                st.error(f"Could not update ticket: {exc}")
