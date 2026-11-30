"""Auto-decompose must refuse a triage card that is parked on a human decision.

Regression for the live books-board repro t_1731e343 (2026-11-30): the card's
only open item was a question for Jon, yet ``auto_decompose_tick`` picked it up
(``list_triage_ids`` filters on status alone) and re-planned it into worker
children within 44 seconds.

The guard lives in ``decompose_task`` — the one function every caller (tick,
CLI, dashboard) goes through — so it cannot be bypassed by a new caller.  It is
a single explicit condition on ``block_kind``, checked before the aux-LLM call
and before any status flip, and emits exactly one skip line naming the card and
the reason.
"""

from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path
from unittest.mock import patch

import pytest

from gateway import kanban_watchers_dispatcher as kwd
from gateway.kanban_watchers_common import _to_thread_process_service
from hermes_cli import kanban_db as kb
from hermes_cli import kanban_db_connect as kbc
from hermes_cli import kanban_decompose as decomp


@pytest.fixture
def kanban_home(tmp_path, monkeypatch):
    home = tmp_path / ".hermes"
    home.mkdir()
    monkeypatch.setenv("HERMES_HOME", str(home))
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    kb.init_db()
    return home


_FANOUT_REPLY = json.dumps(
    {
        "fanout": True,
        "rationale": "split into one child",
        "tasks": [{"title": "child one", "body": "do the one thing", "assignee": None, "parents": []}],
    }
)


def _dispatcher():
    settings = kwd._DispatcherSettings(60.0, None, None, 2, 0, True, None, None)
    return kwd._KanbanDispatcher(kb, settings)


def _plant_triage_card(*, block_kind=None) -> str:
    """A triage card, optionally carrying the typed block metadata the bug leaked through.

    ``block_loop_detected`` moves a re-blocked card to ``triage`` while keeping its
    ``block_kind`` — this is exactly that state, set the narrow way.
    """
    with kbc.connect() as conn:
        tid = kb.create_task(conn, title="needs a decision", assignee="anvil", triage=True)
        if block_kind is not None:
            conn.execute(
                "UPDATE tasks SET block_kind = ?, last_failure_error = ? WHERE id = ?",
                (block_kind, "waiting on a human decision", tid),
            )
            conn.commit()
    return tid


def test_auto_decompose_tick_skips_needs_input_card(kanban_home, caplog):
    tid = _plant_triage_card(block_kind="needs_input")
    caplog.set_level(logging.INFO)

    with patch.object(decomp, "_call_aux", return_value=(_FANOUT_REPLY, "")) as aux:
        decomposed = asyncio.run(_to_thread_process_service(_dispatcher().auto_decompose_tick, 5))

    aux.assert_not_called()  # the refusal must land before any aux-LLM planning call
    assert decomposed == 0

    with kbc.connect() as conn:
        task = kb.get_task(conn, tid)
        total_tasks = conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0]
        event_kinds = [
            row[0] for row in conn.execute("SELECT kind FROM task_events WHERE task_id = ?", (tid,))
        ]

    assert total_tasks == 1, "no children may be created for a needs_input card"
    assert task is not None and task.status == "triage", "the card must not be flipped to todo"
    assert task.block_kind == "needs_input"
    assert "decomposed" not in event_kinds

    skip_lines = [
        rec.getMessage() for rec in caplog.records if "auto_decompose: skipping" in rec.getMessage()
    ]
    assert skip_lines == [
        f"auto_decompose: skipping {tid}: block_kind=needs_input (waiting on human)"
    ]


def test_decompose_task_refuses_needs_input_before_planning(kanban_home):
    """The shared point itself refuses, so no caller can route around the tick guard."""
    tid = _plant_triage_card(block_kind="needs_input")

    with patch.object(
        decomp, "_call_aux", side_effect=AssertionError("aux LLM must not be called for needs_input")
    ):
        outcome = decomp.decompose_task(tid, author="test")

    assert outcome.ok is False
    assert outcome.reason == "block_kind=needs_input (waiting on human)"

    with kbc.connect() as conn:
        assert kb.get_task(conn, tid).status == "triage"
        assert conn.execute("SELECT COUNT(*) FROM tasks").fetchone()[0] == 1


def test_plain_triage_card_still_decomposes(kanban_home):
    """Control: the guard must not fire when block_kind is absent."""
    tid = _plant_triage_card()

    with patch.object(decomp, "_call_aux", return_value=(_FANOUT_REPLY, "")):
        outcome = decomp.decompose_task(tid, author="test")

    assert outcome.ok is True, outcome.reason
    assert outcome.child_ids, "a normal triage card still fans out"
