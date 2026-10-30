"""Code-skew retirement for backends whose supervisor reloads them after an update.

A long-lived ``hermes serve`` / ``hermes dashboard`` backend freezes ``sys.modules`` at boot.
After ``hermes update`` replaces the checkout underneath it, it keeps serving the code it
imported at startup against a tree that has moved on, and lazily imports new modules into an old
process.  Nothing on the host restarts it when the supervisor is unaware:

* **Desktop-owned ``hermes serve --isolated`` reached over SSH** — the host's updater never
  restarts it (only the remote client holds its token and owner nonce); its client's reconnect
  path respawns it.
* **Desktop-owned local serve** — the updater defers to the app's ledger-verified restart and the
  backend otherwise outlives the handoff; the app respawns it.
* **systemd unit-owned serve** (``Restart=always`` / ``on-failure`` ...) — systemd reloads it, but
  only once the process actually exits.

This watchdog polls ``gateway.code_skew`` (the boot revision the serve lifespan records, compared
with the checkout on disk) and, once no update is in flight and the retirement fence proves the
backend idle (and closes admission so no turn can start mid-teardown), exits cleanly.  The
supervisor — Desktop client, Desktop app, or systemd — then reloads it on the new code.  Every
uncertain read (unknown revision, busy or indeterminate ledgers, a live update) keeps the process
up.  A manually-started ``hermes serve`` has no supervisor to bring it back, so its boot path
never arms this watchdog.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Callable, Optional

_log = logging.getLogger(__name__)

DEFAULT_SKEW_POLL_S = 30.0
# Two consecutive observations: a checkout mid-rewrite (ref file replaced, packed-refs repacked) can
# briefly read differently; a real update reads the new revision on every poll after it finishes.
_CONFIRMATIONS = 2

# ``(boot_rev, disk_rev)`` when the checkout drifted since boot, else None (``detect_code_skew``).
Skew = Optional[tuple[str, str]]


def should_retire_for_skew(*, skew: Skew, update_in_progress: bool) -> bool:
    """Retire only on a proven code change, and never while the tree may still be mid-swap."""
    return bool(skew) and not update_in_progress


def _update_in_progress() -> bool:
    try:
        from hermes_cli.update_lock import update_in_progress

        return update_in_progress()
    except Exception:
        return True  # cannot prove the swap is over: wait


def _run_retirement_watchdog(server, *, observe: Callable[[], Optional[str]], fence, poll_s: float,
                             max_polls: Optional[int], thread_name: str,
                             retire_exit_code: Optional[int] = None) -> threading.Thread:
    """Daemon thread shared by the retirement watchdogs: ``observe`` returns the log reason while
    retirement is warranted (else None); after ``_CONFIRMATIONS`` consecutive reasons the backend
    exits only through the retirement fence (proven idle, admission closed first).

    ``retire_exit_code`` is recorded on the server as ``retire_exit_code`` so the serve loop can
    translate a graceful shutdown into the non-zero exit a ``Restart=on-failure`` unit needs.
    """
    if fence is None:
        from hermes_cli.backend_retirement import retirement

        fence = retirement

    def _loop() -> None:
        seen = polls = 0
        while not getattr(server, "should_exit", False) and (max_polls is None or polls < max_polls):
            polls += 1
            reason = observe()
            seen = seen + 1 if reason else 0
            if seen >= _CONFIRMATIONS:
                permit = fence.prepare()
                if permit.get("ok") and fence.commit(permit.get("token")).get("ok"):
                    _log.warning("%s", reason)
                    if retire_exit_code is not None:
                        server.retire_exit_code = retire_exit_code
                    server.should_exit = True
                    return
            time.sleep(poll_s)

    thread = threading.Thread(target=_loop, daemon=True, name=thread_name)
    thread.start()
    return thread


def _retirement_reason(ownership, boot_rev: str, disk_rev: str) -> str:
    """One log/refusal line naming both revisions and what reloads the backend next."""
    kind = getattr(ownership, "kind", "manual")
    if kind == "systemd":
        unit = getattr(ownership, "unit", None) or "the systemd unit"
        policy = getattr(ownership, "restart_policy", None) or "its Restart= policy"
        return (
            f"systemd-managed backend ({unit}) loaded {boot_rev} but the install is now at "
            f"{disk_rev}; retiring so systemd ({policy}) restarts it on the new code."
        )
    if kind == "desktop":
        return (
            f"Desktop-owned backend loaded {boot_rev} but the install is now at {disk_rev}; "
            "retiring so the Desktop app respawns it on the new code."
        )
    if kind == "ssh":
        return (
            f"SSH-isolated backend loaded {boot_rev} but the install is now at {disk_rev}; "
            "retiring so its client respawns it on the new code."
        )
    return (
        f"backend loaded {boot_rev} but the install is now at {disk_rev}; "
        "retiring so its supervisor reloads it on the new code."
    )


def start_code_skew_watchdog(server, *, skew_fn: Optional[Callable[[], Skew]] = None,
                             update_probe: Callable[[], bool] = _update_in_progress,
                             fence=None, poll_s: float = DEFAULT_SKEW_POLL_S,
                             max_polls: Optional[int] = None,
                             ownership=None) -> threading.Thread:
    """Daemon thread that sets ``server.should_exit`` once the loaded code is provably stale and
    the backend is provably idle.  ``max_polls`` bounds the loop for tests only.

    *ownership* (``hermes_cli.serve_ownership.ServeOwnership``) selects the log wording and the
    exit code the supervisor needs; omitted means the historical SSH-isolated behaviour.
    """
    if skew_fn is None:
        from gateway.code_skew import detect_code_skew

        skew_fn = detect_code_skew
    read_skew: Callable[[], Skew] = skew_fn
    retire_exit_code = getattr(ownership, "exit_code_on_retire", None) if ownership is not None else None

    def _observe() -> Optional[str]:
        skew = read_skew()
        if not (skew and should_retire_for_skew(skew=skew, update_in_progress=update_probe())):
            return None
        return _retirement_reason(ownership, *skew)

    kind = getattr(ownership, "kind", "ssh") if ownership is not None else "ssh"
    return _run_retirement_watchdog(server, observe=_observe, fence=fence, poll_s=poll_s,
                                    max_polls=max_polls, thread_name=f"{kind}-skew-watchdog",
                                    retire_exit_code=retire_exit_code)
