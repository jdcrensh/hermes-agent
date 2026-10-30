"""Which supervisor owns this ``hermes serve`` / ``hermes dashboard`` process.

A long-lived backend freezes ``sys.modules`` at boot.  After ``hermes update`` replaces the
checkout underneath it, it keeps serving stale code — the ``/api/model/options`` guard refuses
with a "restart required" 503 and the user has to know how to restart it.  A backend should
retire itself instead, but only when something will actually bring it back on the new code:

* **Desktop-owned local serve** — the Electron app's ledger-verified restart respawns it.
* **SSH-isolated backend** — the remote Desktop client's reconnect respawns it.
* **systemd unit-owned** — ``Restart=`` reloads it, *if* the unit's policy restarts after a
  clean exit (``always`` / ``on-success``) or after a failure (``on-failure`` / ``on-abnormal`` /
  ``on-abort``), in which case the watchdog exits non-zero.
* **manual** — ``hermes serve`` typed into a terminal.  Nothing restarts it, so it must NOT
  retire itself; the manual "Restart backend" button stays the fallback.

The resolution runs subprocess probes (``systemctl show``) and therefore must happen **once**
at startup; every later caller reads the cached value.  ``reset_ownership_cache()`` exists for
tests and for a host whose supervisor changes at runtime (it does not).
"""

from __future__ import annotations

import logging
import os
import sys
import threading
from dataclasses import dataclass
from typing import Optional

_log = logging.getLogger(__name__)

#: ``Restart=`` policies after which systemd brings the unit back.  ``always`` and ``on-success``
#: restart after a clean exit; the failure family needs a non-zero exit to count as a failure.
_CLEAN_RESTART_POLICIES = frozenset({"always", "on-success"})
_FAILURE_RESTART_POLICIES = frozenset({"on-failure", "on-abnormal", "on-abort"})
#: Exit code the watchdog uses for failure-family units: ``EX_TEMPFAIL`` from ``sysexits.h`` — a
#: conventional "temporary failure, try again" signal that systemd treats as a failure.
FAILURE_RESTART_EXIT_CODE = 75


@dataclass(frozen=True)
class ServeOwnership:
    """How this backend is owned and what happens when it exits."""

    #: ``desktop`` | ``ssh`` | ``systemd`` | ``manual``
    kind: str
    #: systemd unit name when ``kind == "systemd"`` (``hermes-serve.service``), else None.
    unit: Optional[str] = None
    #: ``user`` | ``system`` for a systemd unit, else None.
    scope: Optional[str] = None
    #: The unit's ``Restart=`` policy when ``kind == "systemd"``, else None.
    restart_policy: Optional[str] = None

    @property
    def retires_itself(self) -> bool:
        """Whether a stale process may retire: a supervisor is proven to bring it back."""
        if self.kind in ("desktop", "ssh"):
            return True
        if self.kind == "systemd":
            policy = (self.restart_policy or "").strip().lower()
            return policy in _CLEAN_RESTART_POLICIES or policy in _FAILURE_RESTART_POLICIES
        return False

    @property
    def exit_code_on_retire(self) -> Optional[int]:
        """Exit code the retirement must use for the supervisor to restart us.

        ``0`` for clean-exit policies, :data:`FAILURE_RESTART_EXIT_CODE` for the failure family,
        ``None`` when no supervisor will restart us (do not arm the watchdog).
        """
        if self.kind in ("desktop", "ssh"):
            return 0
        if self.kind != "systemd":
            return None
        policy = (self.restart_policy or "").strip().lower()
        if policy in _CLEAN_RESTART_POLICIES:
            return 0
        if policy in _FAILURE_RESTART_POLICIES:
            return FAILURE_RESTART_EXIT_CODE
        return None

    @property
    def label(self) -> str:
        """Human label used in retirement logs and refusal hints."""
        if self.kind == "systemd" and self.unit:
            return f"systemd-managed backend ({self.unit})"
        if self.kind == "desktop":
            return "Desktop-owned backend"
        if self.kind == "ssh":
            return "SSH-isolated backend"
        return "manually-started backend"

    def restart_hint(self) -> str:
        """One-line advice for reloading new code, matching this ownership."""
        if self.kind == "systemd" and self.unit:
            if self.scope == "user":
                return f"run `systemctl --user restart {self.unit}`"
            if self.scope == "system":
                return f"run `sudo systemctl restart {self.unit}`"
            return f"run `systemctl restart {self.unit}`"
        if self.kind in ("desktop", "ssh"):
            return (
                "use Restart backend in Hermes Desktop, or quit and reopen the app"
            )
        return "restart this Hermes process (hermes dashboard --port <port>)"


_cached: Optional[ServeOwnership] = None
_lock = threading.Lock()


def _systemd_restart_policy(unit: str, scope: Optional[str]) -> Optional[str]:
    """``Restart=`` for *unit* in its scope; ``None`` when unreadable."""
    from hermes_cli.main_dashboard import _run_probe, _SYSTEMCTL_ERRORS

    scopes = {"user": [["--user"]], "system": [[]]}.get(scope or "", [[], ["--user"]])
    for scope_args in scopes:
        try:
            result = _run_probe(
                ["systemctl", *scope_args, "show", unit, "--property=Restart", "--value"],
                timeout=10,
            )
        except _SYSTEMCTL_ERRORS:
            continue
        if result.returncode == 0:
            return (result.stdout or "").strip() or None
    return None


def detect_serve_ownership(*, ssh_isolated: bool = False) -> ServeOwnership:
    """Resolve (and cache) how this backend process is owned.

    *ssh_isolated* comes from the serve boot path (``app.state.ssh_isolated_clients`` or the
    ``--isolated``/session-token flags); the Desktop and systemd probes are self-contained.
    """
    global _cached
    with _lock:
        if _cached is not None:
            return _cached

        ownership: ServeOwnership
        try:
            from hermes_cli.process_identity import is_desktop_owned_backend

            desktop_owned = bool(is_desktop_owned_backend())
        except Exception:
            _log.debug("desktop ownership probe failed", exc_info=True)
            desktop_owned = False

        # ``is_desktop_owned_backend`` is True for BOTH local and SSH Desktop backends (the SSH
        # token file on argv is its proof), so the isolation flag decides which one this is.
        if ssh_isolated:
            ownership = ServeOwnership(kind="ssh")
        elif desktop_owned:
            ownership = ServeOwnership(kind="desktop")
        else:
            ownership = _detect_systemd_ownership()

        _cached = ownership
        _log.info(
            "serve ownership: kind=%s unit=%s scope=%s restart=%s retires_itself=%s",
            ownership.kind, ownership.unit, ownership.scope,
            ownership.restart_policy, ownership.retires_itself,
        )
        return ownership


def _detect_systemd_ownership() -> ServeOwnership:
    """Prove this process is the live ``MainPID`` of a systemd service unit, and read its policy."""
    if sys.platform == "win32":
        return ServeOwnership(kind="manual")
    try:
        from hermes_cli.main_dashboard import _systemd_owner_for_pid

        owner = _systemd_owner_for_pid(os.getpid())
    except Exception:
        _log.debug("systemd ownership probe failed", exc_info=True)
        return ServeOwnership(kind="manual")
    if not owner:
        return ServeOwnership(kind="manual")
    unit, scope = owner
    policy = _systemd_restart_policy(unit, scope)
    return ServeOwnership(kind="systemd", unit=unit, scope=scope, restart_policy=policy)


def ownership() -> ServeOwnership:
    """Cached ownership for this process (resolves on first call; ``manual`` on failure)."""
    return detect_serve_ownership()


def reset_ownership_cache() -> None:
    """Clear the cached resolution. Tests only — a real host's supervisor never changes."""
    global _cached
    with _lock:
        _cached = None
