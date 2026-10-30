"""Serve ownership detection: which supervisor reloads this backend after it retires on stale code.

A stale backend may only retire itself when something will bring it back on the new code.  These
tests pin the ownership matrix and the ``Restart=`` policy mapping the retirement watchdog uses to
pick its exit code.
"""

from __future__ import annotations

import pytest

from hermes_cli.serve_ownership import (
    FAILURE_RESTART_EXIT_CODE,
    ServeOwnership,
    _CLEAN_RESTART_POLICIES,
    _FAILURE_RESTART_POLICIES,
    detect_serve_ownership,
    reset_ownership_cache,
)


@pytest.fixture(autouse=True)
def _clear_cache():
    reset_ownership_cache()
    yield
    reset_ownership_cache()


class TestServeOwnershipDataclass:
    def test_desktop_and_ssh_retire_cleanly(self):
        for kind in ("desktop", "ssh"):
            o = ServeOwnership(kind=kind)
            assert o.retires_itself is True
            assert o.exit_code_on_retire == 0

    @pytest.mark.parametrize("policy", sorted(_CLEAN_RESTART_POLICIES))
    def test_clean_restart_policies_retire_with_exit_zero(self, policy):
        o = ServeOwnership(kind="systemd", unit="hermes-serve.service", scope="system", restart_policy=policy)
        assert o.retires_itself is True
        assert o.exit_code_on_retire == 0

    @pytest.mark.parametrize("policy", sorted(_FAILURE_RESTART_POLICIES))
    def test_failure_restart_policies_retire_nonzero(self, policy):
        o = ServeOwnership(kind="systemd", unit="hermes-serve.service", scope="system", restart_policy=policy)
        assert o.retires_itself is True
        assert o.exit_code_on_retire == FAILURE_RESTART_EXIT_CODE

    def test_restart_no_does_not_arm(self):
        o = ServeOwnership(kind="systemd", unit="hermes-serve.service", scope="system", restart_policy="no")
        assert o.retires_itself is False
        assert o.exit_code_on_retire is None

    def test_manual_does_not_arm(self):
        o = ServeOwnership(kind="manual")
        assert o.retires_itself is False
        assert o.exit_code_on_retire is None

    def test_labels_name_the_supervisor(self):
        assert "Desktop" in ServeOwnership(kind="desktop").label
        assert "SSH" in ServeOwnership(kind="ssh").label
        assert "hermes-serve.service" in ServeOwnership(kind="systemd", unit="hermes-serve.service").label
        assert "manual" in ServeOwnership(kind="manual").label.lower()

    def test_restart_hints_match_the_scope(self):
        assert "systemctl --user" in ServeOwnership(kind="systemd", unit="u.service", scope="user").restart_hint()
        assert "sudo systemctl" in ServeOwnership(kind="systemd", unit="u.service", scope="system").restart_hint()
        assert "systemctl restart" in ServeOwnership(kind="systemd", unit="u.service").restart_hint()
        assert "Desktop" in ServeOwnership(kind="desktop").restart_hint()
        assert "Desktop" in ServeOwnership(kind="ssh").restart_hint()
        assert "hermes dashboard" in ServeOwnership(kind="manual").restart_hint()


class TestDetectServeOwnership:
    def test_ssh_isolated_wins_over_desktop(self, monkeypatch):
        import hermes_cli.serve_ownership as so

        monkeypatch.setattr(
            so, "_detect_systemd_ownership",
            lambda: ServeOwnership(kind="systemd", unit="x", restart_policy="always"),
        )
        o = detect_serve_ownership(ssh_isolated=True)
        assert o.kind == "ssh"
        assert o.retires_itself is True

    def test_desktop_detected_without_ssh(self, monkeypatch):
        import hermes_cli.process_identity as pi
        import hermes_cli.serve_ownership as so

        monkeypatch.setattr(pi, "is_desktop_owned_backend", lambda: True)
        monkeypatch.setattr(
            so, "_detect_systemd_ownership",
            lambda: ServeOwnership(kind="systemd", unit="x", restart_policy="always"),
        )
        o = detect_serve_ownership()
        assert o.kind == "desktop"
        assert o.retires_itself is True

    def test_systemd_detected_when_not_desktop(self, monkeypatch):
        import hermes_cli.process_identity as pi
        import hermes_cli.serve_ownership as so

        monkeypatch.setattr(pi, "is_desktop_owned_backend", lambda: False)
        monkeypatch.setattr(
            so, "_detect_systemd_ownership",
            lambda: ServeOwnership(
                kind="systemd", unit="hermes-serve.service", scope="system", restart_policy="always"),
        )
        o = detect_serve_ownership()
        assert o.kind == "systemd"
        assert o.unit == "hermes-serve.service"
        assert o.retires_itself is True

    def test_manual_when_nothing_owns_it(self, monkeypatch):
        import hermes_cli.process_identity as pi
        import hermes_cli.serve_ownership as so

        monkeypatch.setattr(pi, "is_desktop_owned_backend", lambda: False)
        monkeypatch.setattr(so, "_detect_systemd_ownership", lambda: ServeOwnership(kind="manual"))
        o = detect_serve_ownership()
        assert o.kind == "manual"
        assert o.retires_itself is False

    def test_result_is_cached(self, monkeypatch):
        import hermes_cli.process_identity as pi
        import hermes_cli.serve_ownership as so

        calls = []
        monkeypatch.setattr(pi, "is_desktop_owned_backend", lambda: False)
        monkeypatch.setattr(
            so, "_detect_systemd_ownership",
            lambda: calls.append(1) or ServeOwnership(kind="manual"),
        )
        first = detect_serve_ownership()
        second = detect_serve_ownership()
        assert first is second
        assert len(calls) == 1
