"""A marker-less named-profile dir that already exists is silently promoted to a profile.

``load_config()`` -> ``ensure_hermes_home()`` -> ``initialize_home()`` seeds ``SOUL.md`` and the
home skeleton into whatever ``HERMES_HOME`` points at.  ``assert_named_profile_home_live`` only
refuses a home that is MISSING or tombstoned, so an existing stray dir (``profiles/<id>/reports/``
from a stray write, a fixture dir) comes back as a full profile the moment any caller loads config
under it -- and ``SOUL.md`` then satisfies ``named_profile_has_identity``, so the multiplexer
enumerates and serves it (ghost resurrection, 2026-11-04: ``profiles/hermes`` 667-byte SOUL.md
09:10:41.884 -> served 09:10:52.883; ``profiles/ghosty`` SOUL.md 11:43:00.031 -> served 0.745s
later).

The asymmetry is the bug: a NONEXISTENT home is refused, an existing marker-less one is seeded.
"""
from __future__ import annotations

import os
from pathlib import Path

import pytest


def _reload_config_module(monkeypatch, home: Path):
    monkeypatch.setenv("HERMES_HOME", str(home))
    import hermes_cli.config as cfg
    # The home-ensure memo is keyed per home path and cached process-wide.
    for attr in ("_HERMES_HOME_ENSURED",):
        if hasattr(cfg, attr):
            getattr(cfg, attr).clear()
    monkeypatch.setattr(cfg, "_LOAD_CONFIG_CACHE", {})
    return cfg


def test_existing_markerless_home_is_refused(tmp_path, monkeypatch):
    """Spec: seeding a marker-less dir is what resurrects a ghost — it must refuse instead."""
    root = tmp_path / "root"
    home = root / "profiles" / "ghostling"
    home.mkdir(parents=True)
    (home / "unrelated.txt").write_text("stray\n", encoding="utf-8")

    cfg = _reload_config_module(monkeypatch, home)
    with pytest.raises(FileNotFoundError):
        cfg.load_config()
    assert not (home / "SOUL.md").exists(), "load_config seeded SOUL.md into a marker-less profile"


def test_missing_home_is_refused(tmp_path, monkeypatch):
    """Regression anchor for the half of the guard that already exists."""
    home = tmp_path / "root" / "profiles" / "nope"
    cfg = _reload_config_module(monkeypatch, home)
    with pytest.raises(FileNotFoundError):
        cfg.load_config()
    assert not home.exists()


def test_seeded_marker_flips_profile_enumeration(tmp_path, monkeypatch):
    """Documents the consequence: one SOUL.md write makes the dir servable."""
    from hermes_cli.profiles import profiles_to_serve

    root = tmp_path / "root"
    home = root / "profiles" / "ghostling"
    home.mkdir(parents=True)
    cfg = _reload_config_module(monkeypatch, home)
    assert "ghostling" not in dict(profiles_to_serve(multiplex=True))
    try:
        cfg.load_config()
    except FileNotFoundError:
        pytest.skip("guard refuses marker-less homes; seeding path is closed")
    (home / "config.yaml").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("HERMES_HOME", str(root))
    assert "ghostling" in dict(profiles_to_serve(multiplex=True))
