from __future__ import annotations

from scripts.install_external_sources import DEFAULT_LOCK, load_lock


def test_external_sources_are_commit_locked() -> None:
    lock = load_lock(DEFAULT_LOCK)
    assert set(lock["sources"]) == {
        "cf-random",
        "ace",
        "caat",
        "gremlin-jax",
        "extant-fold-switchers",
    }
    for record in lock["sources"].values():
        assert len(record["commit"]) == 40
        int(record["commit"], 16)
        assert record["url"].startswith("https://github.com/")
        assert record["destination"].startswith("external/")
