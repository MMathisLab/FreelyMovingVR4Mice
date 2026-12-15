"""Unit tests for pulling the shared lab roster into the local database."""

import importlib.util
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

MODULE = (
    Path(__file__).parent.parent.parent
    / "dj_pipeline"
    / "vr4mice"
    / "utils"
    / "sync_base_schema.py"
)


class FakeTable:
    """Rows keyed by name, with DataJoint's skip_duplicates insert."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def fetch(self, as_dict):
        return [dict(row) for row in self.rows.values()]

    def insert(self, rows, skip_duplicates, ignore_extra_fields):
        assert skip_duplicates and ignore_extra_fields
        for row in rows:
            self.rows.setdefault(row["name"], row)


class FakeServer:
    def __init__(self):
        self.tables = {}
        self.broken = set()

    def FreeTable(self, name):
        if name in self.broken:
            raise RuntimeError("table unavailable")
        return FakeTable(self.tables.setdefault(name, {}))


@pytest.fixture
def sync(monkeypatch):
    """Load the module with two in-memory servers instead of dj.Instance."""
    monkeypatch.setitem(sys.modules, "datajoint", MagicMock())
    spec = importlib.util.spec_from_file_location("sync_base_under_test", MODULE)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    module.servers = {"shared:3306": FakeServer(), "local:3309": FakeServer()}
    module.dj.Instance = MagicMock(side_effect=lambda host, **_: module.servers[host])
    module.shared = module.servers["shared:3306"]
    module.local = module.servers["local:3309"]
    for name, value in {
        "DJ_HOST": "local:3309",
        "DJ_USER": "user",
        "DJ_PWD": "pwd",
        "SHARED_DJ_HOST": "shared",
        "SHARED_DJ_USER": "user",
        "SHARED_DJ_PWD": "pwd",
    }.items():
        monkeypatch.setenv(name, value)
    return module


MOUSE = "`mice`.`mouse`"


def test_adds_missing_rows_and_keeps_existing_ones(sync):
    sync.shared.tables[MOUSE] = {
        "Kagu": {"name": "Kagu", "sex": "F"},
        "Llama": {"name": "Llama", "sex": "F"},
    }
    sync.local.tables[MOUSE] = {"Llama": {"name": "Llama", "sex": "M"}}

    assert sync.pull_base_schema() == []

    assert sync.local.tables[MOUSE] == {
        "Kagu": {"name": "Kagu", "sex": "F"},
        "Llama": {"name": "Llama", "sex": "M"},
    }
    assert len(sync.shared.tables[MOUSE]) == 2


def test_failing_table_does_not_block_the_others(sync):
    sync.shared.broken.add("`mice`.`#strain`")
    sync.shared.tables[MOUSE] = {"Kagu": {"name": "Kagu"}}

    assert sync.pull_base_schema() == ["`mice`.`#strain`"]
    assert "Kagu" in sync.local.tables[MOUSE]


def test_skips_when_not_configured(sync, monkeypatch):
    for name in sync.SHARED_VARIABLES:
        monkeypatch.delenv(name)

    assert sync.pull_base_schema() == []
    sync.dj.Instance.assert_not_called()


def test_incomplete_settings_are_reported(sync, monkeypatch):
    monkeypatch.delenv("SHARED_DJ_PWD")

    with pytest.raises(ValueError, match="SHARED_DJ_PWD"):
        sync.pull_base_schema()


def test_refuses_to_sync_a_database_with_itself(sync, monkeypatch):
    monkeypatch.setenv("SHARED_DJ_HOST", "local:3309")

    with pytest.raises(ValueError, match="same database"):
        sync.pull_base_schema()
    sync.dj.Instance.assert_not_called()
