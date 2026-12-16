"""Unit tests for the sync_days cron step and the uncaught-exception logging."""

import datetime
import importlib.util
import logging
import sys
from pathlib import Path
from unittest.mock import MagicMock

import numpy as np
import populate_rig
import pytest

PACKAGE = Path(__file__).parent.parent.parent / "dj_pipeline" / "vr4mice"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class FakeMouseQuery:
    """Stand-in for mice.Mouse() restricted to a single mouse name."""

    def __init__(self, registered, name=None):
        self._registered = registered
        self._name = name

    def __and__(self, restriction):
        return FakeMouseQuery(self._registered, restriction.split('"')[1])

    def __len__(self):
        return int(self._name in self._registered)

    def get_starting_date(self):
        if len(self) != 1:
            raise Exception("Query resulted in 0 mice! Only 1 result allowed...")
        return self._registered[self._name]


@pytest.fixture
def sync(monkeypatch):
    """Load sync_days with a fake Mouse table: {mouse_name: first session date}."""
    monkeypatch.setitem(sys.modules, "vr4mice.actions.populate_rig", populate_rig)
    module = _load("sync_days_under_test", PACKAGE / "actions" / "sync_days.py")
    module.logger = MagicMock()

    registered = {}
    mice = sys.modules["base_schemas.schemas"].mice
    monkeypatch.setattr(mice, "Mouse", lambda: FakeMouseQuery(registered))
    module.registered = registered
    return module


def _write_session(folder, dataset, day):
    np.save(folder / f"{dataset}.npy", {"day": day})


def _read_day(folder, dataset):
    return np.load(folder / f"{dataset}.npy", allow_pickle=True).item()["day"]


@pytest.mark.parametrize("files", [[], ["Kagu_2026-12-14_1.pickle"]])
def test_no_npy_files_is_a_no_op(sync, tmp_path, files):
    for name in files:
        (tmp_path / name).touch()

    sync.sync_days(tmp_path)

    sync.logger.warning.assert_not_called()


def test_unregistered_mouse_does_not_block_the_others(sync, tmp_path):
    sync.registered["Llama"] = datetime.date(2026, 12, 10)
    _write_session(tmp_path, "Kagu_2026-12-14_1", day=7)
    _write_session(tmp_path, "Llama_2026-12-14_1", day=1)

    sync.sync_days(tmp_path)

    assert _read_day(tmp_path, "Kagu_2026-12-14_1") == 7  # left untouched
    assert _read_day(tmp_path, "Llama_2026-12-14_1") == 5
    sync.logger.warning.assert_called_once()
    assert "Kagu" in sync.logger.warning.call_args.args


@pytest.mark.parametrize("content", [b"not a npy file", None])
def test_unreadable_file_of_unregistered_mouse_is_not_loaded(sync, tmp_path, content):
    sync.registered["Llama"] = datetime.date(2026, 12, 10)
    skipped = tmp_path / "Kagu_2026-12-14_1.npy"
    if content is None:
        np.save(skipped, np.arange(3))  # loads, but is not a session dictionary
    else:
        skipped.write_bytes(content)
    _write_session(tmp_path, "Llama_2026-12-14_1", day=1)

    sync.sync_days(tmp_path)

    assert _read_day(tmp_path, "Llama_2026-12-14_1") == 5


def test_registered_mouse_without_sessions_starts_at_day_one(sync, tmp_path):
    sync.registered["Kagu"] = None
    _write_session(tmp_path, "Kagu_2026-12-14_1", day=3)

    sync.sync_days(tmp_path)

    assert _read_day(tmp_path, "Kagu_2026-12-14_1") == 1
    sync.logger.warning.assert_not_called()


def test_new_mice_are_numbered_from_their_own_first_session(sync, tmp_path):
    expected = {
        "Kagu_2026-12-01_1": 1,
        "Kagu_2026-12-03_1": 3,
        "Kagu_2026-12-03_2": 3,
        "Llama_2026-12-10_1": 1,
        "Llama_2026-12-19_1": 10,
    }
    sync.registered.update(Kagu=None, Llama=None)
    for dataset in expected:
        _write_session(tmp_path, dataset, day=99)

    sync.sync_days(tmp_path)

    assert {dataset: _read_day(tmp_path, dataset) for dataset in expected} == expected


def test_new_mouse_keeps_its_numbering_once_in_the_database(sync, tmp_path):
    """A later run, counting from the stored first session, must not reuse a day."""
    sync.registered.update(Kagu=None, Llama=None)
    _write_session(tmp_path, "Kagu_2026-12-01_1", day=99)
    _write_session(tmp_path, "Llama_2026-12-10_1", day=99)
    sync.sync_days(tmp_path)
    first_day = _read_day(tmp_path, "Llama_2026-12-10_1")

    # Ingest stores the session and moves its file before the next run.
    (tmp_path / "Llama_2026-12-10_1.npy").unlink()
    sync.registered["Llama"] = datetime.date(2026, 12, 10)
    _write_session(tmp_path, "Llama_2026-12-19_1", day=99)
    sync.sync_days(tmp_path)

    assert first_day == 1
    assert _read_day(tmp_path, "Llama_2026-12-19_1") == 10


def test_other_database_errors_still_propagate(sync, tmp_path, monkeypatch):
    sync.registered["Kagu"] = None
    _write_session(tmp_path, "Kagu_2026-12-14_1", day=1)
    monkeypatch.setattr(
        FakeMouseQuery, "get_starting_date", MagicMock(side_effect=ConnectionError)
    )

    with pytest.raises(ConnectionError):
        sync.sync_days(tmp_path)


def test_uncaught_exception_is_logged_with_traceback(monkeypatch, caplog):
    # configure_runtime() replaces the hook; restore the original afterwards.
    monkeypatch.setattr(sys, "excepthook", sys.excepthook)
    logger = logging.getLogger("test_uncaught_exception")
    monkeypatch.setattr(
        sys.modules["vr4mice.utils.logger"].Logger, "get_logger", lambda: logger
    )
    bootstrap = _load("bootstrap_under_test", PACKAGE / "utils" / "bootstrap.py")
    bootstrap.configure_runtime()

    try:
        raise KeyError(".npy")
    except KeyError:
        sys.excepthook(*sys.exc_info())

    assert "Traceback (most recent call last)" in caplog.text
    assert "KeyError: '.npy'" in caplog.text
