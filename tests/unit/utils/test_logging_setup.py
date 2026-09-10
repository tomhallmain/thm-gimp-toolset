"""Unit tests for logging_setup."""

import logging
import os
from datetime import datetime, timedelta

from thm_gimp_toolset.utils.logging_setup import _cleanup_old_logs, get_logger

_LOGGER = logging.getLogger("tests.logging_setup")


def _write_log(log_dir, date):
    path = log_dir / f"thm_gimp_toolset_{date:%Y-%m-%d}.log"
    path.write_text("")
    return path


def test_cleanup_leaves_ten_or_fewer_files(tmp_path):
    now = datetime.now()
    old = [_write_log(tmp_path, now - timedelta(days=40 + i)) for i in range(10)]

    _cleanup_old_logs(tmp_path, _LOGGER)

    assert all(path.exists() for path in old)


def test_cleanup_deletes_only_files_older_than_30_days(tmp_path):
    now = datetime.now()
    old = [_write_log(tmp_path, now - timedelta(days=40 + i)) for i in range(6)]
    recent = [_write_log(tmp_path, now - timedelta(days=i)) for i in range(6)]

    _cleanup_old_logs(tmp_path, _LOGGER)

    assert not any(path.exists() for path in old)
    assert all(path.exists() for path in recent)


def test_cleanup_uses_mtime_when_name_has_no_date(tmp_path):
    now = datetime.now()
    recent = [_write_log(tmp_path, now - timedelta(days=i)) for i in range(10)]
    undated_old = tmp_path / "thm_gimp_toolset_undated.log"
    undated_old.write_text("")
    old_time = (now - timedelta(days=40)).timestamp()
    os.utime(undated_old, (old_time, old_time))
    undated_new = tmp_path / "thm_gimp_toolset_current.log"
    undated_new.write_text("")

    _cleanup_old_logs(tmp_path, _LOGGER)

    assert not undated_old.exists()
    assert undated_new.exists()
    assert all(path.exists() for path in recent)


def test_get_logger_is_idempotent_and_does_not_propagate():
    first = get_logger("tests.logging_setup.idempotent")
    handlers = list(first.handlers)

    second = get_logger("tests.logging_setup.idempotent")

    assert second is first
    assert second.handlers == handlers
    assert first.propagate is False
