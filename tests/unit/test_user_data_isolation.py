"""Guards that a test run never touches the user's real app data."""

import logging
import os
from pathlib import Path

from thm_gimp_toolset.plugin.prompt_history_store import PromptHistoryStore
from thm_gimp_toolset.utils.logging_setup import get_logger


def _is_under(path, directory):
    return Path(path).resolve().is_relative_to(directory.resolve())


def test_all_project_log_files_are_under_user_data_dir(user_data_dir):
    get_logger("tests.user_data_isolation")
    # Handlers on the null device write nothing, so they can't touch user data.
    null_device = os.path.abspath(os.devnull)
    log_files = [
        (name, type(handler).__name__, handler.baseFilename)
        for name, logger in logging.Logger.manager.loggerDict.items()
        if name.startswith("thm_gimp_toolset.") and isinstance(logger, logging.Logger)
        for handler in logger.handlers
        if isinstance(handler, logging.FileHandler) and handler.baseFilename != null_device
    ]
    assert log_files
    outside = [entry for entry in log_files if not _is_under(entry[2], user_data_dir)]
    assert not outside, f"log files outside {user_data_dir}: {outside}"


def test_default_prompt_history_path_is_under_user_data_dir(user_data_dir):
    store = PromptHistoryStore(tool_key="isolation_check", primary_field="value")
    assert _is_under(store._history_path, user_data_dir)
