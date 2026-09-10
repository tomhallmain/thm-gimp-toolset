"""Unit tests for PromptHistoryStore (history file redirected to tmp_path)."""

import json

import pytest

from thm_gimp_toolset.plugin.prompt_history_store import PromptHistoryStore


@pytest.fixture
def store(history_path, fake_clock):
    return PromptHistoryStore(tool_key="text_select", primary_field="text-prompt")


def test_records_and_returns_most_recent_request(store, history_path):
    store.record_request({"text-prompt": "dog", "threshold": 0.3})
    store.record_request({"text-prompt": "horse", "threshold": 0.6})

    assert store.get_most_recent_request() == {"text-prompt": "horse", "threshold": 0.6}
    assert history_path.exists()


def test_values_ordered_by_frequency_then_recency(store):
    for prompt in ["a", "b", "a", "c"]:
        store.record_request({"text-prompt": prompt})

    assert store.get_most_frequent_values() == ["a", "c", "b"]


def test_storage_is_truncated_to_max_entries(history_path, fake_clock):
    store = PromptHistoryStore(
        tool_key="text_select", primary_field="text-prompt", max_storage_entries=3
    )
    for index in range(5):
        store.record_request({"text-prompt": f"prompt {index}"})

    assert store.get_most_frequent_values(limit=10) == ["prompt 4", "prompt 3", "prompt 2"]
    stored = json.loads(history_path.read_text(encoding="utf-8"))
    assert len(stored["tools"]["text_select"]) == 3


def test_migrates_v1_entries(store, history_path):
    v1_entry = {"prompt": "cat", "last_threshold": 0.2, "use_count": 2, "last_used_ts": 5.0}
    history_path.write_text(json.dumps({"tools": {"text_select": [v1_entry]}}), encoding="utf-8")

    assert store.get_most_recent_request() == {"text-prompt": "cat", "threshold": 0.2}


def test_corrupt_file_behaves_as_empty(store, history_path):
    history_path.write_text("{not json", encoding="utf-8")

    assert store.get_most_recent_request() is None
    assert store.get_most_frequent_values() == []


def test_blank_primary_value_is_not_recorded(store):
    store.record_request({"text-prompt": "   "})

    assert store.get_most_recent_request() is None
