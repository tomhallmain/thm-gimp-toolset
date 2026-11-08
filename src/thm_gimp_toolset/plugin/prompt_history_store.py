"""
Persistent request history storage for plugin UI defaults.

Stores recent per-tool form requests in user app data so dialogs can
pre-populate values from historical usage.
"""

import json
import os
import time
from pathlib import Path

from ..utils.logging_setup import get_logger
from ..utils.translations import _

logger = get_logger("plugin.prompt_history_store")


class PromptHistoryStore:
    """Manages persistent request history for a specific tool."""

    DEFAULT_MAX_STORAGE_ENTRIES = 100
    DEFAULT_MAX_DISPLAY_ENTRIES = 20

    def __init__(
        self,
        tool_key,
        primary_field,
        max_storage_entries=None,
        max_display_entries=None,
    ):
        self.tool_key = tool_key
        self.primary_field = primary_field
        self.max_storage_entries = (
            max_storage_entries or self.DEFAULT_MAX_STORAGE_ENTRIES
        )
        self.max_display_entries = (
            max_display_entries or self.DEFAULT_MAX_DISPLAY_ENTRIES
        )
        self._history_path = self._get_history_path()

    def _get_history_path(self):
        """Return path to history JSON in user app-data folder."""
        appdata_dir = (
            os.getenv("APPDATA")
            if os.name == "nt"
            else os.path.expanduser("~/.local/share")
        )
        base_dir = Path(appdata_dir) / "thm_gimp_toolset"
        base_dir.mkdir(parents=True, exist_ok=True)
        return base_dir / "prompt_history.json"

    def _load_data(self):
        """Load JSON data from disk, returning default structure on failure."""
        default_data = {"version": 2, "tools": {self.tool_key: []}}
        if not self._history_path.exists():
            return default_data

        try:
            with self._history_path.open("r", encoding="utf-8") as handle:
                data = json.load(handle)
        except Exception as exc:
            logger.warning(_("Failed to read prompt history: {0}").format(exc))
            return default_data

        if not isinstance(data, dict):
            return default_data
        if "tools" not in data or not isinstance(data.get("tools"), dict):
            data["tools"] = {}
        if self.tool_key not in data["tools"] or not isinstance(
            data["tools"].get(self.tool_key), list
        ):
            data["tools"][self.tool_key] = []
        return data

    def _save_data(self, data):
        """Write history JSON atomically."""
        temp_path = self._history_path.with_suffix(".tmp")
        try:
            with temp_path.open("w", encoding="utf-8") as handle:
                json.dump(data, handle, indent=2)
            temp_path.replace(self._history_path)
        except Exception as exc:
            logger.warning(_("Failed to save prompt history: {0}").format(exc))
            try:
                if temp_path.exists():
                    temp_path.unlink()
            except Exception:
                pass

    def _get_entries(self):
        data = self._load_data()
        entries = data["tools"].get(self.tool_key, [])
        return data, self._normalize_entries(entries)

    def _normalize_entries(self, entries):
        """
        Normalize persisted entries to v2 format.

        Supports migration from older text-select format:
        {"prompt", "last_threshold", "use_count", "last_used_ts"}.
        """
        normalized = []
        for raw in entries:
            if not isinstance(raw, dict):
                continue

            # v2 format
            if "primary_value" in raw and isinstance(raw.get("last_request"), dict):
                primary_value = str(raw.get("primary_value", "")).strip()
                if not primary_value:
                    continue
                normalized.append(
                    {
                        "primary_value": primary_value,
                        "last_request": raw.get("last_request", {}),
                        "use_count": int(raw.get("use_count", 0)),
                        "last_used_ts": float(raw.get("last_used_ts", 0.0)),
                    }
                )
                continue

            # v1 text-select format migration
            if "prompt" in raw:
                prompt_value = str(raw.get("prompt", "")).strip()
                if not prompt_value:
                    continue
                normalized.append(
                    {
                        "primary_value": prompt_value,
                        "last_request": {
                            "text-prompt": prompt_value,
                            "threshold": float(raw.get("last_threshold", 0.5)),
                        },
                        "use_count": int(raw.get("use_count", 0)),
                        "last_used_ts": float(raw.get("last_used_ts", 0.0)),
                    }
                )

        return normalized

    def get_most_recent_request(self):
        """Return the last-request dict for the most recent entry, or None."""
        _data, entries = self._get_entries()
        if not entries:
            return None
        sorted_entries = sorted(
            entries, key=lambda item: float(item.get("last_used_ts", 0.0)), reverse=True
        )
        latest = sorted_entries[0]
        request = latest.get("last_request", {})
        if not isinstance(request, dict):
            return None
        return request

    def get_most_frequent_values(self, limit=None):
        """Return primary-field values sorted by frequency, then by recency."""
        _data, entries = self._get_entries()
        sorted_entries = sorted(
            entries,
            key=lambda item: (
                int(item.get("use_count", 0)),
                float(item.get("last_used_ts", 0.0)),
            ),
            reverse=True,
        )
        values = []
        max_items = limit or self.max_display_entries
        for entry in sorted_entries[:max_items]:
            primary_value = str(entry.get("primary_value", "")).strip()
            if primary_value:
                values.append(primary_value)
        return values

    def record_request(self, request_values):
        """Record a request dictionary and maintain bounded history."""
        if not isinstance(request_values, dict):
            return
        primary_value = str(request_values.get(self.primary_field, "")).strip()
        if not primary_value:
            return

        data, entries = self._get_entries()
        now_ts = time.time()
        entry = next(
            (
                item
                for item in entries
                if str(item.get("primary_value", "")).strip() == primary_value
            ),
            None,
        )

        safe_request = dict(request_values)

        if entry is None:
            entries.append(
                {
                    "primary_value": primary_value,
                    "last_request": safe_request,
                    "use_count": 1,
                    "last_used_ts": now_ts,
                }
            )
        else:
            entry["last_request"] = safe_request
            entry["use_count"] = int(entry.get("use_count", 0)) + 1
            entry["last_used_ts"] = now_ts

        # Keep top N entries by frequency and recency.
        entries = sorted(
            entries,
            key=lambda item: (
                int(item.get("use_count", 0)),
                float(item.get("last_used_ts", 0.0)),
            ),
            reverse=True,
        )[: self.max_storage_entries]

        data["version"] = 2
        data["tools"][self.tool_key] = entries
        self._save_data(data)
