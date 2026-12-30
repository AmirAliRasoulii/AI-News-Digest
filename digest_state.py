"""Durable, atomic per-article state for AI News Digest."""

import json
import os
import tempfile

STATE_VERSION = 1
VALID_STATUSES = {"rejected", "pending_delivery", "delivered", "expired"}


def empty_state():
    return {"version": STATE_VERSION, "entries": {}}


def load_state(path):
    if not os.path.exists(path):
        return empty_state()
    try:
        with open(path, "r", encoding="utf-8") as handle:
            state = json.load(handle)
    except (OSError, UnicodeError, json.JSONDecodeError):
        raise RuntimeError(f"State file is unreadable or invalid JSON: {os.path.basename(path)}") from None
    if not isinstance(state, dict) or set(state) != {"version", "entries"}:
        raise RuntimeError("State file has an invalid root structure")
    if state.get("version") != STATE_VERSION or not isinstance(state.get("entries"), dict):
        raise RuntimeError("State file version or entries structure is unsupported")
    for key, entry in state["entries"].items():
        if not isinstance(key, str) or not isinstance(entry, dict):
            raise RuntimeError("State file contains a malformed entry")
        if entry.get("status") not in VALID_STATUSES:
            raise RuntimeError("State file contains an unsupported entry status")
        for required in ("canonical_link", "fingerprint", "input", "created_at", "updated_at"):
            if required not in entry:
                raise RuntimeError("State file contains an incomplete entry")
        if not isinstance(entry["input"], dict):
            raise RuntimeError("State file contains an invalid input snapshot")
        if entry["status"] == "pending_delivery" and not isinstance(entry.get("story"), dict):
            raise RuntimeError("Pending state entry is missing its story")
    return state


def atomic_write_json(path, payload):
    """Write JSON durably via a same-directory temporary file and atomic replace."""
    directory = os.path.dirname(os.path.abspath(path))
    os.makedirs(directory, exist_ok=True)
    prefix = "." + os.path.basename(path) + "."
    fd, temporary = tempfile.mkstemp(prefix=prefix, suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, ensure_ascii=False, sort_keys=True)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temporary, path)
        try:
            dir_fd = os.open(directory, os.O_RDONLY)
            try:
                os.fsync(dir_fd)
            finally:
                os.close(dir_fd)
        except OSError:
            # Directory fsync is not available on every supported filesystem.
            pass
    except Exception:
        try:
            os.unlink(temporary)
        except OSError:
            pass
        raise


def save_state(path, state):
    if not isinstance(state, dict) or state.get("version") != STATE_VERSION:
        raise ValueError("Refusing to persist an invalid state object")
    if not isinstance(state.get("entries"), dict):
        raise ValueError("Refusing to persist malformed state entries")
    atomic_write_json(path, state)
