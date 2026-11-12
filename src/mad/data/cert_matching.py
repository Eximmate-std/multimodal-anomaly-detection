"""Shared normalization and validation helpers for CERT event identifiers."""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any


def normalize_source(value: Any) -> str:
    """Normalize a CERT modality name without changing its meaning."""
    if value is None:
        return ""
    return str(value).strip().lower()


def normalize_event_id(value: Any) -> str:
    """Normalize CERT IDs for matching while preserving original IDs elsewhere.

    CERT raw/detail files store IDs in braces and uppercase; the audit matching
    table stores the same IDs without braces and in lowercase.
    """
    if value is None:
        return ""
    normalized = str(value).strip()
    if normalized.startswith("{") and normalized.endswith("}"):
        normalized = normalized[1:-1]
    return normalized.strip().lower()


def make_composite_key(source: Any, event_id: Any) -> tuple[str, str]:
    """Return the canonical (source, event_id) matching key."""
    return normalize_source(source), normalize_event_id(event_id)


def duplicate_keys(keys: Iterable[tuple[str, str]]) -> list[tuple[str, str]]:
    """Return duplicate composite keys in first-seen order."""
    seen: set[tuple[str, str]] = set()
    duplicates: list[tuple[str, str]] = []
    reported: set[tuple[str, str]] = set()
    for key in keys:
        if key in seen and key not in reported:
            duplicates.append(key)
            reported.add(key)
        seen.add(key)
    return duplicates
