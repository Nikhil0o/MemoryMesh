"""Entity, context, and value normalization helpers."""

from __future__ import annotations

import json
import re

_SEPARATOR_RE = re.compile(r"[\s\-_]+")
_VERSION_RE = re.compile(r"^\d+(?:\.\d+)*$")


def normalize_entity(entity: str) -> str:
    """Normalize an entity name so 'Server A', 'server-a', and 'server_a' match."""
    cleaned = entity.strip().lower()
    if not cleaned:
        return ""
    return _SEPARATOR_RE.sub("_", cleaned).strip("_")


def normalize_context(context: dict[str, str] | None) -> dict[str, str]:
    """Return a canonicalized, key-sorted copy of a context dictionary."""
    if not context:
        return {}
    normalized: dict[str, str] = {}
    for key in sorted(context.keys()):
        k = _SEPARATOR_RE.sub("_", str(key).strip().lower()).strip("_")
        v = str(context[key]).strip().lower()
        if k and v:
            normalized[k] = v
    return normalized


def canonical_context_json(context: dict[str, str] | None) -> str:
    """Serialize normalized context to a deterministic JSON string."""
    return json.dumps(normalize_context(context), sort_keys=True, separators=(",", ":"))


def normalize_value(value: str) -> str:
    """Collapse surrounding and internal whitespace in a value string."""
    return re.sub(r"\s+", " ", value.strip())


def values_equal(a: str, b: str) -> bool:
    """Compare two normalized values case-insensitively."""
    return normalize_value(a).lower() == normalize_value(b).lower()


def is_more_precise_version(candidate: str, existing: str) -> bool:
    """Return True if candidate extends existing by dotted segments (e.g. 3.12 -> 3.12.4)."""
    c = normalize_value(candidate)
    e = normalize_value(existing)
    if not (_VERSION_RE.match(c) and _VERSION_RE.match(e)):
        return False
    c_parts = c.split(".")
    e_parts = e.split(".")
    return len(c_parts) > len(e_parts) and c_parts[: len(e_parts)] == e_parts


def is_less_precise_version(candidate: str, existing: str) -> bool:
    """Return True if candidate is a strictly shorter prefix of existing (e.g. 3.12 vs 3.12.4)."""
    return is_more_precise_version(existing, candidate)
