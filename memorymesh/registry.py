"""Attribute registry defining cardinality (single vs multi-valued) and synonyms."""

from __future__ import annotations

import re
from dataclasses import dataclass

_SEP_RE = re.compile(r"[\s\-_]+")


@dataclass(frozen=True)
class AttributeSpec:
    """Canonical attribute definition."""

    name: str
    multi_valued: bool
    synonyms: tuple[str, ...] = ()


DEFAULT_ATTRIBUTES: tuple[AttributeSpec, ...] = (
    AttributeSpec(
        name="python_version",
        multi_valued=False,
        synonyms=("python", "py_version", "python_ver", "runtime_python", "python_runtime"),
    ),
    AttributeSpec(
        name="target_python",
        multi_valued=False,
        synonyms=("target_python_version", "required_python", "python_target"),
    ),
    AttributeSpec(
        name="owner",
        multi_valued=False,
        synonyms=("maintainer", "owned_by", "responsible", "lead"),
    ),
    AttributeSpec(
        name="status",
        multi_valued=False,
        synonyms=("state", "service_status", "health"),
    ),
    AttributeSpec(
        name="installed_package",
        multi_valued=True,
        synonyms=("package", "installed_packages", "dependency_package", "pkg", "pip_package"),
    ),
)


class AttributeRegistry:
    """Registry mapping attribute names and synonyms to canonical specs."""

    def __init__(self, specs: tuple[AttributeSpec, ...] = DEFAULT_ATTRIBUTES) -> None:
        self._specs: dict[str, AttributeSpec] = {}
        self._synonyms: dict[str, str] = {}
        for spec in specs:
            canonical = self._clean_key(spec.name)
            self._specs[canonical] = spec
            self._synonyms[canonical] = canonical
            for syn in spec.synonyms:
                self._synonyms[self._clean_key(syn)] = canonical

    @staticmethod
    def _clean_key(raw: str) -> str:
        return _SEP_RE.sub("_", raw.strip().lower()).strip("_")

    def normalize_attribute(self, attribute: str) -> str:
        """Map an attribute name or synonym to its canonical name."""
        cleaned = self._clean_key(attribute)
        if not cleaned:
            return ""
        return self._synonyms.get(cleaned, cleaned)

    def is_multi_valued(self, attribute: str) -> bool:
        """Return True if the canonical attribute allows multiple concurrent values."""
        canonical = self.normalize_attribute(attribute)
        spec = self._specs.get(canonical)
        return spec.multi_valued if spec is not None else False

    def known_attributes(self) -> list[str]:
        """Return all registered canonical attribute names."""
        return sorted(self._specs.keys())


DEFAULT_REGISTRY = AttributeRegistry()
