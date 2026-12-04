"""Temporal, context-aware retrieval and natural-language query parsing."""

from __future__ import annotations

import calendar
import re
from datetime import date
from typing import Callable

from pydantic import BaseModel, Field

from memorymesh.models import EngineConfig, Memory, Support
from memorymesh.normalize import normalize_context, normalize_entity
from memorymesh.registry import DEFAULT_REGISTRY, AttributeRegistry
from memorymesh.store import MemoryStore

_MONTHS = {
    "january": 1,
    "jan": 1,
    "february": 2,
    "feb": 2,
    "march": 3,
    "mar": 3,
    "april": 4,
    "apr": 4,
    "may": 5,
    "june": 6,
    "jun": 6,
    "july": 7,
    "jul": 7,
    "august": 8,
    "aug": 8,
    "september": 9,
    "sep": 9,
    "sept": 9,
    "october": 10,
    "oct": 10,
    "november": 11,
    "nov": 11,
    "december": 12,
    "dec": 12,
}

_ISO_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2})\b")
_MONTH_YEAR_RE = re.compile(
    r"\b(" + "|".join(_MONTHS.keys()) + r")\s+(\d{4})\b",
    re.IGNORECASE,
)
_CTX_KV_RE = re.compile(r"\b([a-zA-Z_]+)\s*=\s*([a-zA-Z0-9_.-]+)\b")


class ParsedQuestion(BaseModel):
    """Structured query extracted from a natural-language question."""

    entity: str
    attribute: str = "python_version"
    as_of: date | None = None
    context: dict[str, str] = Field(default_factory=dict)
    parser_used: str = "rule_based"


class QueryItem(BaseModel):
    """Single matched memory with its provenance and warnings."""

    memory: Memory
    supports: list[Support]
    warnings: list[str] = Field(default_factory=list)
    effective_confidence: float


class QueryResult(BaseModel):
    """Complete structured answer returned by MemoryRetriever.query."""

    found: bool
    answer: str
    values: list[str] = Field(default_factory=list)
    items: list[QueryItem] = Field(default_factory=list)
    history: list[Memory] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)
    requested_context: dict[str, str] = Field(default_factory=dict)
    effective_context: dict[str, str] = Field(default_factory=dict)
    used_context_fallback: bool = False
    as_of: date | None = None


class MemoryRetriever:
    """Queries MemoryStore with exact-or-general context rules and temporal intervals."""

    def __init__(
        self,
        store: MemoryStore,
        config: EngineConfig | None = None,
        registry: AttributeRegistry = DEFAULT_REGISTRY,
        today_fn: Callable[[], date] = date.today,
    ) -> None:
        self.store = store
        self.config = config or EngineConfig()
        self.registry = registry
        self._today_fn = today_fn

    def _compute_staleness(self, mem: Memory, ref_date: date) -> tuple[bool, float]:
        age_days = max(0, (ref_date - mem.valid_from).days)
        decayed = mem.confidence * (0.5 ** (age_days / self.config.staleness_half_life_days))
        return decayed < self.config.staleness_threshold, decayed

    def _matches_date(self, mem: Memory, as_of: date | None) -> bool:
        if as_of is None:
            return mem.status == "active"
        return (
            mem.status in ("active", "historical")
            and mem.valid_from <= as_of
            and (mem.valid_to is None or as_of < mem.valid_to)
        )

    def query(
        self,
        entity: str,
        attribute: str,
        as_of: date | None = None,
        context: dict[str, str] | None = None,
    ) -> QueryResult:
        """Retrieve accepted memory value(s), provenance, timeline, and warnings."""
        norm_entity = normalize_entity(entity)
        norm_attr = self.registry.normalize_attribute(attribute)
        req_ctx = normalize_context(context)
        ref_date = as_of or self._today_fn()

        if not norm_entity or not norm_attr:
            return QueryResult(
                found=False,
                answer="I don't know",
                requested_context=req_ctx,
                effective_context=req_ctx,
                as_of=as_of,
            )

        all_ea = self.store.list_memories(entity=norm_entity, attribute=norm_attr)
        accepted_ea = [m for m in all_ea if m.status in ("active", "historical")]

        exact_accepted = [m for m in accepted_ea if normalize_context(m.context) == req_ctx]
        exact_matches = [m for m in exact_accepted if self._matches_date(m, as_of)]

        used_fallback = False
        effective_ctx = req_ctx
        matched_memories = exact_matches
        history = exact_accepted

        # Fall back ONLY to general ({}) context if exact non-empty context had no match
        if not matched_memories and req_ctx:
            general_accepted = [m for m in accepted_ea if normalize_context(m.context) == {}]
            general_matches = [m for m in general_accepted if self._matches_date(m, as_of)]
            if general_matches:
                used_fallback = True
                effective_ctx = {}
                matched_memories = general_matches
                history = general_accepted

        if not matched_memories:
            return QueryResult(
                found=False,
                answer="I don't know",
                history=sorted(history, key=lambda m: (m.valid_from, m.recorded_at)),
                requested_context=req_ctx,
                effective_context=effective_ctx,
                used_context_fallback=used_fallback,
                as_of=as_of,
            )

        pending_in_scope = [
            m
            for m in all_ea
            if m.status == "pending" and normalize_context(m.context) == effective_ctx
        ]

        global_warnings: list[str] = []
        if used_fallback:
            global_warnings.append(
                f"Context fallback: no match in {req_ctx}; answered from general context."
            )
        if pending_in_scope:
            vals = ", ".join(p.value for p in pending_in_scope)
            global_warnings.append(f"Pending dispute exists in this scope ({vals}).")

        items: list[QueryItem] = []
        for mem in matched_memories:
            item_warnings: list[str] = []
            is_stale, decayed = self._compute_staleness(mem, ref_date)
            if is_stale:
                item_warnings.append(
                    f"Stale: effective confidence decayed to {decayed:.2f} "
                    f"(< {self.config.staleness_threshold:.2f})."
                )
            if mem.needs_review:
                reason = mem.review_reason or "Upstream dependency changed."
                item_warnings.append(f"Needs review: {reason}")
            if mem.confidence < self.config.reject_below:
                item_warnings.append(
                    f"Unverified: confidence {mem.confidence:.2f} < {self.config.reject_below:.2f}."
                )
            for w in item_warnings:
                if w not in global_warnings:
                    global_warnings.append(w)

            supports = self.store.get_supports(mem.id)
            items.append(
                QueryItem(
                    memory=mem,
                    supports=supports,
                    warnings=item_warnings,
                    effective_confidence=decayed,
                )
            )

        values = [item.memory.value for item in items]
        answer = ", ".join(values)
        sorted_history = sorted(history, key=lambda m: (m.valid_from, m.recorded_at))

        return QueryResult(
            found=True,
            answer=answer,
            values=values,
            items=items,
            history=sorted_history,
            warnings=global_warnings,
            requested_context=req_ctx,
            effective_context=effective_ctx,
            used_context_fallback=used_fallback,
            as_of=as_of,
        )

    def parse_question_rules(self, question: str) -> ParsedQuestion:
        """Deterministically parse a natural-language question into a structured query."""
        text = question.strip()
        lower = text.lower()

        # 1. Extract date (ISO date or Month Year -> last day of month)
        as_of: date | None = None
        iso_match = _ISO_DATE_RE.search(text)
        if iso_match:
            try:
                as_of = date.fromisoformat(iso_match.group(1))
            except ValueError:
                as_of = None
        else:
            my_match = _MONTH_YEAR_RE.search(text)
            if my_match:
                month_num = _MONTHS[my_match.group(1).lower()]
                year_num = int(my_match.group(2))
                last_day = calendar.monthrange(year_num, month_num)[1]
                as_of = date(year_num, month_num, last_day)

        # 2. Extract context
        context: dict[str, str] = {}
        for k, v in _CTX_KV_RE.findall(text):
            context[k.lower()] = v.lower()
        if not context:
            for env_name in ("staging", "production", "prod", "dev", "development", "test"):
                if re.search(rf"\b(?:in|for|on)\s+{env_name}\b", lower):
                    context["environment"] = "production" if env_name == "prod" else env_name
                    break

        # 3. Extract attribute
        attribute = "python_version"
        if any(k in lower for k in ("target python", "target_python")):
            attribute = "target_python"
        elif any(k in lower for k in ("package", "packages", "installed_package", "installed")):
            attribute = "installed_package"
        elif any(k in lower for k in ("owner", "owns", "maintainer", "maintained by")):
            attribute = "owner"
        elif any(k in lower for k in ("status", "state", "health")):
            attribute = "status"
        elif any(
            k in lower for k in ("python", "version", "use", "used", "using", "run", "running")
        ):
            attribute = "python_version"

        # 4. Extract entity: check known entities from store first, longest match first
        known_entities = sorted(
            {m.entity for m in self.store.list_memories()},
            key=len,
            reverse=True,
        )
        entity = ""
        norm_lower = normalize_entity(text)
        for cand in known_entities:
            if cand and cand in norm_lower:
                entity = cand
                break
        if not entity:
            # Fallback patterns for unknown entities like "Server B" or "app.py"
            patterns = [
                r"\b(server[\s_-]+[a-z0-9]+)\b",
                r"\b([a-z0-9_.-]+\.(?:sh|py|js|ts|yaml|yml))\b",
                r"(?:what|which)\s+(?:did|does|is)\s+([a-zA-Z0-9_.-]+(?:\s+[a-zA-Z0-9_.-]+)?)\s+(?:use|have|run|own)",
                r"(?:who\s+owns)\s+([a-zA-Z0-9_.-]+(?:\s+[a-zA-Z0-9_.-]+)?)",
            ]
            for pat in patterns:
                m = re.search(pat, text, re.IGNORECASE)
                if m:
                    entity = normalize_entity(m.group(1))
                    break

        return ParsedQuestion(
            entity=entity,
            attribute=attribute,
            as_of=as_of,
            context=normalize_context(context),
            parser_used="rule_based",
        )

    def answer_question(
        self, question: str, parsed: ParsedQuestion | None = None
    ) -> tuple[ParsedQuestion, QueryResult]:
        """Parse a natural-language question and compose an answer strictly from stored records."""
        pq = parsed or self.parse_question_rules(question)
        result = self.query(
            entity=pq.entity,
            attribute=pq.attribute,
            as_of=pq.as_of,
            context=pq.context or None,
        )
        return pq, result
