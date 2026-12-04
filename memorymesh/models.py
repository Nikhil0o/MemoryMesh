"""Pydantic data models for MemoryMesh."""

from __future__ import annotations

from datetime import date, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

MemoryStatus = Literal[
    "active",
    "historical",
    "pending",
    "rejected",
    "superseded",
    "retired",
]

EdgeType = Literal[
    "SUPERSEDES",
    "REFINES",
    "CONTRADICTS",
    "COEXISTS_WITH",
    "DEPENDS_ON",
]


class DependencyRef(BaseModel):
    """Reference to an entity/attribute/context that a claim depends on."""

    entity: str
    attribute: str
    context: dict[str, str] = Field(default_factory=dict)


class Claim(BaseModel):
    """Incoming structured claim submitted to the conflict engine."""

    entity: str
    attribute: str
    value: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: date
    source_id: str
    certainty: float = 1.0
    operation: Literal["assert", "retract"] = "assert"
    depends_on: list[DependencyRef] = Field(default_factory=list)
    raw_text: str = ""


class Memory(BaseModel):
    """Stored memory node with half-open validity interval [valid_from, valid_to)."""

    id: str
    entity: str
    attribute: str
    value: str
    context: dict[str, str] = Field(default_factory=dict)
    valid_from: date
    valid_to: date | None = None
    recorded_at: datetime
    confidence: float
    status: MemoryStatus
    needs_review: bool = False
    review_reason: str | None = None


class Source(BaseModel):
    """Information source with a configured trust score in [0, 1]."""

    id: str
    name: str
    type: str
    trust: float


class Support(BaseModel):
    """Provenance record linking a source claim to a stored memory."""

    id: int | None = None
    memory_id: str
    source_id: str
    score: float
    raw_text: str = ""
    claim_date: date
    recorded_at: datetime


class Edge(BaseModel):
    """Directed relationship between two memories."""

    id: int | None = None
    from_id: str
    to_id: str
    type: EdgeType


class DecisionLog(BaseModel):
    """Append-only audit record for every conflict engine and review decision."""

    id: int | None = None
    claim: dict[str, Any]
    action: str
    compared_memory_ids: list[str] = Field(default_factory=list)
    scores: dict[str, Any] = Field(default_factory=dict)
    rule_id: str
    explanation: str
    timestamp: datetime


class EngineConfig(BaseModel):
    """Centralized thresholds for conflict resolution and staleness."""

    margin: float = 0.25
    reject_below: float = 0.35
    promotion_min_sources: int = 2
    staleness_half_life_days: float = 365.0
    staleness_threshold: float = 0.5


class EngineResult(BaseModel):
    """Outcome of processing a single claim through the conflict engine."""

    decisions: list[DecisionLog]
    primary_memory: Memory | None = None
    flagged_memory_ids: list[str] = Field(default_factory=list)
