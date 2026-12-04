"""Deterministic conflict resolution engine implementing rules R1-R14."""

from __future__ import annotations

import uuid
from datetime import date, datetime, timezone
from typing import Callable

from memorymesh.dependencies import DependencyManager
from memorymesh.models import (
    Claim,
    DecisionLog,
    Edge,
    EngineConfig,
    EngineResult,
    Memory,
    Source,
    Support,
)
from memorymesh.normalize import (
    is_less_precise_version,
    is_more_precise_version,
    normalize_context,
    normalize_entity,
    normalize_value,
    values_equal,
)
from memorymesh.registry import DEFAULT_REGISTRY, AttributeRegistry
from memorymesh.store import MemoryStore


class ConflictEngine:
    """Deterministic rule engine deciding claim resolution actions under rules R1-R14."""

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
        self.deps = DependencyManager(store=store, registry=registry)
        self._today_fn = today_fn

    @staticmethod
    def _new_id() -> str:
        return uuid.uuid4().hex[:12]

    @staticmethod
    def _corroborate(old_conf: float, score: float) -> float:
        return 1.0 - (1.0 - old_conf) * (1.0 - score)

    @staticmethod
    def _covers(mem: Memory, d: date) -> bool:
        return mem.valid_from <= d and (mem.valid_to is None or d < mem.valid_to)

    @staticmethod
    def _close_memory(mem: Memory, close_date: date) -> None:
        mem.valid_to = close_date
        if close_date == mem.valid_from:
            mem.status = "superseded"
        else:
            mem.status = "historical"

    def _log(
        self,
        *,
        claim: Claim,
        action: str,
        compared_ids: list[str],
        scores: dict[str, object],
        rule_id: str,
        explanation: str,
        now: datetime,
    ) -> DecisionLog:
        entry = DecisionLog(
            claim=claim.model_dump(mode="json"),
            action=action,
            compared_memory_ids=compared_ids,
            scores=scores,
            rule_id=rule_id,
            explanation=explanation,
            timestamp=now,
        )
        entry.id = self.store.append_decision_log(entry)
        return entry

    def _record_support(
        self,
        *,
        memory_id: str,
        source_id: str,
        score: float,
        claim: Claim,
        now: datetime,
    ) -> None:
        self.store.insert_support(
            Support(
                memory_id=memory_id,
                source_id=source_id,
                score=score,
                raw_text=claim.raw_text,
                claim_date=claim.valid_from,
                recorded_at=now,
            )
        )

    def _create_memory(
        self,
        *,
        entity: str,
        attribute: str,
        value: str,
        context: dict[str, str],
        valid_from: date,
        valid_to: date | None,
        confidence: float,
        status: str,
        now: datetime,
    ) -> Memory:
        mem = Memory(
            id=self._new_id(),
            entity=entity,
            attribute=attribute,
            value=value,
            context=context,
            valid_from=valid_from,
            valid_to=valid_to,
            recorded_at=now,
            confidence=confidence,
            status=status,  # type: ignore[arg-type]
        )
        self.store.insert_memory(mem)
        return mem

    def _reinforce_memory(
        self,
        *,
        mem: Memory,
        source: Source,
        score: float,
        claim: Claim,
        now: datetime,
    ) -> tuple[bool, float]:
        """Record support and update confidence only if source is new to this memory."""
        supports = self.store.get_supports(mem.id)
        known_sources = {s.source_id for s in supports}
        old_conf = mem.confidence
        self._record_support(
            memory_id=mem.id,
            source_id=source.id,
            score=score,
            claim=claim,
            now=now,
        )
        is_new_source = source.id not in known_sources
        if is_new_source:
            mem.confidence = self._corroborate(old_conf, score)
            self.store.update_memory(mem)
        return is_new_source, old_conf

    def _promote_or_replace_with_memory(
        self,
        *,
        incoming_mem: Memory,
        scope_accepted: list[Memory],
        action_name: str,
        rule_id: str,
        claim: Claim,
        now: datetime,
    ) -> tuple[DecisionLog, list[str]]:
        """Promote a pending memory via REPLACE at its own valid_from."""
        covering_targets = [m for m in scope_accepted if self._covers(m, incoming_mem.valid_from)]
        target = covering_targets[0] if covering_targets else None
        later = [
            m
            for m in scope_accepted
            if m.valid_from > incoming_mem.valid_from and (target is None or m.id != target.id)
        ]
        later.sort(key=lambda m: m.valid_from)
        next_mem = later[0] if later else None

        flagged: list[str] = []
        compared_ids: list[str] = [incoming_mem.id]
        scores: dict[str, object] = {"promoted_confidence": incoming_mem.confidence}

        if target is not None:
            compared_ids.append(target.id)
            scores["replaced_confidence"] = target.confidence
            self._close_memory(target, incoming_mem.valid_from)
            self.store.update_memory(target)
            self.store.insert_edge(
                Edge(from_id=incoming_mem.id, to_id=target.id, type="SUPERSEDES")
            )
            flagged = self.deps.flag_dependents(target, action="REPLACE")

        incoming_mem.valid_to = next_mem.valid_from if next_mem else None
        incoming_mem.status = "historical" if incoming_mem.valid_to is not None else "active"
        self.store.update_memory(incoming_mem)

        explanation = (
            f"Promoted pending memory {incoming_mem.id} ({incoming_mem.value}) "
            f"from {incoming_mem.valid_from.isoformat()}"
        )
        if target is not None:
            explanation += f", replacing {target.id} ({target.value})"
        log = self._log(
            claim=claim,
            action=action_name,
            compared_ids=compared_ids,
            scores=scores,
            rule_id=rule_id,
            explanation=explanation,
            now=now,
        )
        return log, flagged

    def process_claim(self, claim: Claim, today: date | None = None) -> EngineResult:
        """Evaluate an incoming Claim against memory using rules R1-R14 in one transaction."""
        with self.store.transaction():
            now = datetime.now(timezone.utc)
            ref_today = today or self._today_fn()

            entity = normalize_entity(claim.entity)
            attribute = self.registry.normalize_attribute(claim.attribute)
            value = normalize_value(claim.value)
            context = normalize_context(claim.context)
            source = self.store.get_source(claim.source_id) if claim.source_id else None

            # R1: Missing fields, unknown source, invalid certainty, or future valid_from
            if (
                not entity
                or not attribute
                or not value
                or source is None
                or not (0.0 <= claim.certainty <= 1.0)
                or claim.valid_from > ref_today
            ):
                reasons: list[str] = []
                if not entity:
                    reasons.append("missing entity")
                if not attribute:
                    reasons.append("missing attribute")
                if not value:
                    reasons.append("missing value")
                if source is None:
                    reasons.append(f"unknown source '{claim.source_id}'")
                if not (0.0 <= claim.certainty <= 1.0):
                    reasons.append("certainty out of [0, 1]")
                if claim.valid_from > ref_today:
                    reasons.append(f"valid_from {claim.valid_from} is after {ref_today}")
                log = self._log(
                    claim=claim,
                    action="REJECT",
                    compared_ids=[],
                    scores={"certainty": claim.certainty},
                    rule_id="R1",
                    explanation=f"Rejected claim under R1: {', '.join(reasons)}.",
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=None, flagged_memory_ids=[])

            score = source.trust * claim.certainty
            multi_valued = self.registry.is_multi_valued(attribute)

            all_ea = self.store.list_memories(entity=entity, attribute=attribute)
            scope_all = [m for m in all_ea if normalize_context(m.context) == context]
            scope_accepted = [m for m in scope_all if m.status in ("active", "historical")]
            scope_accepted.sort(key=lambda m: (m.valid_from, m.recorded_at))
            scope_pending = [m for m in scope_all if m.status == "pending"]
            covering_targets = [m for m in scope_accepted if self._covers(m, claim.valid_from)]

            # R2: Retract
            if claim.operation == "retract":
                matching = [m for m in covering_targets if values_equal(m.value, value)]
                if matching and score >= matching[0].confidence - self.config.margin:
                    target = matching[0]
                    self._close_memory(target, claim.valid_from)
                    self.store.update_memory(target)
                    self._record_support(
                        memory_id=target.id,
                        source_id=source.id,
                        score=score,
                        claim=claim,
                        now=now,
                    )
                    flagged = self.deps.flag_dependents(target, action="RETRACT")
                    log = self._log(
                        claim=claim,
                        action="RETRACT",
                        compared_ids=[target.id],
                        scores={"claim_score": score, "target_confidence": target.confidence},
                        rule_id="R2",
                        explanation=(
                            f"Retracted {entity}.{attribute}={target.value} at "
                            f"{claim.valid_from.isoformat()} (score {score:.2f} >= "
                            f"{target.confidence - self.config.margin:.2f})."
                        ),
                        now=now,
                    )
                    return EngineResult(
                        decisions=[log], primary_memory=target, flagged_memory_ids=flagged
                    )

                compared = [matching[0].id] if matching else []
                scores_map: dict[str, object] = {"claim_score": score}
                if matching:
                    scores_map["target_confidence"] = matching[0].confidence
                log = self._log(
                    claim=claim,
                    action="REJECT",
                    compared_ids=compared,
                    scores=scores_map,
                    rule_id="R2",
                    explanation=(
                        "Retraction rejected: no matching accepted value covers this date or "
                        "claim score is below confidence - margin."
                    ),
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=None, flagged_memory_ids=[])

            # R3: Same scope and same value as target or pending memory -> REINFORCE
            same_target = next((m for m in covering_targets if values_equal(m.value, value)), None)
            same_pending = next((m for m in scope_pending if values_equal(m.value, value)), None)
            reinforce_target = same_target or same_pending
            if reinforce_target is not None:
                is_new_src, old_conf = self._reinforce_memory(
                    mem=reinforce_target,
                    source=source,
                    score=score,
                    claim=claim,
                    now=now,
                )
                if reinforce_target.status == "active" and claim.depends_on:
                    self.deps.link_dependencies(reinforce_target, claim.depends_on)
                log_r3 = self._log(
                    claim=claim,
                    action="REINFORCE",
                    compared_ids=[reinforce_target.id],
                    scores={
                        "claim_score": score,
                        "old_confidence": old_conf,
                        "new_confidence": reinforce_target.confidence,
                        "new_source": is_new_src,
                    },
                    rule_id="R3",
                    explanation=(
                        f"Reinforced {reinforce_target.status} memory {reinforce_target.id} "
                        f"({entity}.{attribute}={reinforce_target.value}); "
                        + (
                            f"confidence {old_conf:.2f} -> {reinforce_target.confidence:.2f}."
                            if is_new_src
                            else (
                                f"repeat source '{source.id}', "
                                f"confidence unchanged at {old_conf:.2f}."
                            )
                        )
                    ),
                    now=now,
                )
                decisions = [log_r3]
                flagged: list[str] = []

                # Check Promotion if reinforced memory is pending
                if reinforce_target.status == "pending":
                    supports = self.store.get_supports(reinforce_target.id)
                    distinct_sources = {s.source_id for s in supports}
                    active_or_covering = [
                        m for m in scope_accepted if self._covers(m, reinforce_target.valid_from)
                    ]
                    ref_target = active_or_covering[0] if active_or_covering else None
                    threshold = (
                        ref_target.confidence - self.config.margin
                        if ref_target is not None
                        else 0.0
                    )
                    if (
                        len(distinct_sources) >= self.config.promotion_min_sources
                        and reinforce_target.confidence >= threshold
                    ):
                        promo_log, flagged = self._promote_or_replace_with_memory(
                            incoming_mem=reinforce_target,
                            scope_accepted=scope_accepted,
                            action_name="PROMOTE",
                            rule_id="PROMOTE",
                            claim=claim,
                            now=now,
                        )
                        decisions.append(promo_log)

                return EngineResult(
                    decisions=decisions,
                    primary_memory=reinforce_target,
                    flagged_memory_ids=flagged,
                )

            # R4: No memory for this entity + attribute -> ADD
            if not all_ea:
                new_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=None,
                    confidence=score,
                    status="active",
                    now=now,
                )
                self._record_support(
                    memory_id=new_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                self.deps.link_dependencies(new_mem, claim.depends_on)
                note = (
                    " (unverified: below reject_below)" if score < self.config.reject_below else ""
                )
                log = self._log(
                    claim=claim,
                    action="ADD",
                    compared_ids=[],
                    scores={"claim_score": score},
                    rule_id="R4",
                    explanation=(
                        f"Added new memory {new_mem.id} for {entity}.{attribute}={value} "
                        f"from {claim.valid_from.isoformat()}{note}."
                    ),
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=new_mem, flagged_memory_ids=[])

            # R5: Entity + attribute exists, but only under other contexts -> COEXIST
            has_other_context = any(
                normalize_context(m.context) != context and m.status in ("active", "historical")
                for m in all_ea
            )
            has_this_context = any(
                m.status in ("active", "historical", "pending") for m in scope_all
            )
            if has_other_context and not has_this_context:
                new_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=None,
                    confidence=score,
                    status="active",
                    now=now,
                )
                self._record_support(
                    memory_id=new_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                other_active = [
                    m
                    for m in all_ea
                    if normalize_context(m.context) != context and m.status == "active"
                ]
                for other in other_active:
                    self.store.insert_edge(
                        Edge(from_id=new_mem.id, to_id=other.id, type="COEXISTS_WITH")
                    )
                self.deps.link_dependencies(new_mem, claim.depends_on)
                log = self._log(
                    claim=claim,
                    action="COEXIST",
                    compared_ids=[o.id for o in other_active],
                    scores={"claim_score": score},
                    rule_id="R5",
                    explanation=(
                        f"Coexisting memory {new_mem.id} for {entity}.{attribute}={value} "
                        f"under new context {context}."
                    ),
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=new_mem, flagged_memory_ids=[])

            # R6: Multi-valued attribute with a new value -> COEXIST
            if multi_valued:
                same_val_later = [
                    m
                    for m in scope_accepted
                    if values_equal(m.value, value) and m.valid_from > claim.valid_from
                ]
                same_val_later.sort(key=lambda m: m.valid_from)
                valid_to = same_val_later[0].valid_from if same_val_later else None
                new_status = "historical" if valid_to is not None else "active"
                new_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=valid_to,
                    confidence=score,
                    status=new_status,
                    now=now,
                )
                self._record_support(
                    memory_id=new_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                peers = [m for m in scope_accepted if m.status == "active" and m.id != new_mem.id]
                for peer in peers:
                    self.store.insert_edge(
                        Edge(from_id=new_mem.id, to_id=peer.id, type="COEXISTS_WITH")
                    )
                if new_status == "active":
                    self.deps.link_dependencies(new_mem, claim.depends_on)
                log = self._log(
                    claim=claim,
                    action="COEXIST",
                    compared_ids=[p.id for p in peers],
                    scores={"claim_score": score},
                    rule_id="R6",
                    explanation=(
                        f"Added multi-valued coexisting item {new_mem.id} for "
                        f"{entity}.{attribute}={value}."
                    ),
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=new_mem, flagged_memory_ids=[])

            # Single-valued conflict resolution (R7 - R14)
            target = covering_targets[0] if covering_targets else None
            later_accepted = [m for m in scope_accepted if m.valid_from > claim.valid_from]
            next_mem = later_accepted[0] if later_accepted else None
            conflicts = any(not values_equal(m.value, value) for m in scope_accepted)
            conflict_ref = (
                target
                if target is not None
                else (
                    next((m for m in reversed(scope_accepted) if m.status == "active"), None)
                    or (scope_accepted[-1] if scope_accepted else None)
                )
            )

            # R7: Claim conflicts and score < REJECT_BELOW -> REJECT (store rejected + CONTRADICTS)
            if conflicts and score < self.config.reject_below:
                rej_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=None,
                    confidence=score,
                    status="rejected",
                    now=now,
                )
                self._record_support(
                    memory_id=rej_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                compared = [conflict_ref.id] if conflict_ref is not None else []
                if conflict_ref is not None:
                    self.store.insert_edge(
                        Edge(from_id=rej_mem.id, to_id=conflict_ref.id, type="CONTRADICTS")
                    )
                log = self._log(
                    claim=claim,
                    action="REJECT",
                    compared_ids=compared,
                    scores={
                        "claim_score": score,
                        "reject_below": self.config.reject_below,
                        "target_confidence": conflict_ref.confidence if conflict_ref else None,
                    },
                    rule_id="R7",
                    explanation=(
                        f"Rejected conflicting claim {entity}.{attribute}={value} "
                        f"(score {score:.2f} < {self.config.reject_below:.2f})."
                    ),
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=rej_mem, flagged_memory_ids=[])

            # R8: Claim is a less precise form of the target -> REINFORCE target
            if target is not None and is_less_precise_version(value, target.value):
                is_new_src, old_conf = self._reinforce_memory(
                    mem=target,
                    source=source,
                    score=score,
                    claim=claim,
                    now=now,
                )
                log = self._log(
                    claim=claim,
                    action="REINFORCE",
                    compared_ids=[target.id],
                    scores={
                        "claim_score": score,
                        "old_confidence": old_conf,
                        "new_confidence": target.confidence,
                        "new_source": is_new_src,
                    },
                    rule_id="R8",
                    explanation=(
                        f"Claim value '{value}' is less precise than target '{target.value}'; "
                        f"reinforced target {target.id} "
                        f"({old_conf:.2f} -> {target.confidence:.2f})."
                    ),
                    now=now,
                )
                return EngineResult(decisions=[log], primary_memory=target, flagged_memory_ids=[])

            # R9: Claim conflicts and score < target confidence - MARGIN -> DISPUTE
            if (
                target is not None
                and not values_equal(value, target.value)
                and score < target.confidence - self.config.margin
            ):
                pending_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=None,
                    confidence=score,
                    status="pending",
                    now=now,
                )
                self._record_support(
                    memory_id=pending_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                log = self._log(
                    claim=claim,
                    action="DISPUTE",
                    compared_ids=[target.id],
                    scores={"claim_score": score, "target_confidence": target.confidence},
                    rule_id="R9",
                    explanation=(
                        f"Stored {pending_mem.id} ({value}) as pending dispute against "
                        f"{target.id} ({target.value}): score {score:.2f} < "
                        f"{target.confidence - self.config.margin:.2f}."
                    ),
                    now=now,
                )
                return EngineResult(
                    decisions=[log], primary_memory=pending_mem, flagged_memory_ids=[]
                )

            # R10: Target exists and claim is a more precise version by dot segments -> MODIFY
            if target is not None and is_more_precise_version(value, target.value):
                target_supports = self.store.get_supports(target.id)
                target_sources = {s.source_id for s in target_supports}
                if source.id not in target_sources:
                    new_conf = self._corroborate(target.confidence, score)
                else:
                    new_conf = max(target.confidence, score)

                self._close_memory(target, claim.valid_from)
                self.store.update_memory(target)

                valid_to = next_mem.valid_from if next_mem else None
                new_status = "historical" if valid_to is not None else "active"
                refined_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=valid_to,
                    confidence=new_conf,
                    status=new_status,
                    now=now,
                )
                # Carry prior provenance forward plus the new refining support
                for sup in target_supports:
                    self.store.insert_support(
                        Support(
                            memory_id=refined_mem.id,
                            source_id=sup.source_id,
                            score=sup.score,
                            raw_text=sup.raw_text,
                            claim_date=sup.claim_date,
                            recorded_at=sup.recorded_at,
                        )
                    )
                self._record_support(
                    memory_id=refined_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                self.store.insert_edge(
                    Edge(from_id=refined_mem.id, to_id=target.id, type="REFINES")
                )
                self.deps.migrate_dependencies_on_modify(old_id=target.id, new_id=refined_mem.id)
                if new_status == "active":
                    self.deps.link_dependencies(refined_mem, claim.depends_on)
                log = self._log(
                    claim=claim,
                    action="MODIFY",
                    compared_ids=[target.id],
                    scores={
                        "claim_score": score,
                        "old_confidence": target.confidence,
                        "new_confidence": new_conf,
                    },
                    rule_id="R10",
                    explanation=(
                        f"Refined {target.value} -> {value} as {refined_mem.id} "
                        f"(confidence {new_conf:.2f}); dependency edges migrated without flagging."
                    ),
                    now=now,
                )
                return EngineResult(
                    decisions=[log], primary_memory=refined_mem, flagged_memory_ids=[]
                )

            # R11: Same valid_from and score <= target.confidence + MARGIN -> DISPUTE
            if (
                target is not None
                and claim.valid_from == target.valid_from
                and score <= target.confidence + self.config.margin
            ):
                pending_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=None,
                    confidence=score,
                    status="pending",
                    now=now,
                )
                self._record_support(
                    memory_id=pending_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                log = self._log(
                    claim=claim,
                    action="DISPUTE",
                    compared_ids=[target.id],
                    scores={"claim_score": score, "target_confidence": target.confidence},
                    rule_id="R11",
                    explanation=(
                        f"Same-date conflict on {claim.valid_from.isoformat()} with "
                        f"score {score:.2f} <= {target.confidence + self.config.margin:.2f}; "
                        f"stored {pending_mem.id} as pending."
                    ),
                    now=now,
                )
                return EngineResult(
                    decisions=[log], primary_memory=pending_mem, flagged_memory_ids=[]
                )

            # R12: Later accepted memory exists or history starts after claim date -> BACKFILL
            if next_mem is not None:
                compared_ids: list[str] = [next_mem.id]
                if target is not None:
                    compared_ids.append(target.id)
                    self._close_memory(target, claim.valid_from)
                    self.store.update_memory(target)
                backfill_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=next_mem.valid_from,
                    confidence=score,
                    status="historical",
                    now=now,
                )
                self._record_support(
                    memory_id=backfill_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                log = self._log(
                    claim=claim,
                    action="BACKFILL",
                    compared_ids=compared_ids,
                    scores={"claim_score": score},
                    rule_id="R12",
                    explanation=(
                        f"Backfilled historical memory {backfill_mem.id} ({value}) for "
                        f"[{claim.valid_from.isoformat()}, {next_mem.valid_from.isoformat()})."
                    ),
                    now=now,
                )
                return EngineResult(
                    decisions=[log], primary_memory=backfill_mem, flagged_memory_ids=[]
                )

            # R13: Otherwise, if a target exists -> REPLACE
            if target is not None:
                self._close_memory(target, claim.valid_from)
                self.store.update_memory(target)
                new_mem = self._create_memory(
                    entity=entity,
                    attribute=attribute,
                    value=value,
                    context=context,
                    valid_from=claim.valid_from,
                    valid_to=None,
                    confidence=score,
                    status="active",
                    now=now,
                )
                self._record_support(
                    memory_id=new_mem.id,
                    source_id=source.id,
                    score=score,
                    claim=claim,
                    now=now,
                )
                self.store.insert_edge(Edge(from_id=new_mem.id, to_id=target.id, type="SUPERSEDES"))
                flagged = self.deps.flag_dependents(target, action="REPLACE")
                self.deps.link_dependencies(new_mem, claim.depends_on)
                log = self._log(
                    claim=claim,
                    action="REPLACE",
                    compared_ids=[target.id],
                    scores={"claim_score": score, "target_confidence": target.confidence},
                    rule_id="R13",
                    explanation=(
                        f"Replaced {target.id} ({target.value}, status={target.status}) with "
                        f"{new_mem.id} ({value}) from {claim.valid_from.isoformat()}."
                    ),
                    now=now,
                )
                return EngineResult(
                    decisions=[log], primary_memory=new_mem, flagged_memory_ids=flagged
                )

            # R14: No target (e.g. value was retracted earlier) -> ADD
            new_mem = self._create_memory(
                entity=entity,
                attribute=attribute,
                value=value,
                context=context,
                valid_from=claim.valid_from,
                valid_to=None,
                confidence=score,
                status="active",
                now=now,
            )
            self._record_support(
                memory_id=new_mem.id,
                source_id=source.id,
                score=score,
                claim=claim,
                now=now,
            )
            self.deps.link_dependencies(new_mem, claim.depends_on)
            log = self._log(
                claim=claim,
                action="ADD",
                compared_ids=[],
                scores={"claim_score": score},
                rule_id="R14",
                explanation=(
                    f"Added {new_mem.id} ({entity}.{attribute}={value}) after prior "
                    f"closed/retracted history from {claim.valid_from.isoformat()}."
                ),
                now=now,
            )
            return EngineResult(decisions=[log], primary_memory=new_mem, flagged_memory_ids=[])

    def accept_pending(self, memory_id: str, note: str = "") -> EngineResult:
        """Human decision accepting a pending dispute and promoting it via REPLACE."""
        with self.store.transaction():
            now = datetime.now(timezone.utc)
            pending_mem = self.store.get_memory(memory_id)
            if pending_mem is None or pending_mem.status != "pending":
                raise ValueError(f"Memory '{memory_id}' is not pending.")
            scope_all = self.store.list_memories(
                entity=pending_mem.entity,
                attribute=pending_mem.attribute,
                context=pending_mem.context,
            )
            scope_accepted = [m for m in scope_all if m.status in ("active", "historical")]
            scope_accepted.sort(key=lambda m: (m.valid_from, m.recorded_at))
            synthetic_claim = Claim(
                entity=pending_mem.entity,
                attribute=pending_mem.attribute,
                value=pending_mem.value,
                context=pending_mem.context,
                valid_from=pending_mem.valid_from,
                source_id="human_review",
                certainty=1.0,
                raw_text=note,
            )
            log, flagged = self._promote_or_replace_with_memory(
                incoming_mem=pending_mem,
                scope_accepted=scope_accepted,
                action_name="HUMAN_ACCEPT",
                rule_id="HUMAN",
                claim=synthetic_claim,
                now=now,
            )
            return EngineResult(
                decisions=[log], primary_memory=pending_mem, flagged_memory_ids=flagged
            )

    def reject_pending(self, memory_id: str, note: str = "") -> EngineResult:
        """Human decision rejecting a pending dispute."""
        with self.store.transaction():
            now = datetime.now(timezone.utc)
            pending_mem = self.store.get_memory(memory_id)
            if pending_mem is None or pending_mem.status != "pending":
                raise ValueError(f"Memory '{memory_id}' is not pending.")
            pending_mem.status = "rejected"
            self.store.update_memory(pending_mem)

            active_peers = self.store.list_memories(
                entity=pending_mem.entity,
                attribute=pending_mem.attribute,
                context=pending_mem.context,
                statuses=("active",),
            )
            compared = [p.id for p in active_peers]
            for peer in active_peers:
                self.store.insert_edge(
                    Edge(from_id=pending_mem.id, to_id=peer.id, type="CONTRADICTS")
                )

            synthetic_claim = Claim(
                entity=pending_mem.entity,
                attribute=pending_mem.attribute,
                value=pending_mem.value,
                context=pending_mem.context,
                valid_from=pending_mem.valid_from,
                source_id="human_review",
                certainty=1.0,
                raw_text=note,
            )
            log = self._log(
                claim=synthetic_claim,
                action="HUMAN_REJECT",
                compared_ids=[pending_mem.id, *compared],
                scores={"confidence": pending_mem.confidence},
                rule_id="HUMAN",
                explanation=(
                    f"Human reviewer rejected pending dispute {pending_mem.id} "
                    f"({pending_mem.entity}.{pending_mem.attribute}={pending_mem.value})."
                    + (f" Note: {note}" if note else "")
                ),
                now=now,
            )
            return EngineResult(decisions=[log], primary_memory=pending_mem, flagged_memory_ids=[])
