"""Dependency tracking, transitive review flagging, and human resolution."""

from __future__ import annotations

from collections import deque
from datetime import datetime, timezone

from memorymesh.models import DecisionLog, DependencyRef, Edge, Memory
from memorymesh.normalize import normalize_context, normalize_entity
from memorymesh.registry import DEFAULT_REGISTRY, AttributeRegistry
from memorymesh.store import MemoryStore


class DependencyManager:
    """Manages DEPENDS_ON edges, cycle-safe propagation, and human review actions."""

    def __init__(
        self,
        store: MemoryStore,
        registry: AttributeRegistry = DEFAULT_REGISTRY,
    ) -> None:
        self.store = store
        self.registry = registry

    def link_dependencies(self, memory: Memory, depends_on: list[DependencyRef]) -> list[Edge]:
        """Create DEPENDS_ON edges from memory to currently active target memories."""
        if not depends_on:
            return []
        created: list[Edge] = []
        for dep in depends_on:
            dep_entity = normalize_entity(dep.entity)
            dep_attr = self.registry.normalize_attribute(dep.attribute)
            dep_ctx = normalize_context(dep.context)
            if not dep_entity or not dep_attr:
                continue
            targets = self.store.list_memories(
                entity=dep_entity,
                attribute=dep_attr,
                context=dep_ctx,
                statuses=("active",),
            )
            for target in targets:
                if target.id == memory.id:
                    continue
                edge = Edge(from_id=memory.id, to_id=target.id, type="DEPENDS_ON")
                edge_id = self.store.insert_edge(edge)
                edge.id = edge_id
                created.append(edge)
        return created

    def flag_dependents(self, root_memory: Memory, action: str) -> list[str]:
        """Flag all direct and transitive dependents of root_memory, safely handling cycles."""
        flagged_ids: list[str] = []
        visited: set[str] = {root_memory.id}
        root_label = f"{root_memory.entity}.{root_memory.attribute}"
        queue: deque[tuple[str, list[str]]] = deque([(root_memory.id, [root_label])])

        with self.store.transaction():
            while queue:
                current_id, path_labels = queue.popleft()
                incoming_edges = self.store.list_edges(to_id=current_id, edge_type="DEPENDS_ON")
                for edge in incoming_edges:
                    dep_id = edge.from_id
                    if dep_id in visited:
                        continue
                    visited.add(dep_id)
                    dep_mem = self.store.get_memory(dep_id)
                    if dep_mem is None:
                        continue
                    dep_label = f"{dep_mem.entity}.{dep_mem.attribute}"
                    new_path = [dep_label, *path_labels]
                    if dep_mem.status in ("active", "pending"):
                        dep_mem.needs_review = True
                        dep_mem.review_reason = (
                            f"{action} on {root_label}={root_memory.value} "
                            f"(path: {' -> '.join(new_path)})"
                        )
                        self.store.update_memory(dep_mem)
                        flagged_ids.append(dep_mem.id)
                    queue.append((dep_id, new_path))
        return flagged_ids

    def migrate_dependencies_on_modify(self, old_id: str, new_id: str) -> None:
        """Move incoming DEPENDS_ON edges from an old memory to its refined replacement."""
        with self.store.transaction():
            self.store.update_edge_target(
                old_to_id=old_id, new_to_id=new_id, edge_type="DEPENDS_ON"
            )

    def confirm_dependent(self, memory_id: str, note: str = "") -> Memory:
        """Clear needs_review on a dependent and re-link DEPENDS_ON edges to active targets."""
        with self.store.transaction():
            mem = self.store.get_memory(memory_id)
            if mem is None:
                raise ValueError(f"Unknown memory id: {memory_id}")
            mem.needs_review = False
            mem.review_reason = None
            self.store.update_memory(mem)

            relinked_ids: list[str] = []
            outgoing = self.store.list_edges(from_id=memory_id, edge_type="DEPENDS_ON")
            for edge in outgoing:
                old_target = self.store.get_memory(edge.to_id)
                if old_target is None or old_target.status == "active":
                    continue
                active_candidates = self.store.list_memories(
                    entity=old_target.entity,
                    attribute=old_target.attribute,
                    context=old_target.context,
                    statuses=("active",),
                )
                if active_candidates:
                    new_target = active_candidates[-1]
                    if new_target.id != old_target.id:
                        self.store.insert_edge(
                            Edge(from_id=memory_id, to_id=new_target.id, type="DEPENDS_ON")
                        )
                        # Remove obsolete link pointing to non-active target
                        self.store._conn.execute(
                            "DELETE FROM edges WHERE id = ?",
                            (edge.id,),
                        )
                        relinked_ids.append(new_target.id)

            now = datetime.now(timezone.utc)
            self.store.append_decision_log(
                DecisionLog(
                    claim={"memory_id": memory_id, "note": note},
                    action="CONFIRM_DEPENDENT",
                    compared_memory_ids=[memory_id, *relinked_ids],
                    scores={"confidence": mem.confidence},
                    rule_id="HUMAN",
                    explanation=(
                        f"Confirmed dependent memory {mem.entity}.{mem.attribute}={mem.value}"
                        + (f"; re-linked to {', '.join(relinked_ids)}" if relinked_ids else "")
                        + (f" ({note})" if note else "")
                    ),
                    timestamp=now,
                )
            )
            return mem

    def retire_dependent(self, memory_id: str, note: str = "") -> Memory:
        """Retire a flagged dependent memory so it is excluded from active answers."""
        with self.store.transaction():
            mem = self.store.get_memory(memory_id)
            if mem is None:
                raise ValueError(f"Unknown memory id: {memory_id}")
            mem.status = "retired"
            mem.needs_review = False
            mem.review_reason = None
            self.store.update_memory(mem)

            now = datetime.now(timezone.utc)
            self.store.append_decision_log(
                DecisionLog(
                    claim={"memory_id": memory_id, "note": note},
                    action="RETIRE_DEPENDENT",
                    compared_memory_ids=[memory_id],
                    scores={"confidence": mem.confidence},
                    rule_id="HUMAN",
                    explanation=(
                        f"Retired dependent memory {mem.entity}.{mem.attribute}={mem.value}"
                        + (f" ({note})" if note else "")
                    ),
                    timestamp=now,
                )
            )
            return mem
