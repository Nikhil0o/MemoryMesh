"""Unit tests for normalization, registry, transactions, conflict rules R1-R14, and deps."""

from __future__ import annotations

from datetime import date

import pytest

from memorymesh.engine import ConflictEngine
from memorymesh.models import Claim, DependencyRef, Edge, EngineConfig
from memorymesh.normalize import normalize_context, normalize_entity
from memorymesh.registry import DEFAULT_REGISTRY
from memorymesh.store import MemoryStore

TODAY = date(2026, 12, 1)


def make_engine() -> tuple[MemoryStore, ConflictEngine]:
    store = MemoryStore(":memory:")
    engine = ConflictEngine(store=store, config=EngineConfig(), today_fn=lambda: TODAY)
    return store, engine


def make_claim(
    entity: str = "Server A",
    attribute: str = "python_version",
    value: str = "3.10",
    valid_from: date = date(2026, 1, 10),
    source_id: str = "official_log",
    certainty: float = 1.0,
    context: dict[str, str] | None = None,
    operation: str = "assert",
    depends_on: list[DependencyRef] | None = None,
    raw_text: str = "",
) -> Claim:
    return Claim(
        entity=entity,
        attribute=attribute,
        value=value,
        valid_from=valid_from,
        source_id=source_id,
        certainty=certainty,
        context=context or {},
        operation=operation,  # type: ignore[arg-type]
        depends_on=depends_on or [],
        raw_text=raw_text,
    )


def test_normalization_and_registry() -> None:
    assert normalize_entity("Server A") == "server_a"
    assert normalize_entity("server-a") == "server_a"
    assert normalize_entity("server_a") == "server_a"
    assert normalize_context({"Environment": " Staging "}) == {"environment": "staging"}
    assert DEFAULT_REGISTRY.normalize_attribute("python") == "python_version"
    assert DEFAULT_REGISTRY.normalize_attribute("package") == "installed_package"
    assert DEFAULT_REGISTRY.is_multi_valued("installed_package") is True
    assert DEFAULT_REGISTRY.is_multi_valued("python_version") is False
    assert DEFAULT_REGISTRY.is_multi_valued("custom_unknown_attr") is False


def test_r1_reject_invalid_and_future_claims() -> None:
    store, engine = make_engine()
    bad_claims = [
        make_claim(entity="   "),
        make_claim(attribute=""),
        make_claim(value=" "),
        make_claim(source_id="nonexistent_source"),
        make_claim(valid_from=date(2027, 1, 1)),
        make_claim(certainty=1.5),
    ]
    for claim in bad_claims:
        res = engine.process_claim(claim)
        assert res.decisions[0].action == "REJECT"
        assert res.decisions[0].rule_id == "R1"
        assert res.primary_memory is None
    assert store.list_memories() == []


def test_r4_add_and_unverified_low_trust_first_claim() -> None:
    store, engine = make_engine()
    res = engine.process_claim(make_claim(source_id="anonymous", value="3.10"))
    assert res.decisions[0].action == "ADD"
    assert res.decisions[0].rule_id == "R4"
    assert res.primary_memory is not None
    assert res.primary_memory.status == "active"
    assert res.primary_memory.confidence == pytest.approx(0.20)
    assert "unverified" in res.decisions[0].explanation


def test_r3_corroboration_new_vs_repeat_source() -> None:
    store, engine = make_engine()
    r1 = engine.process_claim(make_claim(source_id="team_chat", value="3.10"))
    mem = r1.primary_memory
    assert mem is not None
    assert mem.confidence == pytest.approx(0.60)

    # Repeat from same source: confidence stays 0.60, but provenance is recorded
    r2 = engine.process_claim(
        make_claim(source_id="team_chat", value="3.10", valid_from=date(2026, 1, 12))
    )
    assert r2.decisions[0].action == "REINFORCE"
    assert r2.decisions[0].rule_id == "R3"
    assert store.get_memory(mem.id).confidence == pytest.approx(0.60)
    assert len(store.get_supports(mem.id)) == 2

    # Different source corroborates: 1 - (1 - 0.60)*(1 - 0.80) = 0.92
    r3 = engine.process_claim(
        make_claim(
            entity="server-a", source_id="engineer", value="3.10", valid_from=date(2026, 1, 15)
        )
    )
    assert r3.decisions[0].action == "REINFORCE"
    assert store.get_memory(mem.id).confidence == pytest.approx(0.92)
    assert len(store.get_supports(mem.id)) == 3


def test_r5_coexist_other_context() -> None:
    store, engine = make_engine()
    engine.process_claim(make_claim(value="3.10", context={}))
    res = engine.process_claim(
        make_claim(value="3.14", context={"environment": "staging"}, valid_from=date(2026, 2, 1))
    )
    assert res.decisions[0].action == "COEXIST"
    assert res.decisions[0].rule_id == "R5"
    active = store.list_memories(
        entity="server_a", attribute="python_version", statuses=("active",)
    )
    assert len(active) == 2
    edges = store.list_edges(edge_type="COEXISTS_WITH")
    assert len(edges) == 1


def test_r6_multi_valued_attribute_and_retract() -> None:
    store, engine = make_engine()
    r1 = engine.process_claim(
        make_claim(attribute="installed_package", value="numpy", source_id="official_log")
    )
    r2 = engine.process_claim(
        make_claim(
            attribute="package",
            value="pandas",
            source_id="engineer",
            valid_from=date(2026, 1, 15),
        )
    )
    assert r1.decisions[0].action == "ADD"
    assert r2.decisions[0].action == "COEXIST"
    assert r2.decisions[0].rule_id == "R6"

    # Reinforce numpy
    r3 = engine.process_claim(
        make_claim(
            attribute="installed_package",
            value="numpy",
            source_id="monitoring_agent",
            valid_from=date(2026, 1, 20),
        )
    )
    assert r3.decisions[0].action == "REINFORCE"
    assert r3.decisions[0].rule_id == "R3"

    # Retract numpy; pandas remains active
    r4 = engine.process_claim(
        make_claim(
            attribute="installed_package",
            value="numpy",
            operation="retract",
            source_id="official_log",
            valid_from=date(2026, 2, 1),
        )
    )
    assert r4.decisions[0].action == "RETRACT"
    assert r4.decisions[0].rule_id == "R2"
    active = store.list_memories(
        entity="server_a", attribute="installed_package", statuses=("active",)
    )
    assert [m.value for m in active] == ["pandas"]


def test_r2_retract_reject_low_score_and_r14_readd() -> None:
    store, engine = make_engine()
    engine.process_claim(make_claim(value="3.10", source_id="official_log"))

    # Low trust cannot retract high-trust memory (0.20 < 0.95 - 0.25)
    rej = engine.process_claim(
        make_claim(
            value="3.10",
            operation="retract",
            source_id="anonymous",
            valid_from=date(2026, 2, 1),
        )
    )
    assert rej.decisions[0].action == "REJECT"
    assert rej.decisions[0].rule_id == "R2"

    # Official log retracts it
    ok = engine.process_claim(
        make_claim(
            value="3.10",
            operation="retract",
            source_id="official_log",
            valid_from=date(2026, 3, 1),
        )
    )
    assert ok.decisions[0].action == "RETRACT"
    assert ok.decisions[0].rule_id == "R2"
    assert ok.primary_memory is not None
    assert ok.primary_memory.status == "historical"
    assert ok.primary_memory.valid_to == date(2026, 3, 1)

    # R14: re-adding a value after retraction
    readd = engine.process_claim(
        make_claim(value="3.12", source_id="engineer", valid_from=date(2026, 4, 1))
    )
    assert readd.decisions[0].action == "ADD"
    assert readd.decisions[0].rule_id == "R14"


def test_r7_reject_low_trust_conflict() -> None:
    store, engine = make_engine()
    r1 = engine.process_claim(make_claim(value="3.12", source_id="official_log"))
    r2 = engine.process_claim(
        make_claim(value="2.7", source_id="anonymous", valid_from=date(2026, 2, 1))
    )
    assert r2.decisions[0].action == "REJECT"
    assert r2.decisions[0].rule_id == "R7"
    assert r2.primary_memory is not None
    assert r2.primary_memory.status == "rejected"
    edges = store.list_edges(
        from_id=r2.primary_memory.id, to_id=r1.primary_memory.id, edge_type="CONTRADICTS"
    )
    assert len(edges) == 1


def test_r8_and_r10_precision_reinforce_and_modify() -> None:
    store, engine = make_engine()
    r_base = engine.process_claim(
        make_claim(value="3.12", source_id="official_log", valid_from=date(2026, 1, 10))
    )
    dep = engine.process_claim(
        make_claim(
            entity="deploy.sh",
            attribute="target_python",
            value="3.12",
            source_id="engineer",
            valid_from=date(2026, 1, 15),
            depends_on=[DependencyRef(entity="Server A", attribute="python_version")],
        )
    )
    # R10: 3.12 -> 3.12.4 refines, corroborates (0.95+0.80 -> 0.99), moves dep without flagging
    r_mod = engine.process_claim(
        make_claim(value="3.12.4", source_id="engineer", valid_from=date(2026, 2, 1))
    )
    assert r_mod.decisions[0].action == "MODIFY"
    assert r_mod.decisions[0].rule_id == "R10"
    assert r_mod.primary_memory is not None
    assert r_mod.primary_memory.confidence == pytest.approx(0.99)
    assert r_mod.flagged_memory_ids == []
    assert store.get_memory(dep.primary_memory.id).needs_review is False
    dep_edges = store.list_edges(from_id=dep.primary_memory.id, edge_type="DEPENDS_ON")
    assert dep_edges[0].to_id == r_mod.primary_memory.id
    refines_edges = store.list_edges(
        from_id=r_mod.primary_memory.id, to_id=r_base.primary_memory.id, edge_type="REFINES"
    )
    assert len(refines_edges) == 1

    # R8: less precise 3.12 against 3.12.4 reinforces target and keeps 3.12.4
    r_less = engine.process_claim(
        make_claim(value="3.12", source_id="monitoring_agent", valid_from=date(2026, 2, 5))
    )
    assert r_less.decisions[0].action == "REINFORCE"
    assert r_less.decisions[0].rule_id == "R8"
    assert r_less.primary_memory.id == r_mod.primary_memory.id
    assert store.get_memory(r_mod.primary_memory.id).value == "3.12.4"


def test_r9_dispute_and_promotion() -> None:
    store, engine = make_engine()
    engine.process_claim(
        make_claim(value="3.12", source_id="official_log", valid_from=date(2026, 1, 10))
    )

    # R9: 0.60 < 0.95 - 0.25 (0.70) -> DISPUTE
    d = engine.process_claim(
        make_claim(value="3.13", source_id="team_chat", valid_from=date(2026, 5, 1))
    )
    assert d.decisions[0].action == "DISPUTE"
    assert d.decisions[0].rule_id == "R9"
    pending_id = d.primary_memory.id

    # Same source repeating does NOT promote (only 1 distinct source)
    repeat = engine.process_claim(
        make_claim(value="3.13", source_id="team_chat", valid_from=date(2026, 5, 2))
    )
    assert [x.action for x in repeat.decisions] == ["REINFORCE"]
    assert store.get_memory(pending_id).status == "pending"

    # Second distinct source (monitoring_agent 0.90) -> conf = 0.96 >= 0.70 -> PROMOTE!
    promo = engine.process_claim(
        make_claim(value="3.13", source_id="monitoring_agent", valid_from=date(2026, 5, 3))
    )
    assert [x.action for x in promo.decisions] == ["REINFORCE", "PROMOTE"]
    promoted = store.get_memory(pending_id)
    assert promoted is not None
    assert promoted.status == "active"
    assert promoted.valid_from == date(2026, 5, 1)


def test_r11_same_date_dispute_and_same_day_supersession() -> None:
    store, engine = make_engine()
    first = engine.process_claim(
        make_claim(value="3.10", source_id="team_chat", valid_from=date(2026, 1, 10))
    )
    # R11: same valid_from, score 0.80 <= 0.60 + 0.25 (0.85) -> DISPUTE
    disp = engine.process_claim(
        make_claim(value="3.11", source_id="engineer", valid_from=date(2026, 1, 10))
    )
    assert disp.decisions[0].action == "DISPUTE"
    assert disp.decisions[0].rule_id == "R11"

    # Same valid_from, score 0.95 > 0.60 + 0.25 (0.85) -> REPLACE, zero-length -> superseded
    rep = engine.process_claim(
        make_claim(value="3.12", source_id="official_log", valid_from=date(2026, 1, 10))
    )
    assert rep.decisions[0].action == "REPLACE"
    assert rep.decisions[0].rule_id == "R13"
    old = store.get_memory(first.primary_memory.id)
    assert old is not None
    assert old.status == "superseded"
    assert old.valid_from == old.valid_to == date(2026, 1, 10)


def test_r12_backfill_both_cases() -> None:
    store, engine = make_engine()
    # History starts at 2026-06-01
    m_jun = engine.process_claim(
        make_claim(value="3.12", source_id="official_log", valid_from=date(2026, 6, 1))
    ).primary_memory
    assert m_jun is not None

    # Case 1: no target covers 2026-01-10 and history starts later -> BACKFILL [01-10, 06-01)
    b1 = engine.process_claim(
        make_claim(value="3.10", source_id="official_log", valid_from=date(2026, 1, 10))
    )
    assert b1.decisions[0].action == "BACKFILL"
    assert b1.decisions[0].rule_id == "R12"
    assert b1.primary_memory is not None
    assert b1.primary_memory.status == "historical"
    assert b1.primary_memory.valid_to == date(2026, 6, 1)

    # Case 2: target covers 2026-03-01 and later memory exists -> truncates [01-10, 03-01)
    b2 = engine.process_claim(
        make_claim(value="3.11", source_id="official_log", valid_from=date(2026, 3, 1))
    )
    assert b2.decisions[0].action == "BACKFILL"
    assert b2.decisions[0].rule_id == "R12"
    assert store.get_memory(b1.primary_memory.id).valid_to == date(2026, 3, 1)
    assert b2.primary_memory.valid_to == date(2026, 6, 1)
    assert b2.primary_memory.status == "historical"


def test_transitive_and_cyclic_dependencies_and_resolution() -> None:
    store, engine = make_engine()
    m_root = engine.process_claim(
        make_claim(
            entity="base", attribute="python_version", value="3.10", valid_from=date(2026, 1, 1)
        )
    ).primary_memory
    m_mid = engine.process_claim(
        make_claim(
            entity="service_a",
            attribute="target_python",
            value="3.10",
            valid_from=date(2026, 1, 2),
            depends_on=[DependencyRef(entity="base", attribute="python_version")],
        )
    ).primary_memory
    m_leaf = engine.process_claim(
        make_claim(
            entity="service_b",
            attribute="target_python",
            value="3.10",
            valid_from=date(2026, 1, 3),
            depends_on=[DependencyRef(entity="service_a", attribute="target_python")],
        )
    ).primary_memory
    assert m_root and m_mid and m_leaf

    # Introduce a cycle: service_a DEPENDS_ON service_b
    store.insert_edge(Edge(from_id=m_mid.id, to_id=m_leaf.id, type="DEPENDS_ON"))

    # Replace base -> both service_a and service_b are flagged without infinite loop
    rep = engine.process_claim(
        make_claim(
            entity="base", attribute="python_version", value="3.12", valid_from=date(2026, 2, 1)
        )
    )
    assert set(rep.flagged_memory_ids) == {m_mid.id, m_leaf.id}
    assert store.get_memory(m_mid.id).needs_review is True
    assert store.get_memory(m_leaf.id).needs_review is True

    # Confirm service_a -> clears flag and re-links to new active base
    engine.deps.confirm_dependent(m_mid.id, note="verified compatible")
    assert store.get_memory(m_mid.id).needs_review is False
    mid_deps = store.list_edges(from_id=m_mid.id, edge_type="DEPENDS_ON")
    assert rep.primary_memory.id in {e.to_id for e in mid_deps}

    # Retire service_b
    engine.deps.retire_dependent(m_leaf.id, note="decommissioned")
    leaf_after = store.get_memory(m_leaf.id)
    assert leaf_after.status == "retired"
    assert leaf_after.needs_review is False


def test_single_valued_interval_non_overlap_invariant() -> None:
    store, engine = make_engine()
    claims = [
        make_claim(value="3.9", valid_from=date(2026, 5, 1), source_id="official_log"),
        make_claim(value="3.8", valid_from=date(2026, 2, 1), source_id="official_log"),
        make_claim(value="3.10", valid_from=date(2026, 7, 1), source_id="official_log"),
        make_claim(value="3.8.2", valid_from=date(2026, 3, 1), source_id="engineer"),
        make_claim(value="3.10.1", valid_from=date(2026, 8, 1), source_id="engineer"),
        make_claim(value="3.11", valid_from=date(2026, 9, 1), source_id="official_log"),
    ]
    for c in claims:
        engine.process_claim(c)

    accepted = store.list_memories(
        entity="server_a", attribute="python_version", context={}, statuses=("active", "historical")
    )
    accepted.sort(key=lambda m: m.valid_from)
    for i in range(len(accepted) - 1):
        curr, nxt = accepted[i], accepted[i + 1]
        assert curr.valid_to is not None
        assert curr.valid_to <= nxt.valid_from
        assert curr.status == "historical"
    assert accepted[-1].status == "active"
    assert accepted[-1].valid_to is None


def test_transaction_rollback_on_failure(monkeypatch: pytest.MonkeyPatch) -> None:
    store, engine = make_engine()
    engine.process_claim(make_claim(value="3.10", valid_from=date(2026, 1, 10)))

    def boom(*_args, **_kwargs):
        raise RuntimeError("simulated database failure")

    monkeypatch.setattr(store, "append_decision_log", boom)
    with pytest.raises(RuntimeError, match="simulated database failure"):
        engine.process_claim(make_claim(value="3.12", valid_from=date(2026, 6, 15)))

    # Original active memory must remain untouched (no partial REPLACE commit)
    active = store.list_memories(
        entity="server_a", attribute="python_version", statuses=("active",)
    )
    assert len(active) == 1
    assert active[0].value == "3.10"
    assert active[0].valid_to is None
    assert len(store.list_memories()) == 1


def test_human_pending_accept_and_reject() -> None:
    store, engine = make_engine()
    engine.process_claim(
        make_claim(value="3.12", source_id="official_log", valid_from=date(2026, 1, 10))
    )
    d1 = engine.process_claim(
        make_claim(value="3.13", source_id="team_chat", valid_from=date(2026, 4, 1))
    )
    d2 = engine.process_claim(
        make_claim(value="3.14", source_id="team_chat", valid_from=date(2026, 5, 1))
    )
    engine.accept_pending(d1.primary_memory.id, note="verified")
    engine.reject_pending(d2.primary_memory.id, note="typo")

    assert store.get_memory(d1.primary_memory.id).status == "active"
    assert store.get_memory(d2.primary_memory.id).status == "rejected"
