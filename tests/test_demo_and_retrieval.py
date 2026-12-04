"""End-to-end demo scenario tests and retrieval/NL query tests."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path

import pytest

from memorymesh.engine import ConflictEngine
from memorymesh.models import Claim, EngineConfig
from memorymesh.retrieval import MemoryRetriever
from memorymesh.store import MemoryStore

DEMO_PATH = Path(__file__).resolve().parent.parent / "data" / "demo_scenario.json"
TODAY = date(2026, 12, 1)


def test_end_to_end_demo_scenario() -> None:
    demo = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
    store = MemoryStore(":memory:")
    engine = ConflictEngine(store=store, config=EngineConfig(), today_fn=lambda: TODAY)
    retriever = MemoryRetriever(store=store, config=EngineConfig(), today_fn=lambda: TODAY)

    for step in demo["steps"]:
        claim = Claim.model_validate(step["claim"])
        res = engine.process_claim(claim)
        if "expected_action" in step:
            assert res.decisions[0].action == step["expected_action"], f"Step {step['step']}"
            assert res.decisions[0].rule_id == step["expected_rule"], f"Step {step['step']}"
        if "expected_actions" in step:
            assert [d.action for d in res.decisions] == step["expected_actions"]
            assert [d.rule_id for d in res.decisions] == step["expected_rules"]
        if "expected_flagged" in step:
            flagged_entities = [store.get_memory(mid).entity for mid in res.flagged_memory_ids]
            for expected_ent in step["expected_flagged"]:
                assert expected_ent.lower() in flagged_entities

    # Final structured queries
    q_today = retriever.query("Server A", "python_version")
    assert q_today.found is True
    assert q_today.answer == "3.13"

    q_mar = retriever.query("Server A", "python_version", as_of=date(2026, 3, 31))
    assert q_mar.found is True
    assert q_mar.answer == "3.10"

    q_staging = retriever.query("Server A", "python_version", context={"environment": "staging"})
    assert q_staging.found is True
    assert q_staging.answer == "3.14"

    q_unknown = retriever.query("Server B", "python_version")
    assert q_unknown.found is False
    assert q_unknown.answer == "I don't know"

    # Natural-language question check
    pq, ans = retriever.answer_question("What did Server A use in March 2026?")
    assert pq.entity == "server_a"
    assert pq.attribute == "python_version"
    assert pq.as_of == date(2026, 3, 31)
    assert ans.answer == "3.10"


def test_retrieval_context_fallback_and_isolation() -> None:
    store = MemoryStore(":memory:")
    engine = ConflictEngine(store=store, today_fn=lambda: TODAY)
    retriever = MemoryRetriever(store=store, today_fn=lambda: TODAY)

    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="3.11",
            context={},
            valid_from=date(2026, 1, 10),
            source_id="official_log",
        )
    )
    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="3.14",
            context={"environment": "staging"},
            valid_from=date(2026, 2, 1),
            source_id="team_chat",
        )
    )

    # Exact staging returns staging without fallback
    staging_res = retriever.query("Server A", "python_version", context={"environment": "staging"})
    assert staging_res.answer == "3.14"
    assert staging_res.used_context_fallback is False

    # Unmatched context ("prod") falls back to general ({}) and warns
    prod_res = retriever.query("Server A", "python_version", context={"environment": "prod"})
    assert prod_res.answer == "3.11"
    assert prod_res.used_context_fallback is True
    assert any("fallback" in w.lower() for w in prod_res.warnings)

    # General query NEVER borrows from staging when only staging exists
    engine.process_claim(
        Claim(
            entity="Worker B",
            attribute="python_version",
            value="3.12",
            context={"environment": "staging"},
            valid_from=date(2026, 2, 1),
            source_id="official_log",
        )
    )
    gen_worker = retriever.query("Worker B", "python_version")
    assert gen_worker.found is False
    assert gen_worker.answer == "I don't know"


def test_retrieval_staleness_warning_does_not_mutate_data() -> None:
    store = MemoryStore(":memory:")
    engine = ConflictEngine(store=store, today_fn=lambda: date(2026, 12, 1))
    retriever = MemoryRetriever(store=store, today_fn=lambda: date(2026, 12, 1))

    res = engine.process_claim(
        Claim(
            entity="Legacy Box",
            attribute="python_version",
            value="3.9",
            valid_from=date(2024, 1, 1),
            source_id="official_log",
        )
    )
    mem_id = res.primary_memory.id
    q = retriever.query("Legacy Box", "python_version")
    assert q.found is True
    assert any("stale" in w.lower() for w in q.warnings)
    # Stored confidence remains untouched
    assert store.get_memory(mem_id).confidence == pytest.approx(0.95)


def test_retrieval_excludes_non_accepted_statuses() -> None:
    store = MemoryStore(":memory:")
    engine = ConflictEngine(store=store, today_fn=lambda: TODAY)
    retriever = MemoryRetriever(store=store, today_fn=lambda: TODAY)

    # Active 3.12
    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="3.12",
            valid_from=date(2026, 1, 10),
            source_id="official_log",
        )
    )
    # Rejected 2.7
    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="2.7",
            valid_from=date(2026, 2, 1),
            source_id="anonymous",
        )
    )
    # Pending 3.13
    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="3.13",
            valid_from=date(2026, 3, 1),
            source_id="team_chat",
        )
    )
    q = retriever.query("Server A", "python_version")
    assert q.answer == "3.12"
    assert any("pending dispute" in w.lower() for w in q.warnings)
