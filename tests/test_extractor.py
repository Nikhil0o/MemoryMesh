"""Tests for rule-based and mocked Ollama claim extraction and question parsing."""

from __future__ import annotations

import json
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

from memorymesh.extractor import ClaimExtractor, OllamaClient, extract_claims_rules


def test_rule_extractor_uses_migrated_retracted_and_hedged() -> None:
    d = date(2026, 6, 15)

    r1 = extract_claims_rules("Server A uses Python 3.10", source_id="official_log", valid_from=d)
    assert r1.error is None
    assert r1.extractor_used == "rule_based"
    assert len(r1.claims) == 1
    assert r1.claims[0].entity == "Server A"
    assert r1.claims[0].attribute == "python_version"
    assert r1.claims[0].value == "3.10"
    assert r1.claims[0].certainty == 1.0
    assert r1.claims[0].operation == "assert"

    r2 = extract_claims_rules(
        "I think Server A migrated to 3.12 in staging",
        source_id="team_chat",
        valid_from=d,
    )
    assert r2.error is None
    assert r2.claims[0].value == "3.12"
    assert r2.claims[0].certainty == 0.5
    assert r2.claims[0].context == {"environment": "staging"}

    r3 = extract_claims_rules(
        "Server A no longer uses Python 3.10",
        source_id="official_log",
        valid_from=d,
    )
    assert r3.error is None
    assert r3.claims[0].operation == "retract"
    assert r3.claims[0].value == "3.10"


def test_rule_extractor_failure_returns_error() -> None:
    res = extract_claims_rules(
        "Hello world nothing structured here",
        source_id="engineer",
        valid_from=date(2026, 6, 15),
    )
    assert res.error is not None
    assert res.claims == []


def test_ollama_extractor_mocked_and_cached(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = {
        "claims": [
            {
                "entity": "Server A",
                "attribute": "python_version",
                "value": "3.12",
                "context": {},
                "operation": "assert",
                "certainty": 0.5,
                "depends_on": [],
                "raw_text": "Maybe Server A uses Python 3.12",
            }
        ]
    }
    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {"message": {"content": json.dumps(payload)}}
    mock_post = MagicMock(return_value=mock_resp)
    monkeypatch.setattr("memorymesh.extractor.httpx.post", mock_post)

    client = OllamaClient(
        host="http://localhost:11434",
        model="phi4-mini",
        cache_path=tmp_path / "cache.json",
    )
    extractor = ClaimExtractor(ollama_client=client)

    res1 = extractor.extract(
        "Maybe Server A uses Python 3.12",
        source_id="team_chat",
        valid_from=date(2026, 6, 15),
        use_ollama=True,
    )
    assert res1.error is None
    assert res1.cached is False
    assert res1.extractor_used == "ollama:phi4-mini"
    assert res1.claims[0].certainty == 0.5
    assert mock_post.call_count == 1

    # Second identical call hits local cache without calling httpx.post again
    res2 = extractor.extract(
        "Maybe Server A uses Python 3.12",
        source_id="team_chat",
        valid_from=date(2026, 6, 15),
        use_ollama=True,
    )
    assert res2.cached is True
    assert mock_post.call_count == 1


def test_ollama_extractor_error_handling(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def fail_post(*_args, **_kwargs):
        raise ConnectionError("Ollama daemon is not running")

    monkeypatch.setattr("memorymesh.extractor.httpx.post", fail_post)
    client = OllamaClient(cache_path=tmp_path / "cache.json")
    extractor = ClaimExtractor(ollama_client=client)
    res = extractor.extract(
        "Server A uses Python 3.12",
        source_id="engineer",
        valid_from=date(2026, 6, 15),
        use_ollama=True,
    )
    assert res.error is not None
    assert "Ollama extraction failed" in res.error
    assert res.claims == []
