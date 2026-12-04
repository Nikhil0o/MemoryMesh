"""Baseline memory systems for comparison against MemoryMesh."""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass
from datetime import date

from memorymesh.models import Claim
from memorymesh.normalize import (
    canonical_context_json,
    normalize_context,
    normalize_entity,
    normalize_value,
    values_equal,
)
from memorymesh.registry import DEFAULT_REGISTRY

_TOKEN_RE = re.compile(r"[a-z0-9_]+")


def _tokenize(text: str) -> list[str]:
    return _TOKEN_RE.findall(text.lower())


@dataclass
class _Doc:
    entity: str
    attribute: str
    context: dict[str, str]
    value: str
    valid_from: date
    tokens: list[str]
    source_id: str


class AppendOnlyTFIDFBaseline:
    """Baseline (a): append-only memory with pure-Python TF-IDF cosine retrieval."""

    def __init__(self) -> None:
        self._docs: list[_Doc] = []

    def ingest(self, claim: Claim) -> None:
        if claim.operation == "retract":
            return
        entity = normalize_entity(claim.entity)
        attr = DEFAULT_REGISTRY.normalize_attribute(claim.attribute)
        ctx = normalize_context(claim.context)
        val = normalize_value(claim.value)
        ctx_tokens = [f"ctx_{k}_{v}" for k, v in ctx.items()]
        doc_text = " ".join([entity, attr, *ctx_tokens, claim.raw_text])
        self._docs.append(
            _Doc(
                entity=entity,
                attribute=attr,
                context=ctx,
                value=val,
                valid_from=claim.valid_from,
                tokens=_tokenize(doc_text),
                source_id=claim.source_id,
            )
        )

    def query_values(
        self,
        entity: str,
        attribute: str,
        as_of: date | None = None,
        context: dict[str, str] | None = None,
    ) -> list[str]:
        if not self._docs:
            return []
        norm_e = normalize_entity(entity)
        norm_a = DEFAULT_REGISTRY.normalize_attribute(attribute)
        norm_c = normalize_context(context)
        ctx_tokens = [f"ctx_{k}_{v}" for k, v in norm_c.items()]
        q_tokens = _tokenize(" ".join([norm_e, norm_a, *ctx_tokens]))
        if not q_tokens:
            return []

        n_docs = len(self._docs)
        df: Counter[str] = Counter()
        for doc in self._docs:
            df.update(set(doc.tokens))

        def tfidf_vec(tokens: list[str]) -> dict[str, float]:
            tf = Counter(tokens)
            total = len(tokens) or 1
            vec: dict[str, float] = {}
            for tok, cnt in tf.items():
                idf = math.log((n_docs + 1) / (df.get(tok, 0) + 1)) + 1.0
                vec[tok] = (cnt / total) * idf
            return vec

        q_vec = tfidf_vec(q_tokens)
        q_norm = math.sqrt(sum(v * v for v in q_vec.values())) or 1.0

        best_score = 0.0
        best_doc: _Doc | None = None
        for idx, doc in enumerate(self._docs):
            # Must share at least entity token so unrelated servers aren't hallucinated
            if norm_e not in doc.tokens:
                continue
            d_vec = tfidf_vec(doc.tokens)
            d_norm = math.sqrt(sum(v * v for v in d_vec.values())) or 1.0
            dot = sum(q_vec[t] * d_vec[t] for t in q_vec if t in d_vec)
            sim = dot / (q_norm * d_norm)
            # Slight tie-break toward newer ingested doc when exact cosine ties
            if sim > best_score or (sim == best_score and sim > 0 and best_doc is not None):
                best_score = sim
                best_doc = doc

        if best_doc is None or best_score <= 0.0:
            return []
        return [best_doc.value]


class LatestWriteWinsBaseline:
    """Baseline (b): latest-write-wins key-value store ignoring trust and temporal intervals."""

    def __init__(self) -> None:
        self._single: dict[tuple[str, str, str], str] = {}
        self._multi: dict[tuple[str, str, str], list[str]] = {}

    def ingest(self, claim: Claim) -> None:
        entity = normalize_entity(claim.entity)
        attr = DEFAULT_REGISTRY.normalize_attribute(claim.attribute)
        ctx_json = canonical_context_json(claim.context)
        val = normalize_value(claim.value)
        key = (entity, attr, ctx_json)

        if DEFAULT_REGISTRY.is_multi_valued(attr):
            items = self._multi.setdefault(key, [])
            if claim.operation == "retract":
                self._multi[key] = [v for v in items if not values_equal(v, val)]
            elif not any(values_equal(v, val) for v in items):
                items.append(val)
        else:
            if claim.operation == "retract":
                if key in self._single and values_equal(self._single[key], val):
                    del self._single[key]
            else:
                self._single[key] = val

    def query_values(
        self,
        entity: str,
        attribute: str,
        as_of: date | None = None,
        context: dict[str, str] | None = None,
    ) -> list[str]:
        entity_norm = normalize_entity(entity)
        attr_norm = DEFAULT_REGISTRY.normalize_attribute(attribute)
        ctx_json = canonical_context_json(context)
        key = (entity_norm, attr_norm, ctx_json)

        if DEFAULT_REGISTRY.is_multi_valued(attr_norm):
            vals = self._multi.get(key)
            if not vals and context:
                vals = self._multi.get((entity_norm, attr_norm, "{}"))
            return list(vals) if vals else []

        val = self._single.get(key)
        if val is None and context:
            val = self._single.get((entity_norm, attr_norm, "{}"))
        return [val] if val is not None else []
