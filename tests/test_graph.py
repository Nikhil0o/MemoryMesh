"""Tests for NetworkX graph construction and offline inline PyVis HTML."""

from __future__ import annotations

import re
from datetime import date

from memorymesh.engine import ConflictEngine
from memorymesh.graph import build_networkx_graph, render_pyvis_html
from memorymesh.models import Claim
from memorymesh.store import MemoryStore

TODAY = date(2026, 12, 1)


def test_graph_time_slice_and_offline_html() -> None:
    store = MemoryStore(":memory:")
    engine = ConflictEngine(store=store, today_fn=lambda: TODAY)

    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="3.10",
            valid_from=date(2026, 1, 10),
            source_id="official_log",
        )
    )
    engine.process_claim(
        Claim(
            entity="Server A",
            attribute="python_version",
            value="3.12",
            valid_from=date(2026, 6, 15),
            source_id="official_log",
        )
    )

    g_mar = build_networkx_graph(store, as_of=date(2026, 3, 31), only_valid_on_date=True)
    assert g_mar.number_of_nodes() == 1
    only_node = next(iter(g_mar.nodes(data=True)))[1]["memory"]
    assert only_node.value == "3.10"

    html, nodes, edges = render_pyvis_html(store)
    assert len(nodes) == 2
    assert len(edges) == 1
    assert "cdn.jsdelivr.net" not in html
    assert not re.search(r"<(?:script|link)[^>]+https?://", html, re.IGNORECASE)
