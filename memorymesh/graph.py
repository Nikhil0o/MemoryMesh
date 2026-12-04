"""NetworkX graph construction and offline inline PyVis rendering."""

from __future__ import annotations

import re
from datetime import date

import networkx as nx
from pyvis.network import Network

from memorymesh.models import Edge, Memory
from memorymesh.store import MemoryStore

# Restrained, high-contrast status palette (projector-safe, reused across UI and graph).
STATUS_COLORS: dict[str, str] = {
    "active": "#1B7A43",
    "historical": "#4A6572",
    "pending": "#D97706",
    "rejected": "#B91C1C",
    "superseded": "#6B7280",
    "retired": "#6D28D9",
}

EDGE_COLORS: dict[str, str] = {
    "SUPERSEDES": "#2563EB",
    "REFINES": "#0D9488",
    "CONTRADICTS": "#B91C1C",
    "COEXISTS_WITH": "#64748B",
    "DEPENDS_ON": "#D97706",
}

_EXTERNAL_CDN_TAG_RE = re.compile(
    r"<(?:link|script)\b[^>]*(?:https?://)[^>]*>(?:\s*</script>)?",
    re.IGNORECASE,
)


def build_networkx_graph(
    store: MemoryStore,
    *,
    as_of: date | None = None,
    only_valid_on_date: bool = False,
) -> nx.MultiDiGraph:
    """Build a NetworkX MultiDiGraph from stored memories and edges."""
    graph = nx.MultiDiGraph()
    memories = store.list_memories()
    edges = store.list_edges()

    visible_ids: set[str] = set()
    for mem in memories:
        if as_of is not None:
            if only_valid_on_date:
                is_valid = (
                    mem.status in ("active", "historical")
                    and mem.valid_from <= as_of
                    and (mem.valid_to is None or as_of < mem.valid_to)
                )
                if not is_valid:
                    continue
            elif mem.valid_from > as_of:
                continue

        visible_ids.add(mem.id)
        graph.add_node(mem.id, memory=mem)

    for edge in edges:
        if edge.from_id in visible_ids and edge.to_id in visible_ids:
            graph.add_edge(edge.from_id, edge.to_id, key=edge.id, edge=edge)

    return graph


def _format_node_label(mem: Memory) -> str:
    ctx = f" ({', '.join(f'{k}={v}' for k, v in mem.context.items())})" if mem.context else ""
    review = " [REVIEW]" if mem.needs_review else ""
    return f"{mem.entity}{ctx}\n{mem.attribute} = {mem.value}{review}"


def _format_node_title(mem: Memory) -> str:
    interval_end = mem.valid_to.isoformat() if mem.valid_to else "open"
    lines = [
        f"ID: {mem.id}",
        f"Scope: {mem.entity}.{mem.attribute} {mem.context or '(general)'}",
        f"Value: {mem.value}",
        f"Status: {mem.status}",
        f"Confidence: {mem.confidence:.2f}",
        f"Valid: [{mem.valid_from.isoformat()}, {interval_end})",
    ]
    if mem.needs_review:
        lines.append(f"Needs review: {mem.review_reason or 'Yes'}")
    return "\n".join(lines)


def render_pyvis_html(
    store: MemoryStore,
    *,
    as_of: date | None = None,
    only_valid_on_date: bool = False,
    height: str = "520px",
) -> tuple[str, list[Memory], list[Edge]]:
    """Render the memory graph as self-contained offline HTML using PyVis."""
    nx_graph = build_networkx_graph(
        store,
        as_of=as_of,
        only_valid_on_date=only_valid_on_date,
    )

    net = Network(
        height=height,
        width="100%",
        directed=True,
        bgcolor="#FFFFFF",
        font_color="#111827",
        cdn_resources="in_line",
    )
    net.set_options(
        """
        {
          "layout": {
            "improvedLayout": true
          },
          "physics": {
            "enabled": true,
            "barnesHut": {
              "gravitationalConstant": -4500,
              "springLength": 170,
              "springConstant": 0.04
            },
            "stabilization": {
              "iterations": 120
            }
          },
          "edges": {
            "arrows": {
              "to": { "enabled": true, "scaleFactor": 0.8 }
            },
            "font": {
              "size": 11,
              "align": "middle",
              "background": "#FFFFFF"
            },
            "smooth": {
              "type": "curvedCW",
              "roundness": 0.15
            }
          },
          "nodes": {
            "shape": "box",
            "margin": 10,
            "font": {
              "size": 13,
              "face": "sans-serif"
            }
          }
        }
        """
    )

    nodes: list[Memory] = []
    for _node_id, data in nx_graph.nodes(data=True):
        mem: Memory = data["memory"]
        nodes.append(mem)
        fill = STATUS_COLORS.get(mem.status, "#6B7280")
        border_color = "#EA580C" if mem.needs_review else fill
        border_width = 4 if mem.needs_review else 2
        net.add_node(
            mem.id,
            label=_format_node_label(mem),
            title=_format_node_title(mem),
            color={
                "background": fill,
                "border": border_color,
                "highlight": {"background": fill, "border": "#111827"},
            },
            font={"color": "#FFFFFF"},
            borderWidth=border_width,
        )

    edges: list[Edge] = []
    for u, v, data in nx_graph.edges(data=True):
        edge: Edge = data["edge"]
        edges.append(edge)
        color = EDGE_COLORS.get(edge.type, "#64748B")
        dashes = edge.type in ("CONTRADICTS", "COEXISTS_WITH")
        net.add_edge(
            u,
            v,
            label=edge.type,
            color=color,
            dashes=dashes,
            width=2,
        )

    raw_html = net.generate_html()
    # Strip external Bootstrap CDN tags injected by PyVis so the HTML works 100% offline.
    offline_html = _EXTERNAL_CDN_TAG_RE.sub("", raw_html)
    return offline_html, nodes, edges
