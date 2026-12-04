"""MemoryMesh Streamlit UI."""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from memorymesh.engine import ConflictEngine
from memorymesh.extractor import ClaimExtractor, ExtractionResult, OllamaClient
from memorymesh.graph import STATUS_COLORS, render_pyvis_html
from memorymesh.models import Claim, DependencyRef, EngineResult, Memory
from memorymesh.registry import DEFAULT_REGISTRY
from memorymesh.retrieval import MemoryRetriever, QueryResult
from memorymesh.store import MemoryStore

DB_PATH = Path(os.getenv("MEMORYMESH_DB", "data/memorymesh.db"))
DEMO_PATH = Path("data/demo_scenario.json")
EVAL_RESULTS_PATH = Path("eval/results.json")

st.set_page_config(page_title="MemoryMesh", layout="wide")

st.markdown(
    """
    <style>
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .mm-card {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        border-left: 5px solid #1E293B;
        border-radius: 6px;
        padding: 14px 16px;
        margin-bottom: 12px;
    }
    .mm-badge {
        display: inline-block;
        padding: 2px 8px;
        border-radius: 4px;
        color: #FFFFFF;
        font-weight: 600;
        font-size: 0.82rem;
        letter-spacing: 0.02em;
    }
    .mm-timeline-row {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 4px;
        padding: 10px 14px;
        margin-bottom: 8px;
    }
    .mm-muted {
        color: #475569;
        font-size: 0.9rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def get_store(db_path: str) -> MemoryStore:
    return MemoryStore(db_path)


def get_runtime() -> tuple[MemoryStore, ConflictEngine, MemoryRetriever, ClaimExtractor]:
    db_path = Path(os.getenv("MEMORYMESH_DB", str(DB_PATH)))
    store = get_store(str(db_path))
    engine = ConflictEngine(store=store)
    retriever = MemoryRetriever(store=store)
    extractor = ClaimExtractor(ollama_client=OllamaClient())
    return store, engine, retriever, extractor


def status_badge(status: str) -> str:
    color = STATUS_COLORS.get(status, "#6B7280")
    return f'<span class="mm-badge" style="background-color:{color};">{status.upper()}</span>'


def render_legend() -> None:
    chips = " ".join(status_badge(s) for s in STATUS_COLORS)
    st.markdown(f"**Status palette:** {chips}", unsafe_allow_html=True)


def memory_snapshot(memories: list[Memory]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for m in memories:
        ctx = ", ".join(f"{k}={v}" for k, v in m.context.items()) if m.context else "general"
        end = m.valid_to.isoformat() if m.valid_to else "open"
        rows.append(
            {
                "id": m.id,
                "entity": m.entity,
                "attribute": m.attribute,
                "value": m.value,
                "context": ctx,
                "interval": f"[{m.valid_from.isoformat()}, {end})",
                "confidence": round(m.confidence, 3),
                "status": m.status,
                "needs_review": m.needs_review,
            }
        )
    return rows


def render_decision_card(result: EngineResult, title: str = "Engine Decision") -> None:
    for d in result.decisions:
        color = (
            "#1B7A43"
            if d.action in ("ADD", "REINFORCE", "COEXIST", "MODIFY", "PROMOTE")
            else (
                "#D97706"
                if d.action in ("DISPUTE", "BACKFILL", "REPLACE", "RETRACT")
                else "#B91C1C"
            )
        )
        st.markdown(
            f"""
            <div class="mm-card" style="border-left-color:{color};">
                <div><strong>{title}</strong> &mdash;
                    <span class="mm-badge" style="background-color:{color};">{d.action}</span>
                    <code>{d.rule_id}</code>
                </div>
                <div style="margin-top:6px;">{d.explanation}</div>
                <div class="mm-muted" style="margin-top:6px;">
                    Compared IDs:
                    {", ".join(d.compared_memory_ids) if d.compared_memory_ids else "none"} |
                    Scores: {json.dumps(d.scores)}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if result.flagged_memory_ids:
        st.warning(
            f"Dependency review triggered for memory ID(s): {', '.join(result.flagged_memory_ids)}"
        )


def render_timeline(memories: list[Memory]) -> None:
    if not memories:
        st.info("No timeline records.")
        return
    for m in memories:
        ctx = ", ".join(f"{k}={v}" for k, v in m.context.items()) if m.context else "general"
        end = m.valid_to.isoformat() if m.valid_to else "open"
        review_tag = " | NEEDS REVIEW" if m.needs_review else ""
        st.markdown(
            f"""
            <div class="mm-timeline-row">
                {status_badge(m.status)}
                <strong>{m.entity}.{m.attribute} = {m.value}</strong>
                <span class="mm-muted">({ctx})</span><br/>
                <span class="mm-muted">
                    Valid: [{m.valid_from.isoformat()}, {end}) |
                    Confidence: {m.confidence:.2f} | ID: {m.id}{review_tag}
                </span>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_query_result(res: QueryResult) -> None:
    if not res.found:
        st.markdown(
            """
            <div class="mm-card" style="border-left-color:#6B7280;">
                <strong>Answer:</strong> I don't know
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        for w in res.warnings:
            st.warning(w)
        st.markdown(
            f"""
            <div class="mm-card" style="border-left-color:#1B7A43;">
                <strong>Answer:</strong> {res.answer}
                <div class="mm-muted">
                    Effective context: {res.effective_context or "general"} |
                    As of: {res.as_of.isoformat() if res.as_of else "current"}
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        for item in res.items:
            m = item.memory
            end = m.valid_to.isoformat() if m.valid_to else "open"
            st.markdown(
                f"**Memory `{m.id}`** &mdash; {status_badge(m.status)} | "
                f"Interval: `[{m.valid_from.isoformat()}, {end})` | "
                f"Confidence: `{m.confidence:.2f}` (decayed: `{item.effective_confidence:.2f}`)",
                unsafe_allow_html=True,
            )
            if item.supports:
                sup_rows = [
                    {
                        "source_id": s.source_id,
                        "score": round(s.score, 3),
                        "claim_date": s.claim_date.isoformat(),
                        "raw_text": s.raw_text,
                    }
                    for s in item.supports
                ]
                st.dataframe(pd.DataFrame(sup_rows), use_container_width=True, hide_index=True)

    if res.history:
        st.subheader("History Timeline")
        render_timeline(res.history)


def tab_demo(store: MemoryStore, engine: ConflictEngine, retriever: MemoryRetriever) -> None:
    st.subheader("Conflict Resolution Walkthrough")
    if not DEMO_PATH.exists():
        st.error(f"Missing demo scenario file: {DEMO_PATH}")
        return
    demo = json.loads(DEMO_PATH.read_text(encoding="utf-8"))
    steps = demo["steps"]

    if "demo_step_idx" not in st.session_state:
        st.session_state.demo_step_idx = 0
    if "demo_history" not in st.session_state:
        st.session_state.demo_history = []

    col1, col2, col3 = st.columns([1, 1, 4])
    with col1:
        if st.button("Reset Demo", key="demo_reset", use_container_width=True):
            store.reset()
            st.session_state.demo_step_idx = 0
            st.session_state.demo_history = []
            st.rerun()
    with col2:
        disabled = st.session_state.demo_step_idx >= len(steps)
        if st.button(
            "Next step",
            key="demo_next",
            disabled=disabled,
            type="primary",
            use_container_width=True,
        ):
            idx = st.session_state.demo_step_idx
            step_data = steps[idx]
            before = memory_snapshot(store.list_memories())
            claim = Claim.model_validate(step_data["claim"])
            result = engine.process_claim(claim)
            after = memory_snapshot(store.list_memories())
            st.session_state.demo_history.append(
                {
                    "step": step_data,
                    "result": result,
                    "before": before,
                    "after": after,
                }
            )
            st.session_state.demo_step_idx += 1
            st.rerun()
    with col3:
        st.write(f"Progress: **{st.session_state.demo_step_idx} / {len(steps)}** steps executed.")

    if not st.session_state.demo_history:
        st.info("Click 'Next step' to replay the 8-step conflicting information scenario.")
        return

    latest = st.session_state.demo_history[-1]
    step_data = latest["step"]
    st.markdown(f"### Step {step_data['step']}: {step_data['label']}")
    st.json(step_data["claim"])
    render_decision_card(latest["result"], title=f"Step {step_data['step']} Decision")

    b_col, a_col = st.columns(2)
    with b_col:
        st.markdown("**Memory State Before**")
        if latest["before"]:
            st.dataframe(pd.DataFrame(latest["before"]), use_container_width=True, hide_index=True)
        else:
            st.caption("Empty memory store.")
    with a_col:
        st.markdown("**Memory State After**")
        st.dataframe(pd.DataFrame(latest["after"]), use_container_width=True, hide_index=True)

    if st.session_state.demo_step_idx >= len(steps):
        st.subheader("Final Verification Queries")
        rows = []
        for q in demo["final_queries"]:
            as_of = date.fromisoformat(q["as_of"]) if q.get("as_of") else None
            res = retriever.query(
                entity=q["entity"],
                attribute=q["attribute"],
                as_of=as_of,
                context=q.get("context"),
            )
            expected = q.get("expected_value") or q.get("expected_answer")
            rows.append(
                {
                    "query": q["label"],
                    "expected": expected,
                    "actual": res.answer,
                    "match": res.answer == expected,
                }
            )
        st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def tab_add(store: MemoryStore, engine: ConflictEngine, extractor: ClaimExtractor) -> None:
    st.subheader("Add Information")
    sources = store.list_sources()
    source_ids = [s.id for s in sources]
    source_labels = {s.id: f"{s.id} (trust={s.trust:.2f})" for s in sources}

    if "pending_extracted" not in st.session_state:
        st.session_state.pending_extracted = None
    if "last_add_result" not in st.session_state:
        st.session_state.last_add_result = None

    mode = st.radio(
        "Input mode",
        ["Extract from text", "Manual structured claim"],
        horizontal=True,
    )

    if mode == "Extract from text":
        c1, c2, c3 = st.columns([2, 1, 1])
        with c1:
            source_id = st.selectbox(
                "Source",
                source_ids,
                format_func=lambda sid: source_labels[sid],
                key="ext_source",
            )
        with c2:
            valid_from = st.date_input("Valid from", value=date.today(), key="ext_date")
        with c3:
            use_ollama = st.checkbox("Use local Ollama model", value=False, key="ext_ollama")

        raw_text = st.text_area(
            "Statement",
            placeholder=(
                "Example: Server A migrated to 3.12\nOr: Maybe Server A uses Python 3.14 in staging"
            ),
            height=90,
        )
        if st.button("Extract Claims", type="primary"):
            ext_res: ExtractionResult = extractor.extract(
                raw_text,
                source_id=source_id,
                valid_from=valid_from,
                use_ollama=use_ollama,
            )
            st.session_state.pending_extracted = ext_res
            st.session_state.last_add_result = None

        ext_res = st.session_state.pending_extracted
        if ext_res is not None:
            cache_note = " (cached)" if ext_res.cached else ""
            st.caption(f"Extractor used: `{ext_res.extractor_used}`{cache_note}")
            if ext_res.error:
                st.error(ext_res.error)
                st.info("Switch to 'Manual structured claim' above to enter the claim directly.")
            if ext_res.claims:
                st.markdown("**Extracted Claim Preview (confirm before committing):**")
                preview_rows = [c.model_dump(mode="json") for c in ext_res.claims]
                st.dataframe(pd.DataFrame(preview_rows), use_container_width=True, hide_index=True)
                if st.button("Confirm & Commit to Memory", key="confirm_extracted"):
                    results = [engine.process_claim(c) for c in ext_res.claims]
                    st.session_state.last_add_result = results
                    st.session_state.pending_extracted = None
                    st.rerun()

    else:
        with st.form("manual_claim_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                entity = st.text_input("Entity", placeholder="Server A")
                attribute = st.text_input("Attribute", value="python_version")
            with c2:
                value = st.text_input("Value", placeholder="3.12")
                operation = st.selectbox("Operation", ["assert", "retract"])
            with c3:
                source_id = st.selectbox(
                    "Source",
                    source_ids,
                    format_func=lambda sid: source_labels[sid],
                )
                valid_from = st.date_input("Valid from", value=date.today())

            c4, c5, c6 = st.columns(3)
            with c4:
                certainty = st.slider(
                    "Certainty", min_value=0.0, max_value=1.0, value=1.0, step=0.1
                )
            with c5:
                ctx_key = st.text_input("Context key (optional)", placeholder="environment")
            with c6:
                ctx_val = st.text_input("Context value (optional)", placeholder="staging")

            dep_text = st.text_input(
                "Depends on (optional, format: entity:attribute)",
                placeholder="Server A:python_version",
            )
            raw_text_manual = st.text_input("Raw note (optional)")
            submitted = st.form_submit_button("Submit Claim", type="primary")

        if submitted:
            ctx = {ctx_key.strip(): ctx_val.strip()} if ctx_key.strip() and ctx_val.strip() else {}
            deps: list[DependencyRef] = []
            if dep_text.strip() and ":" in dep_text:
                d_ent, d_attr = dep_text.split(":", 1)
                deps.append(DependencyRef(entity=d_ent.strip(), attribute=d_attr.strip()))
            claim = Claim(
                entity=entity,
                attribute=attribute,
                value=value,
                context=ctx,
                valid_from=valid_from,
                source_id=source_id,
                certainty=certainty,
                operation=operation,  # type: ignore[arg-type]
                depends_on=deps,
                raw_text=raw_text_manual,
            )
            res = engine.process_claim(claim)
            st.session_state.last_add_result = [res]

    if st.session_state.last_add_result:
        for res in st.session_state.last_add_result:
            render_decision_card(res)


def tab_graph(store: MemoryStore) -> None:
    st.subheader("Memory Graph")
    render_legend()
    all_memories = store.list_memories()
    if not all_memories:
        st.info("Memory store is empty. Run steps in the Demo tab or add claims first.")
        return

    dates = sorted({m.valid_from for m in all_memories})
    min_d = min(dates)
    max_d = max(max(dates), date.today())

    c1, c2 = st.columns([2, 1])
    with c1:
        selected_date = st.slider(
            "As-of date",
            min_value=min_d,
            max_value=max_d,
            value=max_d,
            format="YYYY-MM-DD",
        )
    with c2:
        slice_mode = st.radio(
            "Date filter mode",
            ["All memories up to date", "Only valid on selected date"],
            horizontal=True,
        )

    html, visible_nodes, visible_edges = render_pyvis_html(
        store,
        as_of=selected_date,
        only_valid_on_date=(slice_mode == "Only valid on selected date"),
        height="520px",
    )
    st.caption(f"Showing {len(visible_nodes)} memory node(s) and {len(visible_edges)} edge(s).")
    components.html(html, height=540, scrolling=False)

    if visible_nodes:
        st.markdown("### Inspect Node Provenance")
        node_options = {
            m.id: (
                f"{m.id} | {m.entity}.{m.attribute}={m.value} ({m.status}, conf={m.confidence:.2f})"
            )
            for m in visible_nodes
        }
        chosen_id = st.selectbox(
            "Select memory node",
            list(node_options.keys()),
            format_func=lambda mid: node_options[mid],
        )
        mem = store.get_memory(chosen_id)
        if mem is not None:
            end = mem.valid_to.isoformat() if mem.valid_to else "open"
            st.markdown(
                f"{status_badge(mem.status)} **`{mem.entity}.{mem.attribute}` = `{mem.value}`** | "
                f"Context: `{mem.context or 'general'}` | "
                f"Interval: `[{mem.valid_from.isoformat()}, {end})` | "
                f"Confidence: `{mem.confidence:.3f}`",
                unsafe_allow_html=True,
            )
            if mem.needs_review:
                st.warning(f"Needs review: {mem.review_reason}")

            supports = store.get_supports(mem.id)
            if supports:
                st.markdown("**Supporting Sources**")
                sup_df = pd.DataFrame(
                    [
                        {
                            "source_id": s.source_id,
                            "score": round(s.score, 3),
                            "claim_date": s.claim_date.isoformat(),
                            "raw_text": s.raw_text,
                        }
                        for s in supports
                    ]
                )
                st.dataframe(sup_df, use_container_width=True, hide_index=True)

            out_edges = store.list_edges(from_id=mem.id)
            in_edges = store.list_edges(to_id=mem.id)
            if out_edges or in_edges:
                edge_rows = [
                    {"direction": "outgoing", "type": e.type, "other_id": e.to_id}
                    for e in out_edges
                ] + [
                    {"direction": "incoming", "type": e.type, "other_id": e.from_id}
                    for e in in_edges
                ]
                st.markdown("**Connected Edges**")
                st.dataframe(pd.DataFrame(edge_rows), use_container_width=True, hide_index=True)


def tab_ask(store: MemoryStore, retriever: MemoryRetriever) -> None:
    st.subheader("Ask Memory")
    q_mode = st.radio(
        "Query mode",
        ["Natural-language question", "Structured query"],
        horizontal=True,
    )

    if q_mode == "Natural-language question":
        c1, c2 = st.columns([3, 1])
        with c1:
            question = st.text_input(
                "Question",
                placeholder="What did Server A use in March 2026?",
            )
        with c2:
            use_ollama_q = st.checkbox("Use local Ollama parser", value=False, key="ask_ollama")

        if st.button("Ask", type="primary") and question.strip():
            parsed = None
            if use_ollama_q:
                parsed, err = OllamaClient().parse_question(question)
                if err:
                    st.error(err)
                    parsed = retriever.parse_question_rules(question)
            else:
                parsed = retriever.parse_question_rules(question)

            st.caption(
                f"Parser: `{parsed.parser_used}` | Entity: `{parsed.entity}` | "
                f"Attribute: `{parsed.attribute}` | As of: `{parsed.as_of}` | "
                f"Context: `{parsed.context or 'general'}`"
            )
            res = retriever.query(
                entity=parsed.entity,
                attribute=parsed.attribute,
                as_of=parsed.as_of,
                context=parsed.context or None,
            )
            render_query_result(res)
    else:
        with st.form("structured_query_form"):
            c1, c2, c3, c4 = st.columns(4)
            with c1:
                entity = st.text_input("Entity", value="Server A")
            with c2:
                attrs = DEFAULT_REGISTRY.known_attributes()
                attribute = st.text_input(
                    "Attribute", value=attrs[0] if attrs else "python_version"
                )
            with c3:
                use_date = st.checkbox("Specify as-of date", value=False)
                as_of = st.date_input("As-of date", value=date.today())
            with c4:
                ctx_key = st.text_input("Context key", placeholder="environment")
                ctx_val = st.text_input("Context value", placeholder="staging")
            submitted = st.form_submit_button("Run Query", type="primary")

        if submitted:
            ctx = (
                {ctx_key.strip(): ctx_val.strip()} if ctx_key.strip() and ctx_val.strip() else None
            )
            res = retriever.query(
                entity=entity,
                attribute=attribute,
                as_of=as_of if use_date else None,
                context=ctx,
            )
            render_query_result(res)


def tab_review(store: MemoryStore, engine: ConflictEngine) -> None:
    st.subheader("Review Queue")
    pending = store.list_memories(statuses=("pending",))
    flagged = store.list_memories(needs_review_only=True)

    st.markdown("### Pending Disputes")
    if not pending:
        st.info("No pending disputes.")
    else:
        for p in pending:
            active_peers = store.list_memories(
                entity=p.entity,
                attribute=p.attribute,
                context=p.context,
                statuses=("active",),
            )
            peer_desc = (
                ", ".join(f"{a.value} (conf={a.confidence:.2f})" for a in active_peers)
                if active_peers
                else "none"
            )
            supports = store.get_supports(p.id)
            src_list = ", ".join(f"{s.source_id} ({s.score:.2f})" for s in supports)
            st.markdown(
                f"""
                <div class="mm-card" style="border-left-color:#D97706;">
                    {status_badge(p.status)}
                    <strong>{p.entity}.{p.attribute} = {p.value}</strong>
                    (from {p.valid_from.isoformat()}, conf={p.confidence:.2f})<br/>
                    <span class="mm-muted">Sources: {src_list} | Active value: {peer_desc}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2, _ = st.columns([1, 1, 4])
            with b1:
                if st.button("Accept", key=f"accept_{p.id}", type="primary"):
                    engine.accept_pending(p.id, note="Accepted via Review Queue")
                    st.rerun()
            with b2:
                if st.button("Reject", key=f"reject_{p.id}"):
                    engine.reject_pending(p.id, note="Rejected via Review Queue")
                    st.rerun()

    st.markdown("### Flagged Dependents")
    if not flagged:
        st.info("No dependencies currently flagged for review.")
    else:
        for f_mem in flagged:
            st.markdown(
                f"""
                <div class="mm-card" style="border-left-color:#EA580C;">
                    {status_badge(f_mem.status)}
                    <strong>{f_mem.entity}.{f_mem.attribute} = {f_mem.value}</strong>
                    (ID: {f_mem.id})<br/>
                    <span class="mm-muted">
                        Reason: {f_mem.review_reason or "Dependency changed"}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            b1, b2, _ = st.columns([1, 1, 4])
            with b1:
                if st.button("Confirm & Re-link", key=f"confirm_{f_mem.id}", type="primary"):
                    engine.deps.confirm_dependent(f_mem.id, note="Confirmed via Review Queue")
                    st.rerun()
            with b2:
                if st.button("Retire", key=f"retire_{f_mem.id}"):
                    engine.deps.retire_dependent(f_mem.id, note="Retired via Review Queue")
                    st.rerun()


def tab_decision_log(store: MemoryStore) -> None:
    st.subheader("Decision Log")
    logs = store.list_decision_logs()
    if not logs:
        st.info("No decisions recorded yet.")
        return

    actions = ["ALL"] + sorted({entry.action for entry in logs})
    rules = ["ALL"] + sorted({entry.rule_id for entry in logs})
    c1, c2, c3 = st.columns([1, 1, 2])
    with c1:
        action_filter = st.selectbox("Filter by action", actions)
    with c2:
        rule_filter = st.selectbox("Filter by rule", rules)

    filtered = [
        entry
        for entry in logs
        if (action_filter == "ALL" or entry.action == action_filter)
        and (rule_filter == "ALL" or entry.rule_id == rule_filter)
    ]

    with c3:
        export_json = json.dumps(
            [entry.model_dump(mode="json") for entry in filtered],
            indent=2,
        )
        st.download_button(
            "Export JSON",
            data=export_json,
            file_name="memorymesh_decision_log.json",
            mime="application/json",
        )

    rows = [
        {
            "id": e.id,
            "timestamp": e.timestamp.isoformat(),
            "action": e.action,
            "rule_id": e.rule_id,
            "entity": e.claim.get("entity", ""),
            "attribute": e.claim.get("attribute", ""),
            "value": e.claim.get("value", ""),
            "source_id": e.claim.get("source_id", ""),
            "compared_ids": ", ".join(e.compared_memory_ids),
            "explanation": e.explanation,
        }
        for e in reversed(filtered)
    ]
    st.dataframe(pd.DataFrame(rows), use_container_width=True, hide_index=True)


def tab_evaluation() -> None:
    st.subheader("Benchmark Evaluation")
    if not EVAL_RESULTS_PATH.exists():
        st.info(
            "No evaluation results found yet. "
            "Run `python eval/run_eval.py` to generate real benchmark results."
        )
        return

    data = json.loads(EVAL_RESULTS_PATH.read_text(encoding="utf-8"))
    st.caption(
        f"Last evaluation run: {data.get('timestamp', 'unknown')} | "
        f"Scenarios: {data.get('num_scenarios', 0)} (synthetic self-authored benchmark)"
    )

    summary_rows = []
    for sys_name, metrics in data["systems"].items():
        summary_rows.append(
            {
                "System": sys_name,
                "Current Accuracy": round(metrics["current_accuracy"], 3),
                "Historical Accuracy": round(metrics["historical_accuracy"], 3),
                "Wrong Low-Trust Acceptance": round(metrics["wrong_low_trust_acceptance_rate"], 3),
            }
        )
    summary_df = pd.DataFrame(summary_rows)
    st.dataframe(summary_df, use_container_width=True, hide_index=True)

    melted = summary_df.melt(id_vars="System", var_name="Metric", value_name="Score")
    chart = (
        alt.Chart(melted)
        .mark_bar()
        .encode(
            x=alt.X("Metric:N", title=""),
            y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("System:N"),
            xOffset="System:N",
        )
        .properties(height=340)
    )
    st.altair_chart(chart, use_container_width=True)

    if "per_category" in data:
        st.markdown("### Per-Category Accuracy")
        cat_rows = []
        for cat, sys_scores in data["per_category"].items():
            row: dict[str, Any] = {"Category": cat}
            for sys_name, val in sys_scores.items():
                row[sys_name] = round(val, 3)
            cat_rows.append(row)
        st.dataframe(pd.DataFrame(cat_rows), use_container_width=True, hide_index=True)


def main() -> None:
    store, engine, retriever, extractor = get_runtime()
    st.title("MemoryMesh")
    st.caption(
        "Conflict-aware long-term memory with temporal validity, "
        "provenance, and dependency tracking."
    )

    tabs = st.tabs(
        [
            "Demo",
            "Add information",
            "Memory graph",
            "Ask",
            "Review queue",
            "Decision log",
            "Evaluation",
        ]
    )
    with tabs[0]:
        tab_demo(store, engine, retriever)
    with tabs[1]:
        tab_add(store, engine, extractor)
    with tabs[2]:
        tab_graph(store)
    with tabs[3]:
        tab_ask(store, retriever)
    with tabs[4]:
        tab_review(store, engine)
    with tabs[5]:
        tab_decision_log(store)
    with tabs[6]:
        tab_evaluation()


if __name__ == "__main__":
    main()
