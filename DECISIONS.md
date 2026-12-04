# Design Decisions

This document records implementation choices where the specification was silent or required concrete disambiguation.

1. **Default optional local model (`phi4-mini`)**
   - `.env.example` defaults `OLLAMA_MODEL` to `phi4-mini` (~2.5 GB quantized in Ollama) because it supports Ollama structured JSON-schema outputs and carries the permissive MIT license, unlike models with research-only or custom community restrictions.
   - The rule-based extractor (`memorymesh/extractor.py`) and rule-based question parser (`memorymesh/retrieval.py`) remain the defaults so the entire app, test suite, demo, and evaluation run offline without Ollama.

2. **Offline PyVis HTML generation**
   - PyVis `0.3.2` with `cdn_resources="in_line"` bundles `vis-network` inline, yet its default HTML template still emits two Bootstrap 5 `<link>` and `<script>` tags pointing to `cdn.jsdelivr.net`.
   - `render_pyvis_html` in `memorymesh/graph.py` strips external `http://` and `https://` `<link>`/`<script>` tags from the generated HTML so the graph renders fully offline.

3. **Directed edge semantics**
   - `SUPERSEDES`: `new_memory -> replaced_memory`
   - `REFINES`: `refined_memory -> coarser_memory`
   - `CONTRADICTS`: `rejected_memory -> conflicting_reference_memory`
   - `COEXISTS_WITH`: `new_memory -> active_peer_memory`
   - `DEPENDS_ON`: `dependent_memory -> upstream_dependency_memory`

4. **Provenance inheritance on `MODIFY` (R10)**
   - When `MODIFY` refines an existing memory (e.g. `3.12` to `3.12.4`), prior `Support` records from the coarser memory are carried onto the refined memory in addition to the new refining support.
   - This ensures repeated assertions from the earlier source do not double-count confidence and `query()` returns all contributing provenance records.

5. **Distinction between `R4`, `R5`, and `R14`**
   - `R4` (`ADD`) triggers only when zero memories exist for `(entity, attribute)` across any context.
   - `R5` (`COEXIST`) triggers when accepted memories exist under other contexts and the incoming context has no accepted or pending memories (previous `rejected` attempts in that context do not block legitimate `COEXIST`).
   - `R14` (`ADD`) triggers when the scope previously held an accepted memory (such as a retracted historical interval) and no active target or later accepted memory covers the claim date.

6. **Zero-length interval closure (`superseded`)**
   - Any closure (`R2`, `R10`, `R12`, `R13`, or promotion) where `valid_to == valid_from` marks the closed memory as `superseded` rather than `historical`, preventing zero-length `[d, d)` intervals from appearing in historical timelines.

7. **Precedence of `R9`/`R11` over `R12` (`BACKFILL`)**
   - Because the conflict rules execute strictly in order `R1` through `R14`, a low- or medium-trust backfill (`score < target.confidence - MARGIN`) that conflicts with an existing accepted interval hits `R9` (`DISPUTE`) instead of silently splitting the interval via `R12`.
   - When no accepted target covers the backfill date (`target is None`, such as claims earlier than the first stored date), `R9`/`R10`/`R11` do not trigger and `R12` backfills `[valid_from, first_valid_from)` as `historical`.

8. **Context fallback on `as_of` queries**
   - `MemoryRetriever.query` checks for accepted memories in the exact normalized `context` covering `as_of` (or `status == "active"` when `as_of` is omitted).
   - If a non-empty `context` has no match, retrieval falls back only to general (`{}`) accepted memories and emits a fallback warning; general queries never borrow from non-empty contexts.

9. **Evaluation benchmark construction and metrics**
   - `eval/scenarios.json` holds 100 synthetic, self-authored scenarios across 10 categories (10 scenarios each) with ground truth derived from real-world scenario outcomes rather than engine execution.
   - Eight scenarios (`ref_10`, `lta_08`-`lta_10`, `late_10`, `ret_10`, `disp_09`, `disp_10`) represent hard cases such as true updates reported only by an uncorroborated low- or medium-trust source, or non-numeric tag refinements.
   - Wrong low-trust acceptance rate is measured over queries annotated with a `false_low_trust_value` probe (rate at which a system returns the injected false low-trust value).

10. **Browser verification fallback**
    - Because the external `chrome_devtools` MCP server could not connect to a running Chrome remote-debugging session during verification, end-to-end UI execution was verified with Streamlit's `AppTest` harness (`tests/test_ui.py`) and by checking the live `streamlit run app.py` HTTP server on port 8501.
