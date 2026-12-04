# MemoryMesh

Conflict-aware long-term AI memory backed by SQLite, a deterministic rule engine, temporal interval tracking, provenance scoring, dependency propagation, and a Streamlit UI.

## Setup and Run Commands

### Windows (PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
pytest
python eval/run_eval.py
streamlit run app.py
```

### macOS / Linux
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
pytest
python eval/run_eval.py
streamlit run app.py
```

### Optional Local LLM (Ollama)
MemoryMesh works fully offline with no API keys and without Ollama installed. To enable the opt-in Ollama extractor and question parser:
1. Copy `.env.example` to `.env` and adjust `OLLAMA_HOST` and `OLLAMA_MODEL` (`phi4-mini` by default).
2. Ensure Ollama is running locally (`ollama pull phi4-mini`).
3. Toggle the local model checkbox in the **Add information** or **Ask** tab.

## Architecture

```mermaid
flowchart LR
    Text["Text or Form Input"] --> Extractor["ClaimExtractor (rules default / optional Ollama)"]
    Extractor --> Claim["Validated Claim"]
    Claim --> Engine["ConflictEngine (R1-R14)"]
    Engine --> Deps["DependencyManager"]
    Engine --> Store["MemoryStore (SQLite single source of truth)"]
    Deps --> Store
    Store --> Retriever["MemoryRetriever (temporal + context + staleness)"]
    Store --> Graph["Graph Builder (NetworkX + inline PyVis)"]
    Store --> UI["Streamlit UI (7 tabs)"]
    Retriever --> UI
    Graph --> UI
```

## Conflict Resolution Rules

All thresholds live in `EngineConfig` (`MARGIN = 0.25`, `REJECT_BELOW = 0.35`). Incoming claim score is `source_trust * certainty`. Rules run in order; the first match wins.

| Rule | Condition | Action |
|---|---|---|
| R1 | Missing entity, attribute, or value; unknown source; certainty outside `[0, 1]`; or future `valid_from` | `REJECT` |
| R2 | `retract` operation: matching accepted value covers date and `score >= confidence - MARGIN` | `RETRACT` (else `REJECT`) |
| R3 | Same scope and same value as active/historical target or pending memory | `REINFORCE` (and check promotion) |
| R4 | No memory exists for `(entity, attribute)` | `ADD` |
| R5 | `(entity, attribute)` exists only under other contexts | `COEXIST` |
| R6 | Multi-valued attribute (`installed_package`) with a new value | `COEXIST` |
| R7 | Single-valued conflict and `score < REJECT_BELOW` | `REJECT` (stored as `rejected` + `CONTRADICTS`) |
| R8 | Claim is a less precise dotted prefix of target (`3.12` vs `3.12.4`) | `REINFORCE` target |
| R9 | Conflict with target and `score < target.confidence - MARGIN` | `DISPUTE` (`pending`) |
| R10 | Target exists and claim extends it by dot segments (`3.12` -> `3.12.4`) | `MODIFY` (`REFINES`, migrates dependencies) |
| R11 | `claim.valid_from == target.valid_from` and `score <= target.confidence + MARGIN` | `DISPUTE` (`pending`) |
| R12 | Later accepted memory exists, or history starts after `claim.valid_from` | `BACKFILL` (`historical`) |
| R13 | Target exists | `REPLACE` (`SUPERSEDES`, flags dependents) |
| R14 | No target covers date (e.g. value was retracted earlier) | `ADD` |

## Confidence, Corroboration, Promotion, and Staleness

- **Default source trust**: `official_log` `0.95`, `monitoring_agent` `0.90`, `engineer` `0.80`, `team_chat` `0.60`, `anonymous` `0.20`.
- **Corroboration**: Only a distinct new `source_id` raises confidence: `c = 1 - (1 - c_old) * (1 - score)`. Repeated claims from an existing supporting source still append provenance in `supports` without changing confidence.
- **MODIFY confidence**: When refining a memory (`R10`), a new source corroborates the prior confidence (`1 - (1 - c_old) * (1 - score)`); the same source takes `max(c_old, score)`.
- **Promotion**: Reinforcing a `pending` memory to at least 2 distinct supporting sources with `confidence >= active_confidence - MARGIN` promotes it via `REPLACE` at the pending memory's `valid_from`, logging both `REINFORCE` and `PROMOTE`.
- **Staleness**: Computed at query time only (`confidence * 0.5 ** (age_days / 365) < 0.5`). It adds a display warning without altering stored confidence.

## 3-Minute Demo Script

1. Run `streamlit run app.py` and open the **Demo** tab.
2. Click **Reset Demo**, then click **Next step** through all 8 steps:
   - Steps 1–3: `ADD` (`Server A` 3.10), `ADD` (`deploy.sh` depending on `Server A`), `COEXIST` (`staging` 3.14).
   - Step 4: `REPLACE` (`Server A` migrated to `3.12`) closes `3.10` to `[2026-01-10, 2026-06-15)` and flags `deploy.sh` for review.
   - Step 5: `MODIFY` (`3.12.4`) refines `3.12` and preserves dependencies without flagging.
   - Step 6: `REJECT` (`anonymous` claiming `2.7` is rejected with `CONTRADICTS`).
   - Steps 7–8: `DISPUTE` (`team_chat` claiming `3.13` held `pending`), then `REINFORCE` + `PROMOTE` (`monitoring_agent` confirms `3.13`).
3. Verify the 4 final queries at the bottom of **Demo**: general today (`3.13`), as of `2026-03-31` (`3.10`), staging today (`3.14`), and `Server B` (`I don't know`).
4. Open **Memory graph**, move the date slider to `2026-03-31` vs today, and inspect node provenance.
5. Open **Ask**, run `"What did Server A use in March 2026?"` (`3.10`), then open **Review queue** to confirm `deploy.sh` and **Decision log** to inspect/export JSON.

## Evaluation Results

The benchmark in `eval/scenarios.json` is **synthetic and self-authored** (100 scenarios across 10 categories with ground truth derived from real-world scenario semantics, including hard cases).

Run `python eval/run_eval.py` to reproduce:

| System | Current Accuracy | Historical Accuracy | Wrong Low-Trust Acceptance |
|---|---|---|---|
| **MemoryMesh** | **94.1%** (112/119) | **98.8%** (82/83) | **0.0%** (0/18) |
| Append-Only TF-IDF | 52.9% (63/119) | 37.3% (31/83) | 88.9% (16/18) |
| Latest-Write-Wins | 77.3% (92/119) | 21.7% (18/83) | 100.0% (18/18) |

Per-category overall accuracy:
- `contexts`: MemoryMesh 100.0% | TF-IDF 85.0% | LWW 100.0%
- `dependencies`: MemoryMesh 100.0% | TF-IDF 33.3% | LWW 66.7%
- `disputes`: MemoryMesh 85.7% | TF-IDF 42.9% | LWW 42.9%
- `duplicates`: MemoryMesh 100.0% | TF-IDF 80.0% | LWW 80.0%
- `late_arrivals`: MemoryMesh 95.7% | TF-IDF 39.1% | LWW 43.5%
- `low_trust_attacks`: MemoryMesh 82.4% | TF-IDF 29.4% | LWW 17.6%
- `multi_valued`: MemoryMesh 100.0% | TF-IDF 25.0% | LWW 50.0%
- `refinements`: MemoryMesh 93.3% | TF-IDF 33.3% | LWW 40.0%
- `replacements`: MemoryMesh 100.0% | TF-IDF 48.0% | LWW 48.0%
- `retractions`: MemoryMesh 94.4% | TF-IDF 50.0% | LWW 38.9%

All 8 MemoryMesh failures come from deliberate hard cases where a true update or retraction came only from a single uncorroborated low/medium-trust source (`lta_08`-`lta_10`, `late_10`, `ret_10`, `disp_09`, `disp_10`) or used a non-dot-segment tag refinement (`ref_10`: `3.12` -> `3.12-alpine` from `team_chat`).

## Honest Limitations

- **Uncorroborated low-trust truth**: By design, an uncorroborated `anonymous` or `team_chat` claim cannot immediately overwrite a high-trust active memory, so genuine changes reported only once by low-trust channels wait in `pending` (or are rejected) until corroborated or resolved in the Review Queue.
- **Dot-segment refinement scope**: `R8` and `R10` recognize precision hierarchies only for numeric dotted versions (e.g. `3.12` -> `3.12.4`), not arbitrary text suffixes like `3.12-alpine`.
- **Rule-based extractor coverage**: Without Ollama, free-text extraction handles common declarative patterns (`uses`, `migrated to`, `no longer uses`, explicit attribute statements); arbitrary phrasing falls back to an explicit error plus manual form.
- **Synthetic evaluation**: The 100 evaluation scenarios are synthetic and self-authored rather than drawn from an external production log corpus.

## Disclosures

- **AI Assistance**: Code, tests, synthetic evaluation scenarios, and documentation in this repository were authored with AI coding assistance (Google Antigravity / Gemini) and verified against `pytest`, `ruff`, and `eval/run_eval.py`.
- **Third-Party Libraries & Models**:
  - `pydantic` (`2.14.4`, MIT License) — data models and JSON schema generation
  - `networkx` (`3.7`, BSD-3-Clause License) — graph representation and traversal
  - `pyvis` (`0.3.2`, BSD License) — interactive HTML network graph rendering (bundled inline)
  - `streamlit` (`1.67.0`, Apache-2.0 License) — web interface
  - `python-dotenv` (`1.2.4`, BSD-3-Clause License) — `.env` configuration loading
  - `httpx` (`0.29.0`, BSD-3-Clause License) — local HTTP client for optional Ollama API calls
  - `pytest` (`9.2.0`, MIT License) — test runner
  - `ruff` (`0.17.6`, MIT License) — linter and formatter
  - `phi4-mini` (MIT License, optional local model via Ollama; not required or bundled)
  - Standard library `sqlite3` — single source of truth persistence
  - **Datasets / Services**: No external datasets, paid APIs, or cloud services are used. `data/demo_scenario.json` and `eval/scenarios.json` are self-authored synthetic datasets created for this project.
