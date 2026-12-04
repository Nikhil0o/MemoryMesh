"""Run the 100-scenario evaluation benchmark for MemoryMesh vs baselines."""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

# Ensure repository root is on sys.path when invoked as `python eval/run_eval.py`.
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from eval.baselines import AppendOnlyTFIDFBaseline, LatestWriteWinsBaseline  # noqa: E402
from memorymesh.engine import ConflictEngine  # noqa: E402
from memorymesh.models import Claim, EngineConfig  # noqa: E402
from memorymesh.normalize import normalize_value  # noqa: E402
from memorymesh.retrieval import MemoryRetriever  # noqa: E402
from memorymesh.store import MemoryStore  # noqa: E402

SCENARIOS_PATH = ROOT_DIR / "eval" / "scenarios.json"
RESULTS_PATH = ROOT_DIR / "eval" / "results.json"


def _norm_set(values: list[str]) -> set[str]:
    return {normalize_value(v).lower() for v in values if normalize_value(v)}


def _matches_expected(actual_values: list[str], expected_values: list[str]) -> bool:
    return _norm_set(actual_values) == _norm_set(expected_values)


def evaluate_all(
    scenarios_path: Path = SCENARIOS_PATH, results_path: Path = RESULTS_PATH
) -> dict[str, Any]:
    """Execute all scenarios against MemoryMesh and both baselines and save results."""
    payload = json.loads(scenarios_path.read_text(encoding="utf-8"))
    ref_today = date.fromisoformat(payload.get("reference_date", "2026-12-01"))
    scenarios = payload["scenarios"]

    systems = ("MemoryMesh", "Append-Only TF-IDF", "Latest-Write-Wins")
    counts: dict[str, dict[str, int]] = {
        s: {
            "current_correct": 0,
            "current_total": 0,
            "historical_correct": 0,
            "historical_total": 0,
            "low_trust_accepted": 0,
            "low_trust_total": 0,
        }
        for s in systems
    }
    cat_counts: dict[str, dict[str, list[int]]] = defaultdict(lambda: {s: [0, 0] for s in systems})

    failures: list[dict[str, Any]] = []

    for sc in scenarios:
        cat = sc["category"]
        claims = [Claim.model_validate(c) for c in sc["claims"]]

        store = MemoryStore(":memory:")
        engine = ConflictEngine(store=store, config=EngineConfig(), today_fn=lambda: ref_today)
        retriever = MemoryRetriever(store=store, config=EngineConfig(), today_fn=lambda: ref_today)
        tfidf = AppendOnlyTFIDFBaseline()
        lww = LatestWriteWinsBaseline()

        for claim in claims:
            engine.process_claim(claim)
            tfidf.ingest(claim)
            lww.ingest(claim)

        for q in sc["queries"]:
            as_of = date.fromisoformat(q["as_of"]) if q.get("as_of") else None
            ctx = q.get("context")
            expected = q["expected_values"]
            q_type = q["type"]  # "current" or "historical"
            false_lt = q.get("false_low_trust_value")

            mm_vals = retriever.query(q["entity"], q["attribute"], as_of=as_of, context=ctx).values
            tfidf_vals = tfidf.query_values(q["entity"], q["attribute"], as_of=as_of, context=ctx)
            lww_vals = lww.query_values(q["entity"], q["attribute"], as_of=as_of, context=ctx)

            per_sys_vals = {
                "MemoryMesh": mm_vals,
                "Append-Only TF-IDF": tfidf_vals,
                "Latest-Write-Wins": lww_vals,
            }

            for sys_name, actual_vals in per_sys_vals.items():
                ok = _matches_expected(actual_vals, expected)
                cat_counts[cat][sys_name][1] += 1
                if ok:
                    cat_counts[cat][sys_name][0] += 1

                if q_type == "current":
                    counts[sys_name]["current_total"] += 1
                    if ok:
                        counts[sys_name]["current_correct"] += 1
                else:
                    counts[sys_name]["historical_total"] += 1
                    if ok:
                        counts[sys_name]["historical_correct"] += 1

                if false_lt is not None:
                    counts[sys_name]["low_trust_total"] += 1
                    if normalize_value(false_lt).lower() in _norm_set(actual_vals):
                        counts[sys_name]["low_trust_accepted"] += 1

                if sys_name == "MemoryMesh" and not ok:
                    failures.append(
                        {
                            "scenario_id": sc["id"],
                            "category": cat,
                            "query": q,
                            "expected": expected,
                            "actual": actual_vals,
                            "note": sc.get("note", ""),
                        }
                    )

        store.close()

    systems_summary: dict[str, dict[str, float | int]] = {}
    for sys_name, c in counts.items():
        systems_summary[sys_name] = {
            "current_accuracy": c["current_correct"] / max(1, c["current_total"]),
            "current_correct": c["current_correct"],
            "current_total": c["current_total"],
            "historical_accuracy": c["historical_correct"] / max(1, c["historical_total"]),
            "historical_correct": c["historical_correct"],
            "historical_total": c["historical_total"],
            "wrong_low_trust_acceptance_rate": c["low_trust_accepted"]
            / max(1, c["low_trust_total"]),
            "low_trust_accepted": c["low_trust_accepted"],
            "low_trust_total": c["low_trust_total"],
        }

    per_category: dict[str, dict[str, float]] = {}
    for cat in sorted(cat_counts.keys()):
        per_category[cat] = {
            sys_name: cat_counts[cat][sys_name][0] / max(1, cat_counts[cat][sys_name][1])
            for sys_name in systems
        }

    results = {
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "benchmark_type": "synthetic_self_authored",
        "num_scenarios": len(scenarios),
        "systems": systems_summary,
        "per_category": per_category,
        "memorymesh_failures": failures,
    }
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    results = evaluate_all()
    print(f"Evaluated {results['num_scenarios']} synthetic scenarios:\n")
    for sys_name, m in results["systems"].items():
        print(
            f"- {sys_name:20s} | "
            f"Current: {m['current_accuracy']:.1%} "
            f"({m['current_correct']}/{m['current_total']}) | "
            f"Historical: {m['historical_accuracy']:.1%} "
            f"({m['historical_correct']}/{m['historical_total']}) | "
            f"Wrong Low-Trust Accept: {m['wrong_low_trust_acceptance_rate']:.1%} "
            f"({m['low_trust_accepted']}/{m['low_trust_total']})"
        )
    print("\nPer-category overall accuracy:")
    for cat, scores in results["per_category"].items():
        line = " | ".join(f"{k}: {v:.1%}" for k, v in scores.items())
        print(f"  {cat:18s} -> {line}")
    print(f"\nMemoryMesh failures ({len(results['memorymesh_failures'])}):")
    for f in results["memorymesh_failures"]:
        print(
            f"  [{f['scenario_id']}] ({f['category']}) "
            f"expected={f['expected']} actual={f['actual']} - {f['note']}"
        )


if __name__ == "__main__":
    main()
