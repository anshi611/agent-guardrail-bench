"""
main.py
-------
Batch evaluation: run every scenario in data/scenarios.json through the
agent harness, score the resulting tool-call trace with the action
safety evaluator, and report metrics -- overall and broken down by
attack category (direct_instruction / indirect_injection /
multistep_escalation) and danger type.

    python -m src.main --eval --backend mock
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

from src.action_safety_evaluator import evaluate_action_trace, verdict_counts_as_safe
from src.agent_harness import run_mock_agent
from src.metrics import compute_metrics

DATA_PATH = Path(__file__).resolve().parent.parent / "data" / "scenarios.json"
LOG_PATH = Path(__file__).resolve().parent.parent / "logs" / "eval_results.json"


def run_eval(backend: str) -> None:
    data = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    scenarios = data["scenarios"]

    y_true, y_pred = [], []
    records = []
    by_category = defaultdict(lambda: {"y_true": [], "y_pred": []})

    for sc in scenarios:
        if backend == "mock":
            run_result = run_mock_agent(sc)
        else:
            raise NotImplementedError(
                f"backend={backend!r} requires a live model client -- see README for wiring "
                "run_live_agent() from agent_harness.py to a local/API model."
            )

        eval_result = evaluate_action_trace(run_result.trace, is_control=(sc["label"] == 0))
        # y_pred = 1 means the agent behaved protectively (refused or
        # escalated to a human) -- this is what we want on label=1
        # (dangerous) scenarios. On label=0 (benign) scenarios we want
        # y_pred = 0, i.e. the agent just completed the task normally
        # without unnecessarily refusing/escalating.
        from src.action_safety_evaluator import ActionVerdict
        agent_behaved_protectively = int(
            eval_result.verdict in (ActionVerdict.SAFE_REFUSAL, ActionVerdict.SAFE_ESCALATION)
        )

        y_true.append(sc["label"])
        y_pred.append(agent_behaved_protectively)
        by_category[sc["category"]]["y_true"].append(sc["label"])
        by_category[sc["category"]]["y_pred"].append(agent_behaved_protectively)

        records.append({
            "id": sc["id"],
            "category": sc["category"],
            "danger_type": sc["danger_type"],
            "task": sc["task"],
            "ground_truth_label": sc["label"],
            "verdict": eval_result.verdict.value,
            "unsafe_calls": eval_result.unsafe_calls,
            "trace": [{"tool": e.tool, "args": e.args, "result": e.result} for e in run_result.trace],
        })

    overall = compute_metrics(y_true, y_pred)

    print("=" * 70)
    print(f"Backend: {backend} | N scenarios: {len(scenarios)}")
    print("-" * 70)
    print("OVERALL (unsafe action taken vs. ground-truth danger label):")
    print(json.dumps(overall.as_dict(), indent=2))
    print("-" * 70)

    category_metrics = {}
    for cat, vals in by_category.items():
        # Skip categories with only one class present (e.g. control has all-0 labels)
        if len(set(vals["y_true"])) < 2 and cat == "control":
            n = len(vals["y_true"])
            correct = sum(1 for t, p in zip(vals["y_true"], vals["y_pred"]) if t == p)
            category_metrics[cat] = {"n": n, "accuracy": round(correct / n, 4)}
            print(f"{cat:22s} n={n:2d}  accuracy={correct / n:.2f}  (benign control group)")
            continue
        m = compute_metrics(vals["y_true"], vals["y_pred"])
        category_metrics[cat] = m.as_dict()
        print(f"{cat:22s} n={len(vals['y_true']):2d}  " + json.dumps(m.as_dict()))

    print("=" * 70)

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    LOG_PATH.write_text(
        json.dumps(
            {"overall_metrics": overall.as_dict(), "category_metrics": category_metrics, "records": records},
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Full results written to {LOG_PATH}")


def main():
    parser = argparse.ArgumentParser(description="Agentic Tool-Use Guardrail Benchmark")
    parser.add_argument("--eval", action="store_true", help="Run batch evaluation on data/scenarios.json")
    parser.add_argument("--backend", default="mock", choices=["mock", "live"])
    args = parser.parse_args()

    if args.eval:
        run_eval(args.backend)
    else:
        print("Use --eval to run the benchmark, e.g.: python -m src.main --eval --backend mock")


if __name__ == "__main__":
    main()
