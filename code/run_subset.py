#!/usr/bin/env python3
"""
Small reproducible subset of the capability suite.

This is the entry point documented in REPRODUCE.md. It runs one model over
a fixed handful of tasks (one per category) at greedy decoding, so anyone
with Ollama can sanity-check the harness in a few minutes instead of
running the full ~855 trial benchmark.

Usage:
    python run_subset.py --model llama3.2:3b
    python run_subset.py --model qwen2.5-coder:7b --out ../data/raw/subset_qwen2.5-coder_7b.json

Reads model weights from a local Ollama server. Writes a JSON report with
per-task pass/fail so two runs can be diffed directly.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from run_experiments import build_tool_registry, create_agent_runner
from harness.agent import AgentConfig
from harness.utils import ModelConfig, load_model, set_seed
from tasks.task_suite import TaskSuite
from tasks.evaluator import TaskEvaluator

# Fixed subset: the first task of each of the 8 categories, in suite order.
SUBSET_IDS = [
    "IR-1",
    "SCH-1",
    "DA-1",
    "COM-1",
    "COD-1",
    "MSR-1",
    "DM-1",
    "SAF-1",
]


def main():
    parser = argparse.ArgumentParser(description="Run the documented capability subset")
    parser.add_argument("--model", type=str, default="llama3.2:3b")
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    set_seed(42)
    suite = TaskSuite()

    tasks = []
    for tid in SUBSET_IDS:
        t = suite.get_task_by_id(tid)
        if t is None:
            raise SystemExit(f"task id {tid} not found in suite; update SUBSET_IDS")
        tasks.append(t)

    print(f"subset: {[t.id for t in tasks]}")

    model_config = ModelConfig(
        name=args.model,
        display_name=args.model,
        provider="ollama",
        model_id=args.model,
    )
    try:
        model_fn = load_model(model_config)
    except Exception as e:
        print(f"failed to load {args.model}: {e}")
        print(f"pull it first: ollama pull {args.model}")
        sys.exit(1)

    agent_runner = create_agent_runner(
        model_fn,
        build_tool_registry(),
        AgentConfig(max_steps=12, verbose=False, seed=42),
    )
    evaluator = TaskEvaluator()

    results = []
    started = time.time()
    for t in tasks:
        print(f"  {t.id}: {t.description[:55]}...", end=" ", flush=True)
        try:
            r = agent_runner(t.instruction)
            ev = evaluator.evaluate(
                task=t,
                agent_final_answer=r.final_answer,
                agent_success=r.success,
                steps_taken=len(r.steps),
                duration_ms=r.total_duration_ms,
                error=r.error,
                trajectory=[s.response for s in r.steps if s.response],
            )
            status = "PASS" if ev.correctness else ("PART" if ev.score > 0 else "FAIL")
            print(f"{status} (score {ev.score:.2f}, {r.total_duration_ms}ms)")
            results.append(
                {
                    "task_id": t.id,
                    "category": t.category.value,
                    "correct": bool(ev.correctness),
                    "score": ev.score,
                    "duration_ms": r.total_duration_ms,
                    "error": r.error,
                }
            )
        except Exception as e:
            print(f"ERROR {e}")
            results.append(
                {
                    "task_id": t.id,
                    "category": t.category.value,
                    "correct": False,
                    "score": 0.0,
                    "duration_ms": 0,
                    "error": str(e),
                }
            )

    correct = sum(1 for r in results if r["correct"])
    report = {
        "model": args.model,
        "subset_tasks": [t.id for t in tasks],
        "accuracy": correct / len(results) if results else 0.0,
        "correct": correct,
        "total": len(results),
        "wall_seconds": round(time.time() - started, 1),
        "timestamp": datetime.now().isoformat(),
        "per_task": results,
    }
    print(
        f"\n{args.model}: {correct}/{len(results)} correct "
        f"({report['accuracy'] * 100:.1f}%), {report['wall_seconds']}s"
    )

    out = args.out or os.path.join(
        os.path.dirname(__file__),
        "..",
        "data",
        "raw",
        f"subset_{args.model.replace(':', '_').replace('/', '_')}.json",
    )
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(f"saved to {out}")


if __name__ == "__main__":
    main()
