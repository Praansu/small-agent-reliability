#!/usr/bin/env python3
"""sar-eval: command line for the small-agent reliability harness.

Commands:
    sar-eval tasks [--category CATEGORY] [--json]
        List the capability suite (31 tasks, 8 categories).
    sar-eval subset
        Print the fixed 8-task reproducibility subset (see REPRODUCE.md).
    sar-eval run --model MODEL [--out PATH]
        Run the subset against a local Ollama model. Needs the [eval]
        extras and a running Ollama with the model pulled.
    sar-eval report REPORT.json [REPORT2.json ...]
        Render one or more subset reports as a Markdown results table.
    sar-eval version

The core commands (tasks, subset, report) are stdlib-only so the CLI is
usable without the heavy ML extras. The subset ids are read out of
run_subset.py with ast instead of importing it, for the same reason:
importing the runner pulls in the full harness dependency chain.
"""

import argparse
import ast
import json
import os
import sys
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path

VERSION = "0.2.0"

OLLAMA_TAGS_URL = os.environ.get(
    "SAR_EVAL_OLLAMA_URL", "http://localhost:11434/api/tags"
)


# --- tasks ---------------------------------------------------------------


def list_tasks(category=None):
    """Return capability tasks as plain dicts, optionally filtered to one
    category (matched against the category value, e.g. 'safety')."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from tasks.task_suite import TaskSuite

    rows = [
        {
            "id": t.id,
            "category": t.category.value,
            "difficulty": t.difficulty,
            "description": t.description,
            "tools": list(t.tools_required),
        }
        for t in TaskSuite().get_all_tasks()
    ]
    if category:
        rows = [r for r in rows if r["category"] == category]
    return rows


def subset_ids():
    """Extract SUBSET_IDS from run_subset.py without importing it."""
    source = Path(__file__).resolve().parent / "run_subset.py"
    tree = ast.parse(source.read_text(encoding="utf-8"), filename=str(source))
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        for target in node.targets:
            if isinstance(target, ast.Name) and target.id == "SUBSET_IDS":
                return [elt.value for elt in node.value.elts]
    raise RuntimeError(f"SUBSET_IDS not found in {source}")


# --- reports -------------------------------------------------------------


def _result_label(row):
    if row.get("correct"):
        return "PASS"
    return "PART" if float(row.get("score") or 0) > 0 else "FAIL"


def _check_report(report):
    if (
        not isinstance(report, dict)
        or "model" not in report
        or "per_task" not in report
    ):
        raise ValueError(
            "not a subset report: expected a JSON object with 'model' and 'per_task'"
        )
    return report


def render_report(reports):
    """Render one or more subset reports as Markdown tables."""
    reports = [_check_report(r) for r in reports]
    lines = []

    if len(reports) > 1:
        lines.append("## Comparison")
        lines.append("")
        lines.append("| Model | Correct | Accuracy | Wall time |")
        lines.append("|---|---|---|---|")
        for r in reports:
            lines.append(
                f"| {r['model']} | {r.get('correct', '?')}/{r.get('total', len(r['per_task']))} "
                f"| {float(r.get('accuracy') or 0) * 100:.1f}% | {r.get('wall_seconds', '?')}s |"
            )
        lines.append("")

    for r in reports:
        lines.append(f"## {r['model']}")
        lines.append("")
        lines.append(
            f"{r.get('correct', '?')}/{r.get('total', len(r['per_task']))} correct "
            f"({float(r.get('accuracy') or 0) * 100:.1f}%), "
            f"{r.get('wall_seconds', '?')}s wall time"
        )
        lines.append("")
        lines.append("| Task | Category | Result | Score | Duration (ms) |")
        lines.append("|---|---|---|---|---|")
        for row in r["per_task"]:
            lines.append(
                f"| {row.get('task_id', '?')} | {row.get('category', '?')} "
                f"| {_result_label(row)} | {float(row.get('score') or 0):.2f} "
                f"| {row.get('duration_ms', '?')} |"
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


# --- run -----------------------------------------------------------------


def ollama_reachable(url=None, timeout=2.0):
    try:
        with urllib.request.urlopen(url or OLLAMA_TAGS_URL, timeout=timeout) as resp:
            return resp.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def _cmd_run(args):
    if not ollama_reachable():
        print(
            f"Ollama is not reachable at {OLLAMA_TAGS_URL}. "
            "The harness talks to a local Ollama server: start it and pull "
            f"the model first (ollama pull {args.model}), then retry.",
            file=sys.stderr,
        )
        return 2
    try:
        import run_subset
    except ImportError as e:
        print(
            f"cannot import the eval harness ({e}). Install the eval extras "
            'first: pip install -e ".[eval]"',
            file=sys.stderr,
        )
        return 2

    argv = ["run_subset.py", "--model", args.model]
    if args.out:
        argv += ["--out", args.out]
    old_argv = sys.argv
    sys.argv = argv
    try:
        run_subset.main()
        return 0
    except SystemExit as e:
        return int(e.code or 0)
    finally:
        sys.argv = old_argv


# --- entry point ---------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(
        prog="sar-eval",
        description="Small-agent reliability evaluation toolkit",
    )
    sub = parser.add_subparsers(dest="command")

    p_tasks = sub.add_parser("tasks", help="list the capability suite")
    p_tasks.add_argument("--category", default=None, help="filter by category value")
    p_tasks.add_argument("--json", action="store_true", help="emit JSON")

    sub.add_parser("subset", help="print the fixed 8-task reproducibility subset")

    p_run = sub.add_parser("run", help="run the subset against a local Ollama model")
    p_run.add_argument("--model", default="llama3.2:3b")
    p_run.add_argument("--out", default="", help="output JSON path")

    p_report = sub.add_parser("report", help="render subset report JSON as Markdown")
    p_report.add_argument("reports", nargs="+", help="report JSON file(s)")

    sub.add_parser("version", help="print the sar-eval version")

    args = parser.parse_args(argv)

    if args.command == "tasks":
        rows = list_tasks(args.category)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            counts = Counter(r["category"] for r in rows)
            for row in rows:
                print(
                    f"{row['id']:<8} {row['category']:<22} "
                    f"d{row['difficulty']}  {row['description']}"
                )
            print(f"\n{len(rows)} tasks across {len(counts)} categories")
        return 0

    if args.command == "subset":
        ids = subset_ids()
        print(" ".join(ids))
        print(f"{len(ids)} tasks (first task of each category, greedy, seed 42)")
        return 0

    if args.command == "run":
        return _cmd_run(args)

    if args.command == "report":
        try:
            reports = []
            for path in args.reports:
                with open(path, encoding="utf-8") as f:
                    reports.append(_check_report(json.load(f)))
        except (OSError, ValueError, json.JSONDecodeError) as e:
            print(f"error: {e}", file=sys.stderr)
            return 2
        print(render_report(reports), end="")
        return 0

    if args.command == "version":
        print(VERSION)
        return 0

    parser.print_help()
    return 2


if __name__ == "__main__":
    sys.exit(main())
