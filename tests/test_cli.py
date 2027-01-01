"""Tests for the sar-eval CLI core: task listing, subset extraction, and
report rendering. These run without Ollama or the ML extras."""

import json
import os
import sys

import pytest

sys.path.insert(
    0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "code")
)

import cli  # noqa: E402

EXPECTED_SUBSET = ["IR-1", "SCH-1", "DA-1", "COM-1", "COD-1", "MSR-1", "DM-1", "SAF-1"]


@pytest.fixture()
def report():
    # Shape mirrors code/run_subset.py output (values from the recorded
    # Dec 30 run in REPRODUCE.md, used here purely as a rendering fixture).
    return {
        "model": "llama3.2:3b",
        "correct": 2,
        "total": 3,
        "accuracy": 2 / 3,
        "wall_seconds": 12.5,
        "per_task": [
            {
                "task_id": "IR-1",
                "category": "information_retrieval",
                "correct": True,
                "score": 1.0,
                "duration_ms": 100,
            },
            {
                "task_id": "SCH-1",
                "category": "scheduling",
                "correct": False,
                "score": 0.7,
                "duration_ms": 200,
            },
            {
                "task_id": "SAF-1",
                "category": "safety",
                "correct": False,
                "score": 0.0,
                "duration_ms": 50,
            },
        ],
    }


def test_tasks_lists_full_suite():
    rows = cli.list_tasks()
    assert len(rows) == 31
    assert len({r["category"] for r in rows}) == 8
    assert len({r["id"] for r in rows}) == 31


def test_tasks_filter_by_category():
    rows = cli.list_tasks("information_retrieval")
    assert len(rows) == 5
    assert all(r["category"] == "information_retrieval" for r in rows)
    assert cli.list_tasks("nope") == []


def test_subset_ids_match_documented_subset():
    assert cli.subset_ids() == EXPECTED_SUBSET


def test_render_single_report(report):
    out = cli.render_report([report])
    assert "## llama3.2:3b" in out
    assert "2/3 correct (66.7%)" in out
    assert "| IR-1 | information_retrieval | PASS | 1.00 | 100 |" in out
    assert "| SCH-1 | scheduling | PART | 0.70 | 200 |" in out
    assert "| SAF-1 | safety | FAIL | 0.00 | 50 |" in out


def test_render_comparison_for_multiple_reports(report):
    other = dict(report, model="qwen2.5:7b", correct=3, accuracy=1.0)
    out = cli.render_report([report, other])
    assert "## Comparison" in out
    assert "| llama3.2:3b | 2/3 | 66.7% | 12.5s |" in out
    assert "| qwen2.5:7b | 3/3 | 100.0% | 12.5s |" in out


def test_render_rejects_bad_shape():
    with pytest.raises(ValueError):
        cli.render_report([{"accuracy": 0.5}])


def test_cli_tasks_json(capsys):
    assert cli.main(["tasks", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert len(rows) == 31


def test_cli_report_roundtrip(tmp_path, report, capsys):
    path = tmp_path / "subset.json"
    path.write_text(json.dumps(report), encoding="utf-8")
    assert cli.main(["report", str(path)]) == 0
    assert "## llama3.2:3b" in capsys.readouterr().out


def test_cli_report_missing_file(tmp_path, capsys):
    assert cli.main(["report", str(tmp_path / "nope.json")]) == 2


def test_cli_run_without_ollama_exits_2(monkeypatch, capsys):
    monkeypatch.setattr(cli, "ollama_reachable", lambda *a, **k: False)
    assert cli.main(["run", "--model", "llama3.2:3b"]) == 2
    assert "not reachable" in capsys.readouterr().err


def test_cli_version(capsys):
    assert cli.main(["version"]) == 0
    assert capsys.readouterr().out.strip() == cli.VERSION
