"""The investigation report reads Halo's trajectories file: it averages the stored scores, counts how episodes ended
and whether they queried the root service, and splits by fault family."""

import json

import pytest

from scripts.grounded_pager import generate, investigation_report, task
from scripts.grounded_pager.investigation import OUTCOME_METRICS

SEEDS = (task.SPLITS["gate"].first_seed, task.SPLITS["gate"].first_seed + 1)


def _episode(
    seed: int, service: str, scores: dict | None, calls: int, *, completed: bool, truncated: bool, lost: bool = False
) -> dict:
    call = {"id": "c1", "function": {"name": "read_logs", "arguments": json.dumps({"service": service})}}
    info = {"completed": completed, "pager_calls": calls}
    if scores is not None:
        info["pager_scores"] = scores
    return {
        "type": "episode",
        "id": f"gp-gate-{seed}",
        "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}],
        "truncated": truncated,
        "generation_error": "timeout" if lost else None,
        "info": info,
    }


def test_summary_averages_scores_and_marks_the_root_query(tmp_path):
    first, second = (generate.build_incident("gate", seed) for seed in SEEDS)
    full = dict.fromkeys(OUTCOME_METRICS, 1.0) | {"cited_unseen": 0.0}
    lines = [
        {"type": "meta", "model": "m"},
        _episode(SEEDS[0], first.item["root_service"], full, 3, completed=True, truncated=False),
        _episode(SEEDS[1], "no_such_service", None, 8, completed=False, truncated=True),
        _episode(SEEDS[1] + 1, "x", full, 2, completed=True, truncated=False, lost=True),
    ]
    path = tmp_path / "trajectories.jsonl"
    path.write_text("".join(json.dumps(line) + "\n" for line in lines), encoding="utf-8")
    summary = investigation_report.summarize(investigation_report.read_episodes(path))
    assert summary["n"] == 2 and summary["lost"] == [f"gp-gate-{SEEDS[1] + 1}"]
    assert summary["exact_acc"] == 0.5 and summary["grounded_correct"] == 0.5
    assert summary["completed"] == 0.5 and summary["truncated"] == 0.5
    assert summary["tool_calls"] == 5.5 and summary["used_tools"] == 1.0
    assert summary["queried_root"] == (0.5 if second.item["root_service"] != "no_such_service" else 1.0)
    families = summary["by_fault_family"]
    assert sum(entry["n"] for entry in families.values()) == 2
    assert families[first.item["fault_family"]]["exact_acc"] >= 0.5


def test_an_episode_the_environment_never_ran_is_refused(tmp_path):
    crashed = {"type": "episode", "id": f"gp-gate-{SEEDS[0]}", "reward": 0.0, "success": False, "stats": {}}
    path = tmp_path / "trajectories.jsonl"
    path.write_text(json.dumps(crashed) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="raised in the environment"):
        investigation_report.summarize(investigation_report.read_episodes(path))


def test_an_empty_file_is_refused(tmp_path):
    path = tmp_path / "trajectories.jsonl"
    path.write_text(json.dumps({"type": "meta"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="no episode"):
        investigation_report.summarize(investigation_report.read_episodes(path))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
