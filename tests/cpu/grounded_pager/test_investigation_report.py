"""The investigation report reads Halo's trajectories file: it averages the stored scores, counts how episodes ended
and whether they queried the root service, and splits by fault family."""

import json
import statistics

import pytest

from scripts.grounded_pager import generate, investigation_report, task
from scripts.grounded_pager.investigation import OUTCOME_METRICS

pytestmark = pytest.mark.cpu

SEEDS = (task.SPLITS["gate"].first_seed, task.SPLITS["gate"].first_seed + 1)
HELDOUT_FIRST = task.SPLITS["heldout"].first_seed


def _episode(
    seed: int,
    service: str,
    scores: dict | None,
    calls: int,
    *,
    completed: bool,
    truncated: bool,
    lost: bool = False,
    split: str = "gate",
    sampling_seed: int = 0,
    messages: list[dict] | None = None,
    eval_stats: dict | None = None,
) -> dict:
    call = {"id": "c1", "function": {"name": "read_logs", "arguments": json.dumps({"service": service})}}
    info: dict = {"completed": completed, "pager_calls": calls}
    if scores is not None:
        info["pager_scores"] = scores
    if eval_stats is not None:
        info["eval_stats"] = eval_stats
    return {
        "type": "episode",
        "id": f"gp-{split}-{seed}",
        "sampling_seed": sampling_seed,
        "messages": messages if messages is not None else [{"role": "assistant", "content": "", "tool_calls": [call]}],
        "truncated": truncated,
        "generation_error": "timeout" if lost else None,
        "info": info,
    }


def _full_scores() -> dict[str, float]:
    return dict.fromkeys(OUTCOME_METRICS, 1.0) | {"cited_unseen": 0.0}


def _ungrounded_scores() -> dict[str, float]:
    return {"exact_acc": 1.0, "grounded_correct": 0.0, "format_ok": 1.0, "evidence_precision": 0.0, "cited_unseen": 0.0}


def _wrong_scores() -> dict[str, float]:
    return dict.fromkeys(OUTCOME_METRICS, 0.0)


def test_summary_averages_scores_and_marks_the_root_query(tmp_path):
    first, second = (generate.build_incident("gate", seed) for seed in SEEDS)
    full = _full_scores()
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
    assert summary["valid_tool_call_rate"] == pytest.approx(0.5)
    assert summary["tool_calls_per_correct_answer"] == 3.0
    assert summary["tool_calls_per_grounded_correct"] == 3.0
    families = summary["by_fault_family"]
    assert sum(entry["n"] for entry in families.values()) == 2
    assert families[first.item["fault_family"]]["exact_acc"] >= 0.5


def test_valid_tool_call_rate_checks_parse_tool_and_topology_service():
    incident = generate.build_incident("gate", SEEDS[0])
    root = incident.item["root_service"]
    other_incident = generate.build_incident("heldout", HELDOUT_FIRST)
    foreign_only = sorted(set(other_incident.topology.services) - set(incident.topology.services))
    assert foreign_only
    messages = [
        {
            "role": "assistant",
            "content": '<tool_call>{"name": "read_logs", "arguments": {bad}}</tool_call>',
            "tool_calls": [
                {"id": "1", "function": {"name": "read_logs", "arguments": json.dumps({"service": root})}},
                {"id": "2", "function": {"name": "grep_logs", "arguments": json.dumps({"service": root})}},
                {"id": "3", "function": {"name": "read_metrics", "arguments": json.dumps({"service": foreign_only[0]})}},
                {"id": "4", "function": {"name": "read_events", "arguments": "{not-json"}},
                {"id": "5", "function": {"name": "read_logs", "arguments": json.dumps({"service": root, "extra": 1})}},
            ],
        },
        {
            "role": "assistant",
            "content": "<tool_call>partial",
            "cut_tool_calls": [{"id": "6", "function": {"name": "read_logs", "arguments": ""}}],
        },
    ]
    ep = _episode(SEEDS[0], root, _full_scores(), 2, completed=True, truncated=False, messages=messages)
    summary = investigation_report.summarize([ep])
    # 7 attempts (5 tool_calls + 1 cut_tool_calls + 1 unparsed <tool_call> in content), 1 valid.
    assert summary["total_tool_call_attempts"] == 7
    assert summary["total_valid_tool_calls"] == 1
    assert summary["valid_tool_call_rate"] == pytest.approx(round(1 / 7, 4))

    no_calls = _episode(SEEDS[0], root, _wrong_scores(), 0, completed=True, truncated=False, messages=[])
    assert investigation_report.summarize([no_calls])["valid_tool_call_rate"] is None


def test_tool_calls_per_correct_answer_and_ungrounded_share_and_turn_rates():
    first, second, third = (generate.build_incident("gate", SEEDS[0] + idx) for idx in range(3))
    ep1 = _episode(
        SEEDS[0],
        first.item["root_service"],
        _full_scores(),
        2,
        completed=True,
        truncated=False,
        eval_stats={"empty_turns": 1, "length_capped": False},
    )
    ep2 = _episode(
        SEEDS[0] + 1,
        second.item["root_service"],
        _ungrounded_scores(),
        6,
        completed=True,
        truncated=False,
        eval_stats={"empty_turns": 0, "length_capped": True},
    )
    ep3 = _episode(SEEDS[0] + 2, third.item["root_service"], _wrong_scores(), 8, completed=True, truncated=False)
    summary = investigation_report.summarize([ep1, ep2, ep3])
    assert summary["tool_calls_per_correct_answer"] == 4.0
    assert summary["tool_calls_per_grounded_correct"] == 2.0
    assert summary["ungrounded_share"] == 0.5
    assert summary["empty_turns_rate"] == pytest.approx(round(1 / 3, 4))
    assert summary["length_capped_rate"] == pytest.approx(round(1 / 3, 4))

    wrong_only = investigation_report.summarize([ep3])
    assert wrong_only["tool_calls_per_correct_answer"] is None
    assert wrong_only["tool_calls_per_grounded_correct"] is None
    assert wrong_only["ungrounded_share"] is None


def test_realworld_and_multihyphen_id_resolution(tmp_path, monkeypatch):
    rw_path = tmp_path / "incidents.jsonl"
    monkeypatch.setattr(investigation_report, "_REALWORLD_PATH", rw_path)
    bundle = (
        "INCIDENT: alert \"api_edge http_5xx > 5%\" fired at 2026-04-01T00:05:00Z\n"
        "WINDOW: 2026-04-01T00:00:00Z to 2026-04-01T00:10:00Z\n"
        "SERVICE MAP:\n"
        "api_edge -> auth_svc\n"
        "METRICS (5 min before -> last 5 min):\n"
        "L001 auth_svc ntp_offset 0 -> 240 s"
    )
    rw_path.write_text(
        json.dumps(
            {
                "id": "rw-custom-clock-01",
                "split": "realworld",
                "answer": "auth_svc|clock_skew",
                "gold_evidence": ["L001"],
                "prompt": [{"role": "system", "content": "s"}, {"role": "user", "content": bundle}],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    call = {"id": "c1", "function": {"name": "read_metrics", "arguments": json.dumps({"service": "auth_svc"})}}
    ep = {
        "type": "episode",
        "id": "rw-custom-clock-01",
        "messages": [{"role": "assistant", "content": "", "tool_calls": [call]}],
        "truncated": False,
        "info": {"completed": True, "pager_calls": 1, "pager_scores": _full_scores()},
    }
    summary = investigation_report.summarize([ep])
    assert summary["grounded_correct"] == 1.0
    assert summary["valid_tool_call_rate"] == 1.0
    assert summary["queried_root"] == 1.0
    assert "clock_skew" in summary["by_fault_family"]


def test_three_seed_aggregation_and_paired_ci_comparison(tmp_path, capsys):
    n_items = 20
    seeds_list = range(HELDOUT_FIRST, HELDOUT_FIRST + n_items)
    incidents = [generate.build_incident("heldout", seed) for seed in seeds_list]

    base_paths, trained_paths = [], []
    for sampling_seed in (0, 1, 2):
        base_rows = []
        trained_rows = []
        for idx, inc in enumerate(incidents):
            root = inc.item["root_service"]
            base_ok = idx < 4  # 20% grounded
            trained_ok = idx < 16  # 80% grounded (+60% paired gain)
            base_rows.append(
                _episode(
                    inc.item["seed"],
                    root if base_ok else "bad_svc",
                    _full_scores() if base_ok else _wrong_scores(),
                    6,
                    completed=True,
                    truncated=False,
                    split="heldout",
                    sampling_seed=sampling_seed,
                )
            )
            trained_rows.append(
                _episode(
                    inc.item["seed"],
                    root,
                    _full_scores() if trained_ok else _wrong_scores(),
                    3,
                    completed=True,
                    truncated=False,
                    split="heldout",
                    sampling_seed=sampling_seed,
                )
            )
        base_file = tmp_path / f"base-seed{sampling_seed}.jsonl"
        trained_file = tmp_path / f"trained-seed{sampling_seed}.jsonl"
        meta = {"type": "meta", "seed": sampling_seed}
        base_file.write_text("".join(json.dumps(r) + "\n" for r in [meta, *base_rows]), encoding="utf-8")
        trained_file.write_text("".join(json.dumps(r) + "\n" for r in [meta, *trained_rows]), encoding="utf-8")
        base_paths.append(base_file)
        trained_paths.append(trained_file)

    agg = investigation_report.summarize_files(trained_paths)
    assert agg["n_seeds"] == 3
    assert agg["mean"]["grounded_correct"] == pytest.approx(0.8)
    assert agg["std"]["grounded_correct"] == 0.0

    cmp = investigation_report.compare_files(base_paths, trained_paths, n_bootstrap=500, ci_seed=42)
    assert cmp["n_paired"] == n_items
    gc_diff = cmp["paired_diff"]["grounded_correct"]
    assert gc_diff["base_mean"] == pytest.approx(0.2)
    assert gc_diff["trained_mean"] == pytest.approx(0.8)
    assert gc_diff["diff"] == pytest.approx(0.6)
    assert gc_diff["ci_low"] > 0.0 and gc_diff["ci_high"] <= 1.0
    assert gc_diff["significant"] is True
    assert gc_diff["se"] == pytest.approx(
        statistics.stdev([0.0] * 4 + [1.0] * 12 + [0.0] * 4) / (n_items**0.5), abs=1e-3
    )

    # Identical runs produce diff == 0 and significant == False.
    null_cmp = investigation_report.compare_files(base_paths, base_paths, n_bootstrap=500, ci_seed=42)
    assert null_cmp["paired_diff"]["grounded_correct"]["diff"] == 0.0
    assert null_cmp["paired_diff"]["grounded_correct"]["significant"] is False

    # CLI multi-file and --base/--trained invocations.
    investigation_report.main([str(p) for p in trained_paths])
    cli_agg = json.loads(capsys.readouterr().out)
    assert cli_agg["n_seeds"] == 3
    investigation_report.main(["--base", *(str(p) for p in base_paths), "--trained", *(str(p) for p in trained_paths)])
    cli_cmp = json.loads(capsys.readouterr().out)
    assert cli_cmp["n_paired"] == n_items


def test_compare_paired_rejects_disjoint_items_and_bad_confidence():
    first = generate.build_incident("gate", SEEDS[0])
    second = generate.build_incident("gate", SEEDS[1])
    ep1 = _episode(SEEDS[0], first.item["root_service"], _full_scores(), 2, completed=True, truncated=False)
    ep2 = _episode(SEEDS[1], second.item["root_service"], _full_scores(), 2, completed=True, truncated=False)
    with pytest.raises(ValueError, match="no common item ids"):
        investigation_report.compare_paired([[ep1]], [[ep2]])
    with pytest.raises(ValueError, match="confidence"):
        investigation_report.compare_paired([[ep1]], [[ep1]], confidence=1.5)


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
