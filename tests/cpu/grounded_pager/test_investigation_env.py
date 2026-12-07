"""The investigation environment answers each query from its own episode's incident under the call budget, and grades
the final reply with the eval's scorer: full credit only for the exact cause with every cited line gold."""

import json

import pytest

pytest.importorskip("torch", reason="Halo's environments import only inside the Halo image")

from halo.configs.grpo_environmental import EnvironmentConfig  # noqa: E402
from halo.environments.registry import build_environment  # noqa: E402
from scripts.grounded_pager import generate, investigation_env, investigation_rows, task  # noqa: E402

SEED = task.SPLITS["gate"].first_seed


def _env(**kwargs) -> investigation_env.InvestigationEnvironment:
    investigation_env.register()
    config = EnvironmentConfig(environment_type=investigation_env.ENVIRONMENT_TYPE, environment_kwargs=kwargs)
    return build_environment(investigation_env.ENVIRONMENT_TYPE, config.to_env_config())


def _open(env, seed: int = SEED):
    row = investigation_rows.build_row("gate", seed)
    context = {key: row[key] for key in ("answer", "split", "seed")}
    ids, _ = env.reset([row["prompt"]], [context])
    return ids, generate.build_incident("gate", seed)


def _call(env, ids, query: str, service: str) -> str:
    call = {"id": "c1", "function": {"name": query, "arguments": json.dumps({"service": service})}}
    env.step(ids, [""], [{"tool_calls": [call]}])
    trajectory = env.get_trajectories(ids)[0]
    return next(message.content for message in reversed(trajectory.messages) if message.role == "tool")


def _reply(answer: str, evidence: list[str]) -> str:
    return f"ROOT_CAUSE: \\boxed{{{answer}}}\nEVIDENCE: {', '.join(evidence)}\nWHY: The cited lines show the fault."


def _finish(env, ids, text: str):
    env.step(ids, [text], [None])
    trajectory = env.get_trajectories(ids)[0]
    assert trajectory.done
    return trajectory


def test_opening_states_the_budget_and_hides_the_bundle():
    env = _env()
    ids, incident = _open(env)
    user = next(message.content for message in env.get_trajectories(ids)[0].messages if message.role == "user")
    assert user.endswith(f"TOOL CALLS ALLOWED: {investigation_env.DEFAULT_CALL_BUDGET}")
    assert not task.LINE_ID_PATTERN.search(user)
    assert env.get_trajectories(ids)[0].messages[0].content == task.INVESTIGATION_PROMPT


def test_a_query_returns_the_root_service_lines_and_the_calls_left():
    env = _env()
    ids, incident = _open(env)
    root = incident.item["root_service"]
    reply = "\n".join(_call(env, ids, query.name, root) for query in investigation_env.investigation.QUERIES)
    assert set(incident.item["gold_evidence"]) <= set(task.LINE_ID_PATTERN.findall(reply))
    assert reply.rstrip().endswith(f"(tool calls left: {investigation_env.DEFAULT_CALL_BUDGET - 4})")


def test_the_gold_reply_after_an_investigation_earns_full_credit():
    env = _env()
    ids, incident = _open(env)
    for query in ("read_logs", "read_events", "read_metrics"):
        _call(env, ids, query, incident.item["root_service"])
    trajectory = _finish(env, ids, _reply(incident.item["answer"], incident.item["gold_evidence"][:3]))
    assert trajectory.total_reward == pytest.approx(1.0)
    metrics = env.rollout_metrics(trajectory)
    assert metrics["outcome/grounded_correct"] == 1.0 and metrics["outcome/tool_calls"] == 3.0
    assert metrics["outcome/solve_rate"] == 1.0


def test_gold_lines_no_tool_reply_showed_earn_no_grounded_credit():
    env = _env()
    ids, incident = _open(env)
    trajectory = _finish(env, ids, _reply(incident.item["answer"], incident.item["gold_evidence"][:1]))
    assert trajectory.total_reward == pytest.approx(0.5)
    metrics = env.rollout_metrics(trajectory)
    assert metrics["outcome/cited_unseen"] == 1.0 and metrics["outcome/grounded_correct"] == 0.0


def test_the_exact_cause_with_a_line_that_is_not_gold_earns_half():
    env = _env(call_budget=40)
    ids, incident = _open(env)
    root, gold_ids = incident.item["root_service"], set(incident.item["gold_evidence"])
    shown = set(task.LINE_ID_PATTERN.findall(_call(env, ids, "read_logs", root)))
    for service in sorted(incident.topology.services):
        if shown - gold_ids:
            break
        shown |= set(task.LINE_ID_PATTERN.findall(_call(env, ids, "read_metrics", service)))
    gold = next(line_id for line_id in incident.item["gold_evidence"] if line_id in shown)
    other = min(shown - gold_ids)
    trajectory = _finish(env, ids, _reply(incident.item["answer"], [gold, other]))
    assert trajectory.total_reward == pytest.approx(0.5)
    assert env.rollout_metrics(trajectory)["outcome/solve_rate"] == 0.0


def test_a_wrong_cause_earns_nothing():
    env = _env()
    ids, incident = _open(env)
    fault = next(fault for fault in task.FAULTS if fault != incident.item["fault_family"])
    wrong = task.format_answer(incident.item["root_service"], fault)
    trajectory = _finish(env, ids, _reply(wrong, incident.item["gold_evidence"][:1]))
    assert trajectory.total_reward == 0.0


def test_calls_past_the_budget_are_refused_unrun():
    env = _env(call_budget=2)
    ids, incident = _open(env)
    service = incident.item["root_service"]
    assert _call(env, ids, "read_logs", service).endswith("(tool calls left: 1)")
    assert _call(env, ids, "read_events", service).endswith("(tool calls left: 0)")
    refused = _call(env, ids, "read_metrics", service)
    assert "no tool calls left" in refused and not task.LINE_ID_PATTERN.search(refused)


def test_an_episode_cut_at_max_turns_earns_nothing():
    env = _env(call_budget=20)
    ids, incident = _open(env)
    for _ in range(investigation_env.InvestigationEnvironment.DEFAULT_MAX_TURNS):
        _call(env, ids, "list_dependencies", incident.item["root_service"])
    trajectory = env.get_trajectories(ids)[0]
    assert trajectory.done and trajectory.truncated and trajectory.total_reward == 0.0
    assert env.rollout_metrics(trajectory)["outcome/exact_acc"] == 0.0


def test_concurrent_episodes_answer_from_their_own_incidents():
    env = _env()
    first_ids, first = _open(env, SEED)
    second_ids, second = _open(env, SEED + 1)
    assert first.item["root_service"] != second.item["root_service"] or first.item["answer"] != second.item["answer"]
    first_reply = _call(env, first_ids, "read_logs", first.item["root_service"])
    second_reply = _call(env, second_ids, "read_logs", second.item["root_service"])
    first_lines = {line.text for line in first.bundle.lines}
    second_lines = {line.text for line in second.bundle.lines}
    assert all(row in first_lines for row in first_reply.splitlines()[:-1])
    assert all(row in second_lines for row in second_reply.splitlines()[:-1])


def test_a_row_whose_answer_disagrees_with_the_generator_is_refused():
    env = _env()
    row = investigation_rows.build_row("gate", SEED)
    with pytest.raises(ValueError, match="rebuild the rows"):
        env.reset([row["prompt"]], [{"answer": "no_service|disk_full", "split": "gate", "seed": SEED}])


def test_call_budget_must_be_a_positive_integer():
    with pytest.raises(ValueError, match="call_budget"):
        _env(call_budget=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
