"""Teacher investigations keep only clean grounded-correct episodes and write them as Halo SFT tool-call rows."""

import io
import json
import urllib.error
import urllib.request

import pytest

from scripts.grounded_pager import generate, investigation_eval_local, investigation_teacher, task
from scripts.grounded_pager.investigation_eval_local import TurnOutput

FIRST = task.SPLITS["train"].first_seed
N = 4


class ScriptedTeacher:
    """Reads the root service's logs, then answers: the gold answer on even seeds, a wrong service on odd ones."""

    def __init__(self, incidents):
        self.by_opening = {incident.bundle.text.split("\n", 2)[0]: incident for incident in incidents}

    def begin_seed(self, seed):
        return None

    def generate_turns(self, conversations, tools, seed, turn):
        return [self._turn(conversation, turn) for conversation in conversations]

    def _turn(self, conversation, turn):
        incident = self.by_opening[conversation[1]["content"].split("\n", 1)[0]]
        item = incident.item
        if turn == 0:
            call = {
                "id": "c0",
                "type": "function",
                "function": {"name": "read_logs", "arguments": json.dumps({"service": item["root_service"]})},
            }
            return TurnOutput(raw_text="", content="", tool_calls=[call], prompt_tokens=100, completion_tokens=10)
        shown = set(task.LINE_ID_PATTERN.findall(conversation[-1]["content"]))
        gold = [line_id for line_id in item["gold_evidence"] if line_id in shown][:2]
        answer = item["answer"] if item["seed"] % 2 == 0 else f"nowhere|{item['fault_family']}"
        reply = f"ROOT_CAUSE: \\boxed{{{answer}}}\nEVIDENCE: {', '.join(gold)}\nWHY: The cited lines show the fault."
        return TurnOutput(raw_text=reply, content=reply, prompt_tokens=200, completion_tokens=30)


def _episodes():
    records = investigation_teacher.build_records("train", FIRST, N)
    backend = ScriptedTeacher([record["_incident"] for record in records])
    return investigation_eval_local.run_split_seed(backend, records, split="train", seed=0)


def test_only_clean_grounded_episodes_become_rows():
    episodes = _episodes()
    kept = [episode for episode in episodes if investigation_teacher.is_clean_success(episode)]
    assert [episode["id"] for episode in kept] == [f"gp-train-{FIRST}", f"gp-train-{FIRST + 2}"]
    row = investigation_teacher.sft_row(kept[0], investigation_eval_local.investigation_tools_schema(), "stub: t")
    assert "prompt" not in row and row["teacher"] == "stub: t" and row["split"] == "train"
    assert [message["role"] for message in row["messages"]] == ["system", "user", "assistant", "tool", "assistant"]
    assert row["messages"][2]["tool_calls"][0]["function"]["name"] == "read_logs"
    assert row["answer"] == generate.build_incident("train", FIRST).item["answer"]
    assert {tool["function"]["name"] for tool in row["tools"]} == {
        "read_logs",
        "read_metrics",
        "read_events",
        "list_dependencies",
    }


def test_a_nudged_episode_is_not_clean():
    episode = next(e for e in _episodes() if investigation_teacher.is_clean_success(e))
    episode["messages"].insert(3, {"role": "user", "content": "nudge"})
    assert not investigation_teacher.is_clean_success(episode)


def test_usage_counts_prompt_and_completion_tokens_and_prices_them():
    summary = investigation_teacher.usage_summary(_episodes(), 2, price_in=1.0, price_out=2.0)
    assert summary["prompt_tokens"] == N * 300 and summary["completion_tokens"] == N * 40
    assert summary["cost_usd"] == pytest.approx((N * 300 * 1.0 + N * 40 * 2.0) / 1_000_000)
    assert summary["keep_rate"] == 0.5


def _backend():
    sampling = investigation_eval_local.INVESTIGATION_SAMPLING
    return investigation_eval_local.OpenAIAgentBackend("http://teacher.invalid/v1", "m", sampling, 1, None)


def _http_error(code):
    return urllib.error.HTTPError("http://teacher.invalid/v1/chat/completions", code, "err", {}, io.BytesIO(b""))


def test_a_server_error_is_retried_and_a_client_error_is_not(monkeypatch):
    reply = {"choices": [{"message": {"content": "done"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": 7}}
    calls = []

    def flaky(request, timeout):
        calls.append(1)
        if len(calls) == 1:
            raise _http_error(500)
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(investigation_eval_local, "RETRY_BACKOFF_SECONDS", 0.0)
    monkeypatch.setattr(urllib.request, "urlopen", flaky)
    turn = _backend()._complete([{"role": "user", "content": "x"}], [], 0, 0)
    assert len(calls) == 2 and turn.content == "done" and turn.prompt_tokens == 7

    def refused(request, timeout):
        raise _http_error(400)

    monkeypatch.setattr(urllib.request, "urlopen", refused)
    with pytest.raises(urllib.error.HTTPError):
        _backend()._complete([{"role": "user", "content": "x"}], [], 0, 0)


def test_the_fault_filter_keeps_only_those_faults():
    records = investigation_teacher.build_records("train", FIRST, 40, ("disk_full",))
    assert records and {record["fault_family"] for record in records} == {"disk_full"}
    with pytest.raises(ValueError, match="never occur"):
        investigation_teacher.build_records("train", FIRST, 5, ("clock_skew",))


def test_seeds_outside_train_are_refused():
    with pytest.raises(ValueError, match="outside"):
        investigation_teacher.build_records(
            "train", task.SPLITS["train"].first_seed + task.SPLITS["train"].size - 1, 2
        )


def test_shared_dependency_incidents_are_a_teacher_source():
    first = task.SPLITS["train_shared"].first_seed
    records = investigation_teacher.build_records("train_shared", first, 5)
    assert [record["id"] for record in records] == [f"gp-train_shared-{first + offset}" for offset in range(5)]
    assert all(record["_incident"].hub is not None for record in records)
    with pytest.raises(ValueError, match="not a training split"):
        investigation_teacher.build_records("val_shared", task.SPLITS["val_shared"].first_seed, 1)
    with pytest.raises(ValueError, match="never occur"):
        investigation_teacher.build_records("train_shared", first, 5, ("disk_full",))


def test_silent_metric_incidents_are_a_teacher_source():
    first = task.SPLITS["train_metrics"].first_seed
    records = investigation_teacher.build_records("train_metrics", first, 5)
    assert [record["id"] for record in records] == [f"gp-train_metrics-{first + offset}" for offset in range(5)]
    with pytest.raises(ValueError, match="not a training split"):
        investigation_teacher.build_records("val_metrics", task.SPLITS["val_metrics"].first_seed, 1)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
