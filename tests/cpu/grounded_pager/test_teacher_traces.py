"""Grounded Pager teacher traces against a local stub chat server: the keep filter, one trace per item, the
resumable cache, retries on 429, the bearer token and the ``sample_completions`` rows."""

import json
import threading
import urllib.error
from collections.abc import Callable
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.grounded_pager import chat_sampling, generate, sample_completions, scoring, teacher_traces

LABEL = "stub: teacher-1"
PROVENANCE = ("id", "split", "seed", "generator_version", "fault_family", "topology_hash")


def reply(item: dict, answer: str | None = None, evidence: list[str] | None = None) -> str:
    cited = ", ".join(evidence or item["gold_evidence"][:1])
    return f"ROOT_CAUSE: \\boxed{{{answer or item['answer']}}}\nEVIDENCE: {cited}\nWHY: The cited line shows it."


def other_line(item: dict) -> str:
    return sorted(scoring.bundle_line_ids(item) - set(item["gold_evidence"]))[0]


def wrong(item: dict) -> str:
    service, fault = item["answer"].split("|")
    return reply(item, answer=f"{service}|{'disk_full' if fault != 'disk_full' else 'dns_failure'}")


class StubChatServer:
    """Serves ``/v1/chat/completions`` from ``respond(body, request_number)``, which returns (status, content)."""

    def __init__(self, respond: Callable[[dict, int], tuple[int, str]]):
        self.bodies: list[dict] = []
        self.authorizations: list[str | None] = []
        lock = threading.Lock()
        stub = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                with lock:
                    stub.bodies.append(body)
                    stub.authorizations.append(self.headers.get("Authorization"))
                    status, content = respond(body, len(stub.bodies))
                payload = json.dumps({"choices": [{"message": {"content": content}}]}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.base_url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def __enter__(self):
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        return self

    def __exit__(self, *exc):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def items() -> list[dict]:
    return generate.build_items("train", 4)


@pytest.fixture(autouse=True)
def no_backoff(monkeypatch):
    monkeypatch.setattr(chat_sampling, "BACKOFF_SECONDS", 0.0)


def scripted(items: list[dict], script: dict[int, list[Callable[[dict], str]]]):
    """A responder that answers item seed ``s``, request seed ``k`` with ``script[s][k](item)``."""
    by_bundle = {scoring.user_turn(item["prompt"]): item for item in items}

    def respond(body: dict, _: int) -> tuple[int, str]:
        item = by_bundle[body["messages"][1]["content"]]
        return 200, script[item["seed"]][body["seed"]](item)

    return respond


def teacher_argv(server: StubChatServer, tmp_path, n: int = 4) -> list[str]:
    return [
        *("--base_url", server.base_url, "--model", "teacher-1", "--teacher_label", LABEL),
        *("--n", str(n), "--cache", str(tmp_path / "cache"), "--out", str(tmp_path / "traces.jsonl")),
    ]


def read_rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_only_a_correct_grounded_completion_is_kept(items):
    item = items[0]
    assert teacher_traces.is_kept(item, reply(item))
    assert teacher_traces.is_kept(item, reply(item, evidence=item["gold_evidence"][:2]))
    assert not teacher_traces.is_kept(item, wrong(item))
    assert not teacher_traces.is_kept(item, reply(item, evidence=[other_line(item)]))
    assert not teacher_traces.is_kept(item, reply(item, evidence=[item["gold_evidence"][0], other_line(item)]))
    assert not teacher_traces.is_kept(item, reply(item, evidence=["L999"]))
    assert not teacher_traces.is_kept(item, reply(item).replace("WHY: The cited line shows it.", ""))
    assert not teacher_traces.is_kept(item, f"\\boxed{{{item['answer']}}}")


def test_a_box_the_training_reward_rejects_is_dropped(items):
    item = items[0]
    shouted = reply(item, answer=item["answer"].upper())
    assert scoring.score_item(item, shouted)["grounded_correct"] == 1.0
    assert not teacher_traces.is_kept(item, shouted)


def test_select_keeps_the_first_kept_completion_of_each_item(items):
    first, second, third, fourth = items
    completions = {
        first["seed"]: [wrong(first), reply(first)],
        second["seed"]: [reply(second), reply(second, evidence=second["gold_evidence"][:2])],
        third["seed"]: [reply(third, evidence=[other_line(third)]), wrong(third)],
        fourth["seed"]: [wrong(fourth), wrong(fourth)],
    }
    traces, counts = teacher_traces.select_traces(items, completions, LABEL)
    assert [trace["id"] for trace in traces] == [first["id"], second["id"]]
    assert traces[0]["completion"] == reply(first) and traces[1]["completion"] == reply(second)
    for trace, item in zip(traces, (first, second), strict=True):
        assert list(trace) == [*PROVENANCE, "teacher", "completion", "prompt"]
        assert {field: trace[field] for field in PROVENANCE} == {field: item[field] for field in PROVENANCE}
        assert trace["teacher"] == LABEL and trace["prompt"] == item["prompt"]
    assert sum(kept for kept, _ in counts.values()) == 2 and sum(total for _, total in counts.values()) == 4
    assert set(counts) == {item["fault_family"] for item in items}


def test_cli_writes_kept_traces_and_reports_keep_rates(items, tmp_path, capsys):
    script = {item["seed"]: [wrong, reply] for item in items}
    script[items[3]["seed"]] = [wrong, wrong]
    with StubChatServer(scripted(items, script)) as server:
        teacher_traces.main(teacher_argv(server, tmp_path))
    assert len(server.bodies) == 8
    assert {body["temperature"] for body in server.bodies} == {0.7}
    assert all(body["messages"][0]["role"] == "system" for body in server.bodies)
    traces = read_rows(tmp_path / "traces.jsonl")
    assert [trace["seed"] for trace in traces] == [0, 1, 2]
    assert all(trace["completion"] == reply(item) for trace, item in zip(traces, items, strict=False))
    printed = capsys.readouterr().out
    assert "kept 3 of 4 items (75.0%)" in printed
    assert all(item["fault_family"] in printed for item in items)


def test_rerun_requests_only_what_the_cache_lacks(items, tmp_path):
    script = {item["seed"]: [wrong, reply] for item in items}
    with StubChatServer(scripted(items, script)) as server:
        teacher_traces.main(teacher_argv(server, tmp_path))
        first = (tmp_path / "traces.jsonl").read_text()
        teacher_traces.main(teacher_argv(server, tmp_path))
        assert len(server.bodies) == 8
        cache = tmp_path / "cache" / "teacher-1.jsonl"
        lines = cache.read_text().splitlines()
        assert sorted((json.loads(line)["seed"], json.loads(line)["sample"]) for line in lines) == [
            (seed, sample) for seed in range(4) for sample in range(2)
        ]
        cache.write_text("\n".join(lines[:5]) + "\n")
        teacher_traces.main(teacher_argv(server, tmp_path))
        assert len(server.bodies) == 11
    assert (tmp_path / "traces.jsonl").read_text() == first
    assert len(cache.read_text().splitlines()) == 8


def test_a_cache_from_another_setup_is_refused(items, tmp_path):
    script = {item["seed"]: [reply, reply] for item in items}
    with StubChatServer(scripted(items, script)) as server:
        teacher_traces.main(teacher_argv(server, tmp_path))
        with pytest.raises(ValueError, match="was sampled with"):
            teacher_traces.main([*teacher_argv(server, tmp_path), "--temperature", "0.2"])
        assert len(server.bodies) == 8


def test_a_429_is_retried_until_the_server_answers(items, tmp_path):
    def respond(body: dict, number: int) -> tuple[int, str]:
        return (429, "") if number <= 2 else (200, reply(items[0]))

    with StubChatServer(respond) as server:
        teacher_traces.main([*teacher_argv(server, tmp_path, n=1), "--samples", "1", "--concurrency", "1"])
    assert len(server.bodies) == 3
    assert [trace["completion"] for trace in read_rows(tmp_path / "traces.jsonl")] == [reply(items[0])]


@pytest.mark.parametrize(("status", "requests"), [(429, chat_sampling.MAX_ATTEMPTS), (503, 3), (400, 1)])
def test_retries_stop_at_the_attempt_limit_and_skip_client_errors(items, tmp_path, monkeypatch, status, requests):
    monkeypatch.setattr(chat_sampling, "MAX_ATTEMPTS", requests if status != 400 else chat_sampling.MAX_ATTEMPTS)
    with StubChatServer(lambda body, number: (status, "")) as server:
        argv = [*teacher_argv(server, tmp_path, n=1), "--samples", "1"]
        with pytest.raises(urllib.error.HTTPError) as raised:
            teacher_traces.main(argv)
    assert raised.value.code == status and len(server.bodies) == requests
    assert not (tmp_path / "traces.jsonl").exists()


def test_the_key_is_read_from_the_named_variable_and_never_written(items, tmp_path, monkeypatch, capsys):
    secret = "stub-key-7f3a"
    script = {item["seed"]: [reply, reply] for item in items}
    with StubChatServer(scripted(items, script)) as server:
        argv = [*teacher_argv(server, tmp_path), "--api_key_env", "STUB_TEACHER_KEY"]
        monkeypatch.delenv("STUB_TEACHER_KEY", raising=False)
        with pytest.raises(ValueError, match="STUB_TEACHER_KEY"):
            teacher_traces.main(argv)
        assert not server.bodies
        monkeypatch.setenv("STUB_TEACHER_KEY", secret)
        teacher_traces.main(argv)
    assert set(server.authorizations) == {f"Bearer {secret}"}
    assert secret not in capsys.readouterr().out
    assert all(secret not in path.read_text() for path in tmp_path.rglob("*.jsonl"))


@pytest.mark.parametrize("label", ["teacher-1", "nebius:teacher-1", ": teacher-1", "nebius: "])
def test_a_label_without_service_and_name_is_refused(tmp_path, label):
    argv = ["--base_url", "http://127.0.0.1:1", "--model", "m", "--cache", str(tmp_path), "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        teacher_traces.parse_args([*argv, "--teacher_label", label])


def test_sample_completions_writes_one_row_per_item(tmp_path):
    items = generate.build_items("train", 3, first_seed=20_000)
    by_bundle = {scoring.user_turn(item["prompt"]): item for item in items}

    def respond(body: dict, _: int) -> tuple[int, str]:
        return 200, f"{by_bundle[body['messages'][1]['content']]['id']} draw {body['seed']}"

    out = tmp_path / "samples.jsonl"
    with StubChatServer(respond) as server:
        sample_completions.main(
            [
                *("--base_url", server.base_url, "--model", "student", "--first_seed", "20000", "--n", "3"),
                *("--samples", "4", "--sampling_seed", "50", "--max_tokens", "64", "--out", str(out)),
            ]
        )
    assert len(server.bodies) == 12
    assert {(body["temperature"], body["max_tokens"]) for body in server.bodies} == {(1.0, 64)}
    assert read_rows(out) == [
        {"id": item["id"], "seed": item["seed"], "completions": [f"{item['id']} draw {50 + k}" for k in range(4)]}
        for item in items
    ]


def test_sample_completions_refuses_the_evaluation_splits(tmp_path):
    argv = ["--base_url", "http://127.0.0.1:1", "--model", "m", "--n", "1", "--out", str(tmp_path / "o")]
    with pytest.raises(SystemExit):
        sample_completions.parse_args([*argv, "--split", "test", "--first_seed", "1000000"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
