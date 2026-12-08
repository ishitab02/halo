"""Pure-Python CPU tests for the standalone investigation eval: Hermes tool-call parsing, multi-turn episode
execution, budget and truncation rules, held-out fault omission, heldout >= 500 stitching, realworld
investigation loading, output write guards, and mock/HTTP backends."""

import contextlib
import importlib
import json
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.grounded_pager import eval as pager_eval
from scripts.grounded_pager import (
    generate,
    investigation,
    investigation_eval_local,
    investigation_report,
    task,
)

GATE_SEED = task.SPLITS["gate"].first_seed


def _tool_call_xml(name: str, arguments: dict) -> str:
    return f"<tool_call>\n{json.dumps({'name': name, 'arguments': arguments})}\n</tool_call>"


def _reply(answer: str, evidence: list[str]) -> str:
    return f"ROOT_CAUSE: \\boxed{{{answer}}}\nEVIDENCE: {', '.join(evidence)}\nWHY: The cited lines show the fault."


def test_parse_hermes_turn_extracts_single_multiple_and_malformed_calls():
    single = _tool_call_xml("read_logs", {"service": "checkout_api"})
    parsed = investigation_eval_local.parse_hermes_turn(f"Checking logs.\n{single}", turn=1)
    assert parsed.content == "Checking logs."
    assert len(parsed.tool_calls) == 1
    assert parsed.tool_calls[0]["function"]["name"] == "read_logs"
    assert json.loads(parsed.tool_calls[0]["function"]["arguments"]) == {"service": "checkout_api"}

    second = _tool_call_xml("read_events", {"service": "checkout_api"})
    multi = investigation_eval_local.parse_hermes_turn(f"{single}\n{second}", turn=2)
    assert [c["function"]["name"] for c in multi.tool_calls] == ["read_logs", "read_events"]
    assert multi.content == ""

    broken = "<tool_call>{bad json}</tool_call>"
    parsed_broken = investigation_eval_local.parse_hermes_turn(broken, turn=0)
    assert parsed_broken.tool_calls == []
    assert parsed_broken.content == broken

    mixed = investigation_eval_local.parse_hermes_turn(f"{single}\n{broken}", turn=3)
    assert len(mixed.tool_calls) == 1
    assert mixed.content == broken


def test_parse_hermes_turn_thinking_and_length_cut():
    in_think = '<think>Maybe try <tool_call>{"name": "read_logs", "arguments": {"service": "a"}}</tool_call></think>\nROOT_CAUSE: \\boxed{a|bad_deploy}\nEVIDENCE: L001\nWHY: Fault.'
    out = investigation_eval_local.parse_hermes_turn(in_think, turn=0)
    assert out.tool_calls == []
    assert out.thinking is not None and "Maybe try" in out.thinking
    assert out.content.startswith("ROOT_CAUSE:")

    opened = "Checking services.\n</think>\n" + _tool_call_xml("read_metrics", {"service": "api_svc"})
    out_opened = investigation_eval_local.parse_hermes_turn(opened, prompt_opened_think=True, turn=0)
    assert out_opened.thinking == "Checking services."
    assert len(out_opened.tool_calls) == 1

    cut_raw = 'Thinking\n<tool_call>\n{"name": "read_logs", "arguments": {"service": "x"'
    cut_out = investigation_eval_local.parse_hermes_turn(cut_raw, finish_reason="length", turn=1)
    assert cut_out.tool_calls == []
    assert cut_out.cut_tool_calls is not None
    assert cut_out.finish_reason == "length"


def test_omit_heldout_fault_names_flag():
    default_prompt = investigation_eval_local.build_investigation_system_prompt(omit_heldout_fault_names=False)
    omitted_prompt = investigation_eval_local.build_investigation_system_prompt(omit_heldout_fault_names=True)
    for fault in task.HELDOUT_FAULTS:
        assert fault in default_prompt
        assert fault not in omitted_prompt
    for fault in task.TRAIN_FAULTS:
        assert fault in omitted_prompt
    assert omitted_prompt.splitlines()[0] == task.INVESTIGATION_PROMPT.splitlines()[0]


def test_fresh_items_and_heldout_500_stitching():
    fresh_records, fresh_src = investigation_eval_local.build_split_records("test", 4, 7)
    assert len(fresh_records) == 4
    assert fresh_src == {
        "source": "generator",
        "generator_split": "fresh",
        "first_seed": task.SPLITS["fresh"].first_seed + 7,
        "n": 4,
    }
    assert fresh_records[0]["id"] == f"gp-fresh-{task.SPLITS['fresh'].first_seed + 7}"

    records_500, src_500 = investigation_eval_local.build_split_records("heldout", 500, 0)
    assert len(records_500) == 500
    assert len({r["id"] for r in records_500}) == 500
    assert records_500[0]["split"] == "heldout"
    assert records_500[199]["split"] == "heldout"
    assert records_500[200]["split"] == "fresh_heldout"
    assert records_500[499]["split"] == "fresh_heldout"
    assert {r["fault_family"] for r in records_500} <= set(task.HELDOUT_FAULTS)
    assert src_500["n"] == 500
    assert [s["n"] for s in src_500["generator_splits"]] == [200, 300]

    with pytest.raises(ValueError, match="negative"):
        investigation_eval_local.build_split_records("test", 2, -1)
    with pytest.raises(ValueError, match="applies to"):
        investigation_eval_local.build_split_records("gate", 2, 1)


def test_bundle_parser_matches_open_investigation_on_synthetic_incidents():
    for split in ("gate", "heldout"):
        first = task.SPLITS[split].first_seed
        for seed in range(first, first + 12):
            incident = generate.build_incident(split, seed)
            expected = investigation.open_investigation(incident)
            parsed = investigation_eval_local._parse_bundle_into_investigation(incident.item)
            assert parsed.opening() == expected.opening()
            assert parsed.services == expected.services
            for svc in expected.services:
                for query in investigation.QUERIES:
                    if query.name == "list_dependencies":
                        p_lines = parsed.answer(query.name, svc).splitlines()
                        e_lines = expected.answer(query.name, svc).splitlines()
                        assert [sorted(line.split(": ", 1)[1].split(", ")) for line in p_lines] == [
                            sorted(line.split(": ", 1)[1].split(", ")) for line in e_lines
                        ]
                    else:
                        assert parsed.answer(query.name, svc) == expected.answer(query.name, svc)


def test_realworld_split_presence_and_investigation(tmp_path, monkeypatch):
    missing = tmp_path / "missing_incidents.jsonl"
    monkeypatch.setattr(pager_eval, "REALWORLD_PATH", missing)
    assert investigation_eval_local.default_splits() == ["test", "heldout"]

    rw_path = tmp_path / "incidents.jsonl"
    monkeypatch.setattr(pager_eval, "REALWORLD_PATH", rw_path)
    bundle = (
        'INCIDENT: alert "checkout_api http_5xx > 5%" fired at 2026-03-01T12:05:00Z\n'
        "WINDOW: 2026-03-01T11:50:00Z to 2026-03-01T12:20:00Z\n"
        "SERVICE MAP:\n"
        "checkout_api -> pg_orders\n"
        "EVENTS:\n"
        "L001 2026-03-01T12:00:00Z deploy pg_orders v1 -> v2\n"
        "METRICS (5 min before -> last 5 min):\n"
        "L002 pg_orders consumer_lag 10 -> 45000 msgs\n"
        "LOGS:\n"
        "L003 2026-03-01T12:01:00Z pg_orders consumer group stalled on partition 0"
    )
    rw_item = {
        "id": "gp-realworld-rw-01",
        "split": "realworld",
        "answer": "pg_orders|queue_consumer_stall",
        "gold_evidence": ["L002", "L003"],
        "prompt": task.build_prompt(bundle),
    }
    rw_path.write_text(json.dumps(rw_item) + "\n", encoding="utf-8")
    assert investigation_eval_local.default_splits() == ["test", "heldout", "realworld"]

    records, source = investigation_eval_local.build_split_records("realworld", None, 0)
    assert len(records) == 1 and source["n"] == 1

    def responder(conv, tools, seed, turn):
        if turn == 0:
            return _tool_call_xml("read_metrics", {"service": "pg_orders"})
        if turn == 1:
            return _tool_call_xml("read_logs", {"service": "pg_orders"})
        return _reply("pg_orders|queue_consumer_stall", ["L002", "L003"])

    episodes = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", responder),
        records,
        split="realworld",
        seed=0,
    )
    assert len(episodes) == 1
    assert episodes[0]["info"]["pager_scores"]["grounded_correct"] == 1.0
    summary = investigation_report.summarize(episodes)
    assert summary["grounded_correct"] == 1.0
    assert summary["valid_tool_call_rate"] == 1.0


def test_full_investigation_episode_and_unseen_and_budget_and_recovery():
    incident = generate.build_incident("gate", GATE_SEED)
    record = {**incident.item, "_incident": incident}
    root = incident.item["root_service"]
    gold = incident.item["gold_evidence"][:2]

    # Grounded success after inspecting dependencies and root logs/events/metrics.
    def grounded_responder(conv, tools, seed, turn):
        if turn == 0:
            return _tool_call_xml("list_dependencies", {"service": root})
        if turn == 1:
            return _tool_call_xml("read_logs", {"service": root})
        if turn == 2:
            return _tool_call_xml("read_events", {"service": root})
        if turn == 3:
            return _tool_call_xml("read_metrics", {"service": root})
        return _reply(incident.item["answer"], gold)

    ep = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", grounded_responder), [record], split="gate", seed=0
    )[0]
    assert ep["reward"] == pytest.approx(1.0)
    assert ep["info"]["pager_calls"] == 4
    assert ep["info"]["pager_scores"]["grounded_correct"] == 1.0

    # Citing unseen gold evidence forfeits grounded credit.
    ep_unseen = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend(
            "scripted", lambda c, t, s, turn: _reply(incident.item["answer"], gold)
        ),
        [record],
        split="gate",
        seed=0,
    )[0]
    assert ep_unseen["reward"] == pytest.approx(0.5)
    assert ep_unseen["info"]["pager_scores"]["cited_unseen"] == 1.0
    assert ep_unseen["info"]["pager_scores"]["grounded_correct"] == 0.0

    # Unknown tool & missing arg do not consume budget; unknown service consumes budget and drops valid rate.
    def error_responder(conv, tools, seed, turn):
        if turn == 0:
            return _tool_call_xml("grep_logs", {"service": root})
        if turn == 1:
            return _tool_call_xml("read_logs", {})
        if turn == 2:
            return _tool_call_xml("read_logs", {"service": "no_such_service"})
        if turn == 3:
            return _tool_call_xml("read_logs", {"service": root}) + _tool_call_xml("read_metrics", {"service": root})
        if turn == 4:
            return _tool_call_xml("read_events", {"service": root})
        return _reply(incident.item["answer"], gold)

    ep_err = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", error_responder),
        [record],
        split="gate",
        seed=0,
        call_budget=4,
    )[0]
    assert ep_err["info"]["pager_calls"] == 4
    assert ep_err["info"]["pager_scores"]["grounded_correct"] == 1.0
    summary_err = investigation_report.summarize([ep_err])
    assert summary_err["total_tool_call_attempts"] == 6
    assert summary_err["total_valid_tool_calls"] == 3
    assert summary_err["valid_tool_call_rate"] == pytest.approx(0.5)

    # Budget exhaustion refuses 3rd call without leaking line IDs.
    ep_budget = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend(
            "scripted",
            lambda c, t, s, turn: (
                _tool_call_xml("read_logs", {"service": root}) if turn < 3 else _reply(incident.item["answer"], gold)
            ),
        ),
        [record],
        split="gate",
        seed=0,
        call_budget=2,
    )[0]
    assert ep_budget["info"]["pager_calls"] == 2
    tool_replies = [m["content"] for m in ep_budget["messages"] if m["role"] == "tool"]
    assert "no tool calls left" in tool_replies[-1]
    assert not task.LINE_ID_PATTERN.search(tool_replies[-1])

    # Max turns truncation scores zero.
    ep_trunc = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend(
            "scripted", lambda c, t, s, turn: _tool_call_xml("list_dependencies", {"service": root})
        ),
        [record],
        split="gate",
        seed=0,
        call_budget=10,
        max_turns=3,
    )[0]
    assert ep_trunc["truncated"] is True and ep_trunc["info"]["completed"] is False and ep_trunc["reward"] == 0.0

    # Length cutoff and empty turn nudges recover cleanly.
    def recovery_responder(conv, tools, seed, turn):
        if turn == 0:
            return investigation_eval_local.TurnOutput(
                raw_text='<tool_call>{"name": "read_logs"',
                content='<tool_call>{"name": "read_logs"',
                cut_tool_calls=[{"id": "c0", "type": "function", "function": {"name": "", "arguments": ""}}],
                finish_reason="length",
            )
        if turn == 1:
            return investigation_eval_local.TurnOutput(raw_text="   ", content="")
        if turn == 2:
            return (
                _tool_call_xml("read_logs", {"service": root})
                + _tool_call_xml("read_events", {"service": root})
                + _tool_call_xml("read_metrics", {"service": root})
            )
        return _reply(incident.item["answer"], gold)

    ep_rec = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", recovery_responder),
        [record],
        split="gate",
        seed=0,
    )[0]
    assert ep_rec["reward"] == pytest.approx(1.0)
    assert ep_rec["info"]["eval_stats"]["length_capped"] is True
    assert ep_rec["info"]["eval_stats"]["empty_turns"] == 1


def test_repo_write_guard_and_repeated_seeds(tmp_path):
    records, _ = investigation_eval_local.build_split_records("gate", 2, 0)
    inside = investigation_eval_local.REPO_ROOT / "scripts" / "grounded_pager" / "should-not-exist"
    with pytest.raises(ValueError, match="inside the repository"):
        investigation_eval_local.evaluate(
            investigation_eval_local.MockAgentBackend("echo"),
            "m",
            ["gate"],
            [0],
            inside,
            {"gate": records},
        )
    assert not inside.exists()

    with pytest.raises(ValueError, match="repeat"):
        investigation_eval_local.evaluate(
            investigation_eval_local.MockAgentBackend("echo"),
            "m",
            ["gate"],
            [0, 0],
            tmp_path,
            {"gate": records},
        )


def test_cli_mock_echo_3_seeds_and_runtime_estimate(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(pager_eval, "REALWORLD_PATH", tmp_path / "absent.jsonl")
    investigation_eval_local.main(
        [
            "--model",
            "org/TestModel",
            "--splits",
            "test",
            "heldout",
            "--n_test",
            "3",
            "--n_heldout",
            "2",
            "--seeds",
            "0",
            "1",
            "2",
            "--omit_heldout_fault_names",
            "--backend",
            "mock_echo",
            "--out",
            str(tmp_path),
        ]
    )
    out = capsys.readouterr().out
    assert "org/TestModel" in out and "omit_heldout=True" in out
    model_dir = tmp_path / "org--TestModel"
    summary = json.loads((model_dir / "summary.json").read_text(encoding="utf-8"))
    assert summary["seeds"] == [0, 1, 2]
    assert summary["call_budget"] == 8 and summary["max_turns"] == 12
    assert summary["omit_heldout_fault_names"] is True
    assert summary["sampling"] == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 1024}
    assert set(summary["splits"]) == {"test", "heldout"}
    assert summary["splits"]["test"]["n_items"] == 3
    report = investigation_report.summarize_files([model_dir / f"test-seed{s}.jsonl" for s in (0, 1, 2)])
    assert report["n_seeds"] == 3
    assert report["mean"]["used_tools"] == 0.0


def test_default_command_fits_the_rerun_budget(tmp_path, capsys):
    args = ["--model", "Qwen/Qwen3-4B-Instruct-2507", "--estimate_only", "--out", str(tmp_path)]
    investigation_eval_local.main(args)
    estimate = json.loads(capsys.readouterr().out)
    per_seed = sum(
        investigation_eval_local.DEFAULT_ITEM_COUNTS.get(split, len(pager_eval.load_realworld_items()))
        for split in investigation_eval_local.default_splits()
    )
    assert estimate["total_episodes"] == 3 * per_seed
    assert estimate["h100_within_30m_budget"] is True
    assert estimate["h200_within_30m_budget"] is True


def test_runtime_estimate_flags_a_run_over_the_budget(tmp_path, capsys):
    args = ["--model", "m", "--splits", "heldout", "--n_heldout", "500", "--estimate_only", "--out", str(tmp_path)]
    investigation_eval_local.main(args)
    estimate = json.loads(capsys.readouterr().out)
    assert estimate["total_episodes"] == 1500
    assert estimate["h100_seconds"] == 90.0 + 1500 * 1.25
    assert estimate["h100_within_30m_budget"] is False


def test_openai_http_agent_backend_multi_turn(tmp_path):
    incident = generate.build_incident("gate", GATE_SEED)
    root = incident.item["root_service"]
    log_gold = [line.line_id for line in incident.bundle.lines if line.record.gold and line.section == "LOGS"][:1]
    assert log_gold
    requests_seen = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests_seen.append((self.headers.get("Authorization"), body))
            if len(requests_seen) == 1:
                message = {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_1",
                            "type": "function",
                            "function": {"name": "read_logs", "arguments": json.dumps({"service": root})},
                        }
                    ],
                }
            else:
                message = {"role": "assistant", "content": _reply(incident.item["answer"], log_gold)}
            payload = json.dumps({"choices": [{"message": message, "finish_reason": "stop"}]}).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = investigation_eval_local.OpenAIAgentBackend(
            f"http://127.0.0.1:{server.server_port}",
            "frontier-test",
            investigation_eval_local.INVESTIGATION_SAMPLING,
            concurrency=2,
            api_key="secret-token",
        )
        episodes = investigation_eval_local.run_split_seed(
            backend, [{**incident.item, "_incident": incident}], split="gate", seed=2
        )
    finally:
        server.shutdown()
        server.server_close()

    assert len(requests_seen) == 2
    assert requests_seen[0][0] == "Bearer secret-token"
    assert requests_seen[0][1]["top_k"] == 20
    assert requests_seen[0][1]["seed"] == 2
    assert episodes[0]["info"]["pager_scores"]["grounded_correct"] == 1.0


def test_transformers_agent_backend_with_mocked_torch_and_transformers(monkeypatch):
    seen: dict = {"seeds": [], "generate_kwargs": [], "chat_templates": []}

    class _FakeTensor:
        def __init__(self, rows):
            self.rows = rows

        @property
        def shape(self):
            return (len(self.rows), len(self.rows[0]) if self.rows else 0)

        def to(self, device):
            return self

        def __getitem__(self, key):
            if isinstance(key, tuple):
                row_sel, col_sel = key
                return _FakeTensor([row[col_sel] for row in self.rows[row_sel]])
            return _FakeRow(self.rows[key])

    class _FakeRow:
        def __init__(self, values):
            self.values = list(values)

        def tolist(self):
            return list(self.values)

    class _FakeBatch(dict):
        def to(self, device):
            seen["device"] = device
            return self

    fake_torch = types.ModuleType("torch")
    fake_torch.bfloat16 = "bf16"
    fake_torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda s: None)
    fake_torch.manual_seed = lambda s: seen["seeds"].append(s)
    fake_torch.inference_mode = lambda: lambda fn: fn

    class _FakeTokenizer:
        eos_token = "<|im_end|>"
        eos_token_id = 99
        pad_token = None
        pad_token_id = None
        all_special_tokens = ["<|im_end|>", "<tool_call>", "</tool_call>"]

        @classmethod
        def from_pretrained(cls, model_name, padding_side="right"):
            seen["tok_init"] = (model_name, padding_side)
            return cls()

        def apply_chat_template(self, conv, tools=None, add_generation_prompt=False, tokenize=False):
            # Refuse string wire-form arguments to exercise dict conversion path.
            for msg in conv:
                for call in msg.get("tool_calls") or []:
                    if isinstance(call["function"]["arguments"], str):
                        raise TypeError("mapping required")
            seen["chat_templates"].append(conv)
            return "|".join(f"{m['role']}:{len(m.get('content', ''))}" for m in conv)

        def __call__(self, texts, return_tensors=None, padding=False, add_special_tokens=True):
            rows = [[1, 2, 3] for _ in texts]
            return _FakeBatch({"input_ids": _FakeTensor(rows)})

        def decode(self, token_ids, skip_special_tokens=True):
            assert not skip_special_tokens
            mapping = {
                10: '<tool_call>\n{"name": "read_logs", "arguments": {"service": "checkout_api"}}\n</tool_call>',
                11: "ROOT_CAUSE: \\boxed{checkout_api|bad_deploy}\nEVIDENCE: L001\nWHY: Fault.",
                99: "<|im_end|>",
            }
            return "".join(mapping.get(tok, "") for tok in token_ids)

    class _FakeModel:
        generation_config = types.SimpleNamespace(eos_token_id=[99])

        @classmethod
        def from_pretrained(cls, model_name, dtype=None, attn_implementation=None):
            seen["model_init"] = (model_name, dtype, attn_implementation)
            return cls()

        def to(self, device):
            return self

        def eval(self):
            return self

        def generate(self, **kwargs):
            seen["generate_kwargs"].append(kwargs)
            # Batch order sorted by prompt length: shorter conversation first, longer second.
            return _FakeTensor([[1, 2, 3, 11, 99, 99], [1, 2, 3, 10, 99, 99]])

    fake_transformers = types.ModuleType("transformers")
    fake_transformers.AutoTokenizer = _FakeTokenizer
    fake_transformers.AutoModelForCausalLM = _FakeModel

    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    try:
        mod = importlib.import_module("scripts.grounded_pager.investigation_transformers_backend")
        mod = importlib.reload(mod)

        sampling = pager_eval.Sampling(temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=64)
        backend = mod.TransformersAgentBackend("Qwen/Qwen3-4B-Instruct-2507", batch_size=4, sampling=sampling)
        assert seen["tok_init"] == ("Qwen/Qwen3-4B-Instruct-2507", "left")
        assert seen["model_init"] == ("Qwen/Qwen3-4B-Instruct-2507", "bf16", "sdpa")
        assert backend.tokenizer.pad_token_id == 99

        backend.begin_seed(7)
        assert seen["seeds"] == [7]

        convs = [
            [
                {"role": "user", "content": "long prompt text"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "c0",
                            "type": "function",
                            "function": {"name": "read_logs", "arguments": '{"service":"x"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "c0", "content": "logs"},
            ],
            [{"role": "user", "content": "short"}],
        ]
        outs = backend.generate_turns(convs, investigation_eval_local.investigation_tools_schema(), seed=7, turn=1)
        assert len(outs) == 2
        # Restored to original input order: convs[0] was longer (index 1 in sorted batch -> token 10), convs[1] was shorter (token 11).
        assert len(outs[0].tool_calls) == 1
        assert outs[0].tool_calls[0]["function"]["name"] == "read_logs"
        assert outs[1].content.startswith("ROOT_CAUSE:")
        assert seen["generate_kwargs"][0]["temperature"] == 0.7
        assert seen["generate_kwargs"][0]["top_p"] == 0.8
        assert seen["generate_kwargs"][0]["top_k"] == 20
        assert seen["generate_kwargs"][0]["do_sample"] is True
    finally:
        with contextlib.suppress(KeyError):
            sys.modules.pop("scripts.grounded_pager.investigation_transformers_backend")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
