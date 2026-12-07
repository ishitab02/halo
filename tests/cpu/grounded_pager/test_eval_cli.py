"""Grounded Pager eval: ``evaluate`` on hand-made items with a scripted backend, its output files and summary math,
the repository write guard and the split-to-generator mapping."""

import json
import statistics
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from scripts.grounded_pager import eval as pager_eval
from scripts.grounded_pager import scoring, task

GROUNDED = "ROOT_CAUSE: \\boxed{{{answer}}}\nEVIDENCE: L002\nWHY: The pool is exhausted."
UNGROUNDED = "ROOT_CAUSE: \\boxed{{{answer}}}\nEVIDENCE: L001\nWHY: The pool is exhausted."
WRONG = "ROOT_CAUSE: \\boxed{cart_web|bad_deploy}\nEVIDENCE: L001\nWHY: A deploy happened."
# Completion template per item, per sampling seed, for the four test items.
TEST_SCRIPT = {
    0: [GROUNDED, GROUNDED, UNGROUNDED, WRONG],
    1: [GROUNDED, WRONG, WRONG, WRONG],
    2: [WRONG, WRONG, WRONG, WRONG],
}


def build_item(index: int, split: str) -> dict:
    service = f"svc_{split}_{index}"
    bundle = f"EVENTS:\nL001 12:00:0{index} deploy cart_web\nLOGS:\nL002 {service} pool exhausted (active=8/8)"
    return {
        "id": f"gp-{split}-{index}",
        "split": split,
        "answer": f"{service}|conn_pool_exhaustion",
        "gold_evidence": ["L002"],
        "prompt": task.build_prompt(bundle),
    }


class ScriptedBackend:
    """Replays ``TEST_SCRIPT`` for the test items and a grounded answer for anything else."""

    def __init__(self, items_by_split: dict[str, list[dict]]):
        self.answers = {
            scoring.user_turn(item["prompt"]): (index, item)
            for items in items_by_split.values()
            for index, item in enumerate(items)
        }
        self.calls: list[tuple[int, int]] = []

    def generate(self, prompts: list[list[dict]], seed: int) -> list[str]:
        self.calls.append((len(prompts), seed))
        completions = []
        for prompt in prompts:
            index, item = self.answers[scoring.user_turn(prompt)]
            template = TEST_SCRIPT[seed][index] if item["split"] == "test" else GROUNDED
            completions.append(template.replace("{answer}", item["answer"]).replace("{{", "{").replace("}}", "}"))
        return completions


@pytest.fixture
def items_by_split() -> dict[str, list[dict]]:
    return {"test": [build_item(i, "test") for i in range(4)], "heldout": [build_item(0, "heldout")]}


@pytest.fixture
def run(tmp_path, items_by_split):
    backend = ScriptedBackend(items_by_split)
    sources = {"test": {"source": "hand-made"}, "heldout": {"source": "hand-made"}}
    summary = pager_eval.evaluate(
        backend, "org/Name 4B", ["test", "heldout"], [0, 1, 2], tmp_path / "out", items_by_split, sources
    )
    return summary, tmp_path / "out" / "org--Name--4B", backend


def test_output_files(run):
    _, model_dir, backend = run
    expected = {f"{split}-seed{seed}.jsonl" for split in ("test", "heldout") for seed in (0, 1, 2)} | {"summary.json"}
    assert {path.name for path in model_dir.iterdir()} == expected
    assert backend.calls == [(4, 0), (4, 1), (4, 2), (1, 0), (1, 1), (1, 2)]


def test_per_seed_rows(run, items_by_split):
    _, model_dir, _ = run
    rows = [json.loads(line) for line in (model_dir / "test-seed0.jsonl").read_text().splitlines()]
    assert [row["id"] for row in rows] == [item["id"] for item in items_by_split["test"]]
    assert all(set(row) == {"id", "split", "sampling_seed", "completion", *scoring.METRICS} for row in rows)
    assert [row["exact_acc"] for row in rows] == [1.0, 1.0, 1.0, 0.0]
    assert [row["grounded_correct"] for row in rows] == [1.0, 1.0, 0.0, 0.0]
    assert [row["ungrounded_correct"] for row in rows] == [0.0, 0.0, 1.0, 0.0]
    assert (
        rows[2]["completion"]
        == "ROOT_CAUSE: \\boxed{svc_test_2|conn_pool_exhaustion}\nEVIDENCE: L001\nWHY: The pool is exhausted."
    )
    assert {row["sampling_seed"] for row in rows} == {0}
    seed1 = [json.loads(line) for line in (model_dir / "test-seed1.jsonl").read_text().splitlines()]
    assert [row["exact_acc"] for row in seed1] == [1.0, 0.0, 0.0, 0.0]


def test_summary_mean_and_std_over_seeds(run):
    summary, model_dir, _ = run
    assert json.loads((model_dir / "summary.json").read_text()) == summary
    test = summary["splits"]["test"]
    assert test["n_items"] == 4
    assert [test["per_seed"][seed]["exact_acc"] for seed in ("0", "1", "2")] == [0.75, 0.25, 0.0]
    assert test["mean"]["exact_acc"] == pytest.approx(1 / 3)
    assert test["std"]["exact_acc"] == pytest.approx(statistics.stdev([0.75, 0.25, 0.0]))
    assert test["mean"]["grounded_correct"] == pytest.approx(0.25)
    assert test["std"]["grounded_correct"] == pytest.approx(0.25)
    # Seed 2 has no exact answer, so its share is undefined and stays out of the mean.
    assert [test["per_seed"][seed]["ungrounded_share"] for seed in ("0", "1", "2")] == [
        pytest.approx(1 / 3),
        0.0,
        None,
    ]
    assert test["mean"]["ungrounded_share"] == pytest.approx(1 / 6)
    assert test["std"]["ungrounded_share"] == pytest.approx(statistics.stdev([1 / 3, 0.0]))
    heldout = summary["splits"]["heldout"]
    assert heldout["n_items"] == 1
    assert heldout["mean"]["grounded_correct"] == 1.0
    assert heldout["std"]["grounded_correct"] == 0.0
    assert set(test["mean"]) == set(test["std"]) == set(scoring.SUMMARY_METRICS)


def test_summary_run_record(run):
    summary, _, _ = run
    assert summary["model"] == "org/Name 4B"
    assert summary["seeds"] == [0, 1, 2]
    assert summary["sampling"] == {"temperature": 0.7, "top_p": 0.8, "top_k": 20, "max_new_tokens": 384}
    assert summary["generator_version"] == task.GENERATOR_VERSION
    assert summary["item_sources"]["test"] == {"source": "hand-made"}
    assert summary["wall_clock_seconds"] >= 0
    commit = summary["git_commit"]
    assert commit is None or (len(commit) == 40 and set(commit) <= set("0123456789abcdef"))


def test_single_seed_has_no_std(tmp_path, items_by_split):
    summary = pager_eval.evaluate(ScriptedBackend(items_by_split), "m", ["test"], [0], tmp_path, items_by_split)
    assert summary["splits"]["test"]["mean"]["exact_acc"] == 0.75
    assert summary["splits"]["test"]["std"]["exact_acc"] is None


def test_table_lists_every_split_and_metric(run):
    table = pager_eval.format_table(run[0])
    assert "test (4 items)" in table and "heldout (1 items)" in table
    for metric in scoring.SUMMARY_METRICS:
        assert table.count(metric + " ") >= 2
    assert "0.3333" in table


def test_out_inside_the_repository_is_refused(items_by_split):
    inside = pager_eval.REPO_ROOT / "scripts" / "grounded_pager" / "eval-out-refused"
    backend = ScriptedBackend(items_by_split)
    with pytest.raises(ValueError, match="inside the repository"):
        pager_eval.evaluate(backend, "m", ["test"], [0], inside, items_by_split)
    assert not inside.exists()
    assert backend.calls == []
    with pytest.raises(ValueError, match="inside the repository"):
        pager_eval.require_outside_repo(pager_eval.REPO_ROOT)


def test_completion_count_mismatch_raises(tmp_path, items_by_split):
    class ShortBackend:
        def generate(self, prompts, seed):
            return ["x"] * (len(prompts) - 1)

    with pytest.raises(ValueError, match="3 completions for 4 items"):
        pager_eval.evaluate(ShortBackend(), "m", ["test"], [0], tmp_path, items_by_split)


def test_repeated_seeds_are_refused(tmp_path, items_by_split):
    with pytest.raises(ValueError, match="repeat"):
        pager_eval.evaluate(ScriptedBackend(items_by_split), "m", ["test"], [0, 0], tmp_path, items_by_split)


def test_model_slug():
    assert pager_eval.model_slug("Qwen/Qwen3-4B-Instruct-2507") == "Qwen--Qwen3-4B-Instruct-2507"
    assert pager_eval.model_slug("/data/ckpt/step-100/") == "data--ckpt--step-100"
    with pytest.raises(ValueError, match="no directory name"):
        pager_eval.model_slug("../")


@pytest.fixture
def generator_calls(monkeypatch):
    calls = []

    def build_items(split, n, first_seed=None):
        calls.append((split, n, first_seed))
        return [{"id": f"{split}-{first_seed + k}"} for k in range(n)]

    monkeypatch.setattr(pager_eval.generate, "build_items", build_items)
    return calls


def test_fixed_splits_use_their_own_seed_range(generator_calls):
    items, source = pager_eval.build_split_items("test", 3, 0)
    assert generator_calls == [("test", 3, task.SPLITS["test"].first_seed)]
    assert len(items) == 3
    assert source == {
        "source": "generator",
        "generator_split": "test",
        "first_seed": task.SPLITS["test"].first_seed,
        "n": 3,
    }
    pager_eval.build_split_items("gate", 2, 0)
    assert generator_calls[-1] == ("gate", 2, task.SPLITS["gate"].first_seed)


def test_offset_maps_to_the_fresh_splits(generator_calls):
    pager_eval.build_split_items("test", 5, 7)
    pager_eval.build_split_items("heldout", 4, 7)
    assert generator_calls == [
        ("fresh", 5, task.SPLITS["fresh"].first_seed + 7),
        ("fresh_heldout", 4, task.SPLITS["fresh_heldout"].first_seed + 7),
    ]
    assert task.SPLITS["fresh"].faults == task.SPLITS["test"].faults
    assert task.SPLITS["fresh_heldout"].faults == task.SPLITS["heldout"].faults
    train = task.SPLITS["train"]
    assert task.SPLITS["fresh"].first_seed >= train.first_seed + train.size


def test_offset_and_size_refusals(generator_calls):
    with pytest.raises(ValueError, match="applies to"):
        pager_eval.build_split_items("gate", 5, 1)
    with pytest.raises(ValueError, match="negative"):
        pager_eval.build_split_items("test", 5, -1)
    with pytest.raises(ValueError, match="holds 300 seeds"):
        pager_eval.build_split_items("test", 301, 0)
    assert generator_calls == []


def test_realworld_file_is_required_and_checked(tmp_path, monkeypatch):
    path = tmp_path / "incidents.jsonl"
    monkeypatch.setattr(pager_eval, "REALWORLD_PATH", path)
    with pytest.raises(FileNotFoundError, match="does not exist"):
        pager_eval.build_split_items("realworld", None, 0)
    good = build_item(1, "realworld")
    path.write_text(json.dumps(good) + "\n\n")
    items, source = pager_eval.build_split_items("realworld", None, 5)
    assert items == [good]
    assert source["n"] == 1
    broken = {
        "has split": good | {"split": "test"},
        "SYSTEM_PROMPT": good | {"prompt": [{"role": "system", "content": "other"}, good["prompt"][1]]},
        "has answer": good | {"answer": "svc_realworld_1|slow_disk"},
        "gold evidence": good | {"gold_evidence": ["L009"]},
    }
    for message, item in broken.items():
        path.write_text(json.dumps(item) + "\n")
        with pytest.raises(ValueError, match=message):
            pager_eval.build_split_items("realworld", None, 0)


def test_server_backend_sends_the_fixed_sampling_and_the_seed():
    bodies = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            bodies.append((self.path, self.headers["Authorization"], body))
            reply = {"choices": [{"message": {"content": body["messages"][-1]["content"].upper()}}]}
            payload = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        backend = pager_eval.ChatCompletionsBackend(
            f"http://127.0.0.1:{server.server_port}", "served", pager_eval.SAMPLING, 2, "token"
        )
        prompts = [[{"role": "user", "content": text}] for text in ("one", "two", "three")]
        assert backend.generate(prompts, seed=7) == ["ONE", "TWO", "THREE"]
    finally:
        server.shutdown()
        server.server_close()
    assert len(bodies) == 3
    for path, authorization, body in bodies:
        assert (path, authorization) == ("/v1/chat/completions", "Bearer token")
        assert {key: value for key, value in body.items() if key != "messages"} == {
            "model": "served",
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "max_tokens": 384,
            "seed": 7,
        }


def test_cli_defaults_and_flags(tmp_path):
    args = pager_eval.parse_args(["--model", "m", "--out", str(tmp_path)])
    assert args.splits == ["test", "heldout", "realworld"]
    assert args.seeds == [0, 1, 2]
    assert (args.n_test, args.n_heldout, args.n_gate, args.n_val) == (300, 200, 300, 200)
    assert (args.item_seed_offset, args.batch_size, args.base_url, args.api_key_env) == (0, 16, None, None)
    assert pager_eval.parse_args(["--model", "m", "--out", str(tmp_path), "--item_seed", "5"]).item_seed_offset == 5
    with pytest.raises(SystemExit):
        pager_eval.parse_args(["--model", "m", "--out", str(tmp_path), "--api_key_env", "TOKEN"])
    with pytest.raises(SystemExit):
        pager_eval.parse_args(["--model", "m", "--out", str(tmp_path), "--n_test", "0"])
    with pytest.raises(SystemExit):
        pager_eval.parse_args(["--model", "m", "--out", str(tmp_path), "--splits", "train"])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
