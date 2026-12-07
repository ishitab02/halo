"""Grounded Pager contamination check: exact duplicates, near duplicates, unrelated rows and run-to-run stability."""

import json
import random
import re
import subprocess
import sys

import pytest

from scripts.grounded_pager import contamination, generate, investigation, investigation_rows, scoring, task

# Pins the shingle hash: a change here makes earlier reports incomparable.
PINNED_SIGNATURE_HEAD = (1686997978, 2576030328, 351226809)
WORDS = [f"w{index:03d}" for index in range(400)]


def build_bundle(seed: int, lines: int = 60) -> str:
    rng = random.Random(seed)
    return "\n".join(f"L{number:03d} " + " ".join(rng.choices(WORDS, k=8)) for number in range(1, lines + 1))


def build_row(row_id: str, bundle: str) -> dict:
    return {"id": row_id, "prompt": task.build_prompt(bundle)}


def change_tokens(bundle: str, count: int) -> str:
    tokens = bundle.split(" ")
    for position in range(count):
        tokens[7 + position * (len(tokens) // count - 1)] = f"changed{position}"
    return " ".join(tokens)


@pytest.fixture
def train_rows() -> list[dict]:
    return [build_row(f"train-{seed}", build_bundle(seed)) for seed in range(20)]


def test_identical_rows_are_exact_duplicates(train_rows):
    eval_rows = [build_row("eval-copy", build_bundle(3)), build_row("eval-new", build_bundle(1000))]
    report = contamination.build_report(train_rows, eval_rows)
    assert report["exact_duplicate_pairs"] == 1
    assert report["exact_duplicates"] == [{"train_id": "train-3", "eval_id": "eval-copy"}]
    assert report["max_jaccard_estimate"] == 1.0
    assert report["pairs_above_threshold"] == 1
    assert report["top_pairs"][0] == {"train_id": "train-3", "eval_id": "eval-copy", "jaccard_estimate": 1.0}


def test_case_and_whitespace_do_not_hide_an_exact_duplicate(train_rows):
    reshaped = build_bundle(5).upper().replace(" ", "  \t").replace("\n", "\n\n")
    report = contamination.build_report(train_rows, [build_row("eval-reshaped", reshaped)])
    assert report["exact_duplicates"] == [{"train_id": "train-5", "eval_id": "eval-reshaped"}]


def test_sft_rows_are_read_through_messages(train_rows):
    sft_row = {"id": "sft-7", "messages": [*task.build_prompt(build_bundle(7)), {"role": "assistant", "content": "x"}]}
    report = contamination.build_report([sft_row], [build_row("eval-7", build_bundle(7))])
    assert report["exact_duplicate_pairs"] == 1
    with pytest.raises(ValueError, match="neither"):
        contamination.build_report([{"id": "bare"}], train_rows)


def test_near_duplicate_with_a_few_changed_tokens(train_rows):
    near = change_tokens(build_bundle(4), 4)
    assert near != build_bundle(4)
    report = contamination.build_report(train_rows, [build_row("eval-near", near)])
    assert report["exact_duplicate_pairs"] == 0
    assert report["top_pairs"][0]["train_id"] == "train-4"
    assert 0.8 < report["max_jaccard_estimate"] < 1.0
    assert report["pairs_above_threshold"] == 1
    assert report["max_similarity_histogram"]["0.8-0.9"] + report["max_similarity_histogram"]["0.9-1.0"] == 1


def test_renumbered_lines_do_not_hide_a_copy():
    item = generate.build_item("train", 7)
    bundle = scoring.user_turn(item["prompt"])
    renumbered = re.sub(r"\bL(\d{3})\b", lambda match: f"L{int(match.group(1)) + 1:03d}", bundle)
    assert renumbered != bundle
    report = contamination.build_report([item], [build_row("eval-renumbered", renumbered)])
    assert report["exact_duplicate_pairs"] == 0
    assert report["max_jaccard_estimate"] == 1.0
    assert report["pairs_above_threshold"] == 1


def test_estimate_tracks_true_jaccard():
    left, right = build_bundle(11, lines=200), change_tokens(build_bundle(11, lines=200), 40)

    def shingles(bundle: str) -> set[tuple[str, ...]]:
        tokens = contamination.normalize_bundle(bundle).split()
        return {tuple(tokens[start : start + 5]) for start in range(len(tokens) - 4)}

    truth = len(shingles(left) & shingles(right)) / len(shingles(left) | shingles(right))
    assert 0.6 < truth < 0.9
    estimate = contamination.estimate_jaccard(
        contamination.minhash_signature(contamination.normalize_bundle(left)),
        contamination.minhash_signature(contamination.normalize_bundle(right)),
    )
    assert estimate == pytest.approx(truth, abs=0.12)


def test_unrelated_rows_are_low(train_rows):
    eval_rows = [build_row(f"eval-{seed}", build_bundle(seed)) for seed in range(500, 510)]
    report = contamination.build_report(train_rows, eval_rows)
    assert report["exact_duplicate_pairs"] == 0
    assert report["pairs_above_threshold"] == 0
    assert report["max_jaccard_estimate"] < 0.2
    assert report["max_similarity_histogram"]["0.0-0.1"] + report["max_similarity_histogram"]["0.1-0.2"] == 10
    assert sum(report["max_similarity_histogram"].values()) == report["eval_rows"] == 10
    assert report["train_rows"] == 20


def test_top_pairs_are_capped_and_sorted():
    train = [build_row(f"train-{seed}", build_bundle(seed)) for seed in range(15)]
    evals = [build_row(f"eval-{seed}", change_tokens(build_bundle(seed), 2 + seed)) for seed in range(15)]
    report = contamination.build_report(train, evals)
    estimates = [pair["jaccard_estimate"] for pair in report["top_pairs"]]
    assert len(estimates) == 10
    assert estimates == sorted(estimates, reverse=True)
    assert all(pair["train_id"].split("-")[1] == pair["eval_id"].split("-")[1] for pair in report["top_pairs"])
    assert report["max_jaccard_estimate"] == estimates[0]


def test_signature_is_pinned():
    signature = contamination.minhash_signature("a b c d e f g")
    assert len(signature) == 128
    assert signature[:3] == PINNED_SIGNATURE_HEAD


def test_cli_is_deterministic_across_processes(tmp_path, train_rows):
    train_path, eval_path = tmp_path / "train.jsonl", tmp_path / "eval.jsonl"
    train_path.write_text("".join(json.dumps(row) + "\n" for row in train_rows))
    eval_rows = [
        build_row("eval-near", change_tokens(build_bundle(4), 4)),
        {"prompt": task.build_prompt(build_bundle(9))},
    ]
    eval_path.write_text("".join(json.dumps(row) + "\n" for row in eval_rows))
    reports = []
    for run, hash_seed in enumerate(("1", "2")):
        out = tmp_path / f"report-{run}.json"
        subprocess.run(
            [
                sys.executable,
                contamination.__file__,
                "--train",
                str(train_path),
                "--eval",
                str(eval_path),
                "--out",
                str(out),
            ],
            check=True,
            capture_output=True,
            env={"PYTHONHASHSEED": hash_seed},
        )
        reports.append(json.loads(out.read_text()))
    assert reports[0] == reports[1]
    assert reports[0]["exact_duplicates"] == [{"train_id": "train-9", "eval_id": "eval.jsonl:2"}]
    assert reports[0]["train_files"] == [str(train_path)]
    assert reports[0]["top_pairs"][0]["jaccard_estimate"] == 1.0
    assert reports[0]["top_pairs"][1]["eval_id"] == "eval-near"


def _simulated_trajectory(split: str, seed: int, *, n_services: int = 3, row_id: str | None = None) -> dict:
    incident = generate.build_incident(split, seed)
    view = investigation.open_investigation(incident)
    messages = [
        {"role": "system", "content": task.INVESTIGATION_PROMPT},
        {"role": "user", "content": f"{view.opening()}\nTOOL CALLS ALLOWED: 8"},
    ]
    calls_left = 8
    for service in view.services[:n_services]:
        call = {"id": f"c-{calls_left}", "function": {"name": "read_logs", "arguments": json.dumps({"service": service})}}
        messages.append({"role": "assistant", "content": "", "tool_calls": [call]})
        calls_left -= 1
        messages.append(
            {
                "role": "tool",
                "name": "read_logs",
                "tool_call_id": call["id"],
                "content": f"{view.answer('read_logs', service)}\n(tool calls left: {calls_left})",
            }
        )
    messages.append({"role": "assistant", "content": f"ROOT_CAUSE: \\boxed{{{incident.item['answer']}}}"})
    return {
        "type": "episode",
        "id": row_id or incident.item["id"],
        "messages": messages,
    }


def test_investigation_rows_match_bundles_and_stay_disjoint_across_splits():
    gate_first = task.SPLITS["gate"].first_seed
    test_first = task.SPLITS["test"].first_seed
    heldout_first = task.SPLITS["heldout"].first_seed

    gate_full = investigation_rows.build_rows("gate", 5)
    gate_compact = investigation_rows.build_rows("gate", 5, include_bundle=False)
    gate_items = generate.build_items("gate", 5)
    assert contamination.build_report(gate_full, gate_items)["exact_duplicate_pairs"] == 5
    assert contamination.build_report(gate_compact, gate_items)["exact_duplicate_pairs"] == 5
    assert contamination.build_report(gate_compact, gate_full)["exact_duplicate_pairs"] == 5

    train_rows = investigation_rows.build_rows("train", 20)
    eval_rows = [
        *gate_full,
        *investigation_rows.build_rows("test", 5, test_first, include_bundle=False),
        *investigation_rows.build_rows("heldout", 5, heldout_first),
    ]
    report = contamination.build_report(train_rows, eval_rows)
    assert report["exact_duplicate_pairs"] == 0
    assert report["pairs_above_threshold"] == 0
    assert report["max_jaccard_estimate"] < 0.2
    assert contamination.row_bundle(gate_full[0]) == contamination.normalize_bundle(
        generate.build_incident("gate", gate_first).bundle.text
    )


def test_investigation_trajectories_detect_leaks_and_ignore_boilerplate(tmp_path):
    train_trajs = [_simulated_trajectory("train", seed, n_services=2) for seed in range(12)]
    eval_rows = [
        *investigation_rows.build_rows("gate", 6),
        *investigation_rows.build_rows("test", 6),
        *investigation_rows.build_rows("heldout", 6),
    ]
    clean = contamination.build_report(train_trajs, eval_rows)
    assert clean["exact_duplicate_pairs"] == 0
    assert clean["pairs_above_threshold"] == 0
    assert clean["max_jaccard_estimate"] < 0.2

    leaked_ref = _simulated_trajectory("test", task.SPLITS["test"].first_seed + 1, n_services=1)
    assert contamination.build_report([leaked_ref], eval_rows)["exact_duplicate_pairs"] == 1

    # Even without a gp- id, tool replies containing an eval bundle are flagged.
    eval_bundle = generate.build_item("test", task.SPLITS["test"].first_seed + 2)["prompt"][1]["content"]
    custom_traj = {
        "id": "custom-traj",
        "prompt": "INCIDENT: custom alert\nWINDOW: now\nSERVICES: svc_a\nTOOL CALLS ALLOWED: 8",
        "messages": [
            {"role": "assistant", "content": None, "tool_calls": [{"function": {"name": "read_logs"}}]},
            {"role": "tool", "content": f"{eval_bundle}\n(tool calls left: 7)"},
        ],
    }
    custom_report = contamination.build_report([custom_traj], eval_rows)
    assert custom_report["pairs_above_threshold"] == 1
    assert custom_report["top_pairs"][0]["eval_id"] == f"gp-test-{task.SPLITS['test'].first_seed + 2}"

    # CLI skips trajectory meta headers and reads episodes deterministically.
    traj_path = tmp_path / "trajectories.jsonl"
    eval_path = tmp_path / "eval.jsonl"
    out_path = tmp_path / "report.json"
    traj_lines = [{"type": "meta", "model": "m"}, *train_trajs[:3], leaked_ref]
    traj_path.write_text("".join(json.dumps(row) + "\n" for row in traj_lines), encoding="utf-8")
    eval_path.write_text("".join(json.dumps(row) + "\n" for row in eval_rows), encoding="utf-8")
    contamination.main(["--train", str(traj_path), "--eval", str(eval_path), "--out", str(out_path)])
    cli_report = json.loads(out_path.read_text(encoding="utf-8"))
    assert cli_report["train_rows"] == 4
    assert cli_report["exact_duplicate_pairs"] == 1
    assert cli_report["exact_duplicates"] == [{"train_id": leaked_ref["id"], "eval_id": leaked_ref["id"]}]


def test_short_unrelated_trajectories_do_not_match_on_budget_boilerplate():
    train_traj = _simulated_trajectory("train", 0, n_services=1)
    eval_traj = _simulated_trajectory("test", task.SPLITS["test"].first_seed, n_services=1)
    assert "tool calls left" not in contamination.row_bundle(train_traj)
    assert "tool calls allowed" not in contamination.row_bundle(train_traj)
    report = contamination.build_report([train_traj], [eval_traj])
    assert report["exact_duplicate_pairs"] == 0
    assert report["pairs_above_threshold"] == 0


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
