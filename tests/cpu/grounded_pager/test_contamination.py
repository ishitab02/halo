"""Grounded Pager contamination check: exact duplicates, near duplicates, unrelated rows and run-to-run stability."""

import json
import random
import re
import subprocess
import sys

import pytest

from scripts.grounded_pager import contamination, generate, scoring, task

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


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
