"""Grounded Pager GRPO rows: the online ``prompt``/``answer`` rows with their general share and meta file, the
offline row shape with accuracy rewards, and the seed-range refusals."""

import json

import pytest

from scripts.grounded_pager import accuracy, generate, grpo_data, task

SOURCE = "stub/math@train"
MATH_SYSTEM = "Solve the problem step by step and put the final number in a box."
FIRST_SEED = 10_000
N_ITEMS = 17
N_GENERAL = 3


def build_general(n: int = 10) -> list[dict]:
    return [
        {
            "prompt": [
                {"role": "system", "content": MATH_SYSTEM},
                {"role": "user", "content": f"What is {index} + {index}?"},
            ],
            "answer": f"{index} + {index} = {2 * index}\n#### {2 * index}",
        }
        for index in range(n)
    ]


def build(first_seed=FIRST_SEED, n=N_ITEMS, general=None, share=0.15, seed=42):
    general = build_general() if general is None else general
    return grpo_data.build_online_pairs(first_seed, n, general, SOURCE, share, task.MAX_PROMPT_CHARS, seed)


def boxed(answer: str) -> str:
    return f"ROOT_CAUSE: \\boxed{{{answer}}}\nEVIDENCE: L001\nWHY: Line shows it."


def write_rows(path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))


def read_rows(path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines()]


def test_online_rows_hold_prompt_and_answer_with_a_system_turn_first():
    pairs, counts = build()
    assert counts["task_rows_written"] == N_ITEMS and counts["general_rows_written"] == N_GENERAL
    general = build_general()
    seeds = []
    for row, meta in pairs:
        assert list(row) == ["prompt", "answer"] and row["prompt"][0]["role"] == "system"
        if meta["source"] == SOURCE:
            assert row == general[meta["row_index"]]
        else:
            item = generate.build_item("train", meta["seed"])
            assert row == {"prompt": item["prompt"], "answer": item["answer"]}
            assert row["prompt"][0]["content"] == task.SYSTEM_PROMPT and task.ANSWER_PATTERN.fullmatch(row["answer"])
            assert meta == {"source": grpo_data.ITEM_SOURCE} | {
                field: item[field]
                for field in ("id", "split", "seed", "generator_version", "fault_family", "topology_hash")
            }
            seeds.append(meta["seed"])
    assert sorted(seeds) == list(range(FIRST_SEED, FIRST_SEED + N_ITEMS))
    assert [meta["source"] for _, meta in pairs].count(SOURCE) / len(pairs) == pytest.approx(0.15)


def test_online_seed_fixes_the_draw_and_the_order():
    first, _ = build(seed=42)
    assert build(seed=42)[0] == first
    assert [meta for _, meta in build(seed=7)[0]] != [meta for _, meta in first]
    assert [meta["seed"] for _, meta in first if "seed" in meta] != list(range(FIRST_SEED, FIRST_SEED + N_ITEMS))


def test_online_refuses_seeds_outside_train():
    spec = task.SPLITS["train"]
    with pytest.raises(ValueError, match="outside split 'train'"):
        build(first_seed=spec.first_seed + spec.size - 5, n=6)
    with pytest.raises(ValueError, match="outside split 'train'"):
        build(first_seed=task.SPLITS["val"].first_seed, n=2)
    assert len(build(first_seed=spec.first_seed + spec.size - 5, n=5, general=[])[0]) == 5


@pytest.mark.parametrize(
    ("first_seed", "n", "sft_first_seed", "sft_n", "overlaps"),
    [
        (10_000, 4000, 0, 6000, False),
        (6000, 10, 0, 6000, False),
        (5999, 10, 0, 6000, True),
        (0, 10, 5, 100, True),
        (0, 5, 5, 100, False),
        (50, 10, 0, 6000, True),
    ],
)
def test_sft_and_grpo_seed_ranges_stay_disjoint(first_seed, n, sft_first_seed, sft_n, overlaps):
    if overlaps:
        with pytest.raises(ValueError, match="overlap SFT seeds"):
            grpo_data.reject_seed_overlap(first_seed, n, sft_first_seed, sft_n)
    else:
        grpo_data.reject_seed_overlap(first_seed, n, sft_first_seed, sft_n)


def test_online_general_rows_without_system_turn_or_answer_are_refused():
    general = build_general(4)
    with pytest.raises(ValueError, match="row 1: the prompt opens with a 'user' turn"):
        build(general=[general[0], general[1] | {"prompt": general[1]["prompt"][1:]}])
    with pytest.raises(ValueError, match="row 0: the answer"):
        build(general=[{"prompt": general[0]["prompt"]}])
    with pytest.raises(ValueError, match="takes 3 general rows"):
        build(general=general[:2])


def test_online_cli_writes_rows_and_meta_and_checks_the_sft_range(tmp_path):
    general_path = tmp_path / "general.jsonl"
    write_rows(general_path, build_general())
    out, meta_out = tmp_path / "train_grpo.jsonl", tmp_path / "train_grpo_meta.jsonl"
    argv = [
        *("online", "--first_seed", str(FIRST_SEED), "--n", str(N_ITEMS), "--out", str(out)),
        *("--meta_out", str(meta_out), "--general", str(general_path), "--general_source", SOURCE),
    ]
    grpo_data.main([*argv, "--sft_first_seed", "0", "--sft_n", "6000"])
    expected, _ = build()
    assert read_rows(out) == [row for row, _ in expected] and read_rows(meta_out) == [meta for _, meta in expected]
    out.unlink()
    with pytest.raises(ValueError, match="overlap SFT seeds"):
        grpo_data.main([*argv, "--sft_first_seed", "9000", "--sft_n", "1001"])
    with pytest.raises(SystemExit):
        grpo_data.main([*argv, "--sft_first_seed", "0"])
    assert not out.exists()


@pytest.mark.parametrize(
    ("completion", "answer", "reward"),
    [
        (boxed("pay_api|disk_full"), "pay_api|disk_full", 1.0),
        (boxed(" pay_api|disk_full "), "pay_api|disk_full", 1.0),
        (boxed("Pay_API|disk_full"), "pay_api|disk_full", 0.0),
        (boxed("pay_api|dns_failure"), "pay_api|disk_full", 0.0),
        (boxed("pay_api | disk_full"), "pay_api|disk_full", 0.0),
        ("pay_api|disk_full", "pay_api|disk_full", 0.0),
        ("\\boxed{}", "", 0.0),
        ("\\boxed{a|b} then \\boxed{pay_api|disk_full}", "pay_api|disk_full", 1.0),
        ("\\boxed{pay_api|disk_full} then \\boxed{a|b}", "pay_api|disk_full", 0.0),
        ("so \\boxed{$1,200}", "600 * 2 = 1200\n#### 1,200", 1.0),
        ("so \\boxed{1200.0}", "#### 1200", 0.0),
    ],
)
def test_accuracy_reward_follows_the_training_rule(completion, answer, reward):
    assert accuracy.accuracy_reward(completion, answer) == reward
    verifiable = pytest.importorskip("halo.rewards.graders.verifiable", reason="imports only inside the Halo image")
    assert verifiable.accuracy_reward([completion], [answer]) == [reward]


def test_offline_rows_carry_assistant_turns_and_rewards(tmp_path):
    items = generate.build_items("train", 2, first_seed=FIRST_SEED)
    texts = [
        [boxed(items[0]["answer"]), boxed(items[0]["answer"].upper()), "no box", boxed("a|b")],
        [boxed("a|b"), boxed(items[1]["answer"])],
    ]
    samples = [
        {"id": item["id"], "seed": item["seed"], "completions": completions}
        for item, completions in zip(items, texts, strict=True)
    ]
    rows = grpo_data.build_offline_rows(samples)
    for row, item, completions in zip(rows, items, texts, strict=True):
        assert list(row) == ["prompt", "completions", "answer"]
        assert row["prompt"] == item["prompt"] and row["answer"] == item["answer"]
        assert row["completions"] == [[{"role": "assistant", "content": text}] for text in completions]
    scored = grpo_data.with_accuracy_rewards(rows)
    assert [row["rewards"] for row in scored] == [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0]]
    assert [{key: row[key] for key in rows[0]} for row in scored] == rows

    samples_path = tmp_path / "samples.jsonl"
    write_rows(samples_path, [{"seed": sample["seed"], "completions": sample["completions"]} for sample in samples])
    out, scored_out = tmp_path / "rows.jsonl", tmp_path / "scored.jsonl"
    grpo_data.main(["offline", "--samples", str(samples_path), "--out", str(out)])
    assert read_rows(out) == rows and not scored_out.exists()
    grpo_data.main(["offline", "--samples", str(samples_path), "--out", str(out), "--scored_out", str(scored_out)])
    assert read_rows(out) == rows and read_rows(scored_out) == scored


def test_offline_refuses_bad_samples():
    seed = FIRST_SEED
    good = {"seed": seed, "completions": ["text"]}
    with pytest.raises(ValueError, match="outside split 'train'"):
        grpo_data.build_offline_rows([{"seed": task.SPLITS["test"].first_seed, "completions": ["text"]}])
    with pytest.raises(ValueError, match="row 2: seed 10000 repeats"):
        grpo_data.build_offline_rows([good, good])
    with pytest.raises(ValueError, match="is not 'gp-train-10000'"):
        grpo_data.build_offline_rows([good | {"id": "gp-train-10001"}])
    with pytest.raises(ValueError, match="no integer 'seed'"):
        grpo_data.build_offline_rows([{"id": "gp-train-10000", "completions": ["text"]}])
    for completions in ([], "text", [["text"]], None):
        with pytest.raises(ValueError, match="non-empty list of strings"):
            grpo_data.build_offline_rows([{"seed": seed, "completions": completions}])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
