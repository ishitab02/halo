"""GRPO datasets. ``online`` writes ``prompt``/``answer`` rows from ``train`` items mixed with general rows.
``offline`` turns sampled completions into Halo offline-GRPO rows, optionally with accuracy rewards. Run as ``python
scripts/grounded_pager/grpo_data.py online --out train_grpo.jsonl --meta_out meta.jsonl``."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import accuracy, generate, rows  # noqa: E402

SPLIT = "train"
ITEM_SOURCE = "generator"


def reject_seed_overlap(first_seed: int, n: int, sft_first_seed: int, sft_n: int) -> None:
    """Raises when the GRPO seeds share a seed with the SFT seeds."""
    if first_seed < sft_first_seed + sft_n and sft_first_seed < first_seed + n:
        raise ValueError(
            f"GRPO seeds {first_seed} to {first_seed + n - 1} overlap SFT seeds "
            f"{sft_first_seed} to {sft_first_seed + sft_n - 1}; pick a disjoint --first_seed"
        )


def general_pair(row: dict, source: str, row_index: int) -> rows.Pair:
    """The ``prompt``/``answer`` row of one general row; raises unless its prompt opens with a system turn."""
    where = f"{source} row {row_index}"
    rows.validate_messages(row.get("prompt"), where)
    if row["prompt"][0]["role"] != "system":
        raise ValueError(f"{where}: the prompt opens with a {row['prompt'][0]['role']!r} turn, not a system turn")
    if not isinstance(row.get("answer"), str) or not row["answer"].strip():
        raise ValueError(f"{where}: the answer is missing or blank")
    return {"prompt": row["prompt"], "answer": row["answer"]}, rows.general_meta(source, row_index)


def _prompt_messages(row: dict) -> list[dict]:
    return row["prompt"]


def build_online_pairs(
    first_seed: int,
    n: int,
    general: list[dict],
    general_source: str | None,
    general_share: float,
    max_prompt_chars: int,
    seed: int,
) -> tuple[list[rows.Pair], dict[str, int]]:
    """The shuffled online rows with their provenance, and the ``rows.mix_rows`` counts.

    Raises ValueError when the seeds leave the train split.
    """
    return rows.mix_rows(
        [
            ({"prompt": item["prompt"], "answer": item["answer"]}, {"source": ITEM_SOURCE, **rows.provenance(item)})
            for item in generate.build_items(SPLIT, n, first_seed=first_seed)
        ],
        [general_pair(row, general_source, index) for index, row in enumerate(general)],
        _prompt_messages,
        general_share,
        max_prompt_chars,
        seed,
    )


def build_offline_rows(samples: list[dict]) -> list[dict]:
    """One ``{prompt, completions, answer}`` row per sampled train item, each completion as an assistant turn.

    Raises on a seed outside the train split, a repeated seed, an ``id`` that is not the seed's item, or a row
    without string completions.
    """
    offline_rows = []
    seen: set[int] = set()
    for number, sample in enumerate(samples, 1):
        if not isinstance(sample.get("seed"), int):
            raise ValueError(f"samples row {number}: no integer 'seed'")
        if sample["seed"] in seen:
            raise ValueError(f"samples row {number}: seed {sample['seed']} repeats; one row holds a prompt's group")
        seen.add(sample["seed"])
        item = generate.build_item(SPLIT, sample["seed"])
        if sample.get("id", item["id"]) != item["id"]:
            raise ValueError(f"samples row {number}: id {sample['id']!r} is not {item['id']!r}, the item of its seed")
        completions = sample.get("completions")
        if not isinstance(completions, list) or not completions or not all(isinstance(c, str) for c in completions):
            raise ValueError(f"samples row {number}: 'completions' is not a non-empty list of strings")
        offline_rows.append(
            {
                "prompt": item["prompt"],
                "completions": [[{"role": "assistant", "content": text}] for text in completions],
                "answer": item["answer"],
            }
        )
    return offline_rows


def with_accuracy_rewards(offline_rows: list[dict]) -> list[dict]:
    """The rows with a ``rewards`` list holding Halo's accuracy reward of every completion."""
    return [
        row
        | {
            "rewards": [
                accuracy.accuracy_reward(completion[0]["content"], row["answer"]) for completion in row["completions"]
            ]
        }
        for row in offline_rows
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Grounded Pager GRPO datasets.")
    commands = parser.add_subparsers(dest="command", required=True)

    online = commands.add_parser("online", help="prompt/answer rows for online GRPO.")
    online.add_argument("--first_seed", type=int, default=10_000, help="First train item seed.")
    online.add_argument("--n", type=int, default=4000, help="Number of train items.")
    online.add_argument("--sft_first_seed", type=int, help="First item seed of the SFT traces, to refuse an overlap.")
    online.add_argument("--sft_n", type=int, help="Number of SFT item seeds.")
    rows.add_mix_arguments(online)

    offline = commands.add_parser("offline", help="Offline-GRPO rows from sampled completions.")
    offline.add_argument("--samples", type=Path, required=True, help="Output of sample_completions.py on train.")
    offline.add_argument("--out", type=Path, required=True, help="Rows for 'halo run score-offline-grpo'.")
    offline.add_argument("--scored_out", type=Path, help="The same rows with accuracy rewards, ready to train on.")

    args = parser.parse_args(argv)
    if args.command == "online":
        rows.validate_mix_arguments(online, args)
        if (args.sft_first_seed is None) != (args.sft_n is None):
            online.error("--sft_first_seed and --sft_n are given together")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.command == "online":
        if args.sft_n is not None:
            reject_seed_overlap(args.first_seed, args.n, args.sft_first_seed, args.sft_n)
        pairs, counts = build_online_pairs(
            args.first_seed,
            args.n,
            rows.read_jsonl(args.general) if args.general else [],
            args.general_source,
            args.general_share,
            args.max_prompt_chars,
            args.seed,
        )
        rows.write_mix(pairs, counts, args.out, args.meta_out)
        return
    offline_rows = build_offline_rows(rows.read_jsonl(args.samples))
    rows.write_jsonl(args.out, offline_rows)
    print(f"wrote {len(offline_rows)} rows to {args.out}")
    if args.scored_out is not None:
        scored = with_accuracy_rewards(offline_rows)
        rows.write_jsonl(args.scored_out, scored)
        tied = sum(len(set(row["rewards"])) == 1 for row in scored)
        mean = sum(sum(row["rewards"]) for row in scored) / sum(len(row["rewards"]) for row in scored)
        print(f"wrote {len(scored)} scored rows to {args.scored_out}: mean reward {mean:.4f}, {tied} tied groups")


if __name__ == "__main__":
    main()
