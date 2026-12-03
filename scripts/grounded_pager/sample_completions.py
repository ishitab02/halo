"""Samples several completions per Grounded Pager item from an OpenAI-compatible server and writes one
``{id, seed, completions}`` row per item, the input of ``grpo_data.py offline``.
Run as ``python scripts/grounded_pager/sample_completions.py --base_url URL --model ID --first_seed S --n N ...``."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import chat_sampling, generate, rows  # noqa: E402

# test, heldout and the fresh splits are sampled only by the eval command.
SPLITS = ("train", "val", "gate")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample completions for a run of Grounded Pager items.")
    chat_sampling.add_sampling_arguments(parser, samples=8, temperature=1.0, concurrency=16)
    parser.add_argument("--split", choices=SPLITS, default="train")
    parser.add_argument("--first_seed", type=int, required=True, help="First item seed.")
    parser.add_argument("--n", type=int, required=True, help="Number of items.")
    parser.add_argument("--cache", type=Path, help="Directory of a resumable completion cache; memory only without.")
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    items = generate.build_items(args.split, args.n, first_seed=args.first_seed)
    completions = chat_sampling.draw_for_args(args, items, args.split)
    rows.write_jsonl(
        args.out,
        [{"id": item["id"], "seed": item["seed"], "completions": completions[item["seed"]]} for item in items],
    )
    print(f"wrote {args.samples} completions for each of {len(items)} {args.split} items to {args.out}")


if __name__ == "__main__":
    main()
