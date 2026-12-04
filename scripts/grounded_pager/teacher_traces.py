"""Teacher traces for the SFT warm start. Samples a teacher on ``train`` items and keeps, per item, the first
completion whose answer and evidence the scorer confirms. Run as ``python scripts/grounded_pager/teacher_traces.py
--base_url URL --model ID --teacher_label "nebius: ID" ...``."""

import argparse
import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import accuracy, chat_sampling, generate, rows, scoring  # noqa: E402

SPLIT = "train"
KEEP_METRICS = ("format_ok", "exact_acc", "grounded_correct", "evidence_precision")
LOW_KEEP_RATE = 0.2
TEACHER_LABEL_PATTERN = re.compile(r"[^:\s][^:]*: \S.*")


def is_kept(item: dict, completion: str) -> bool:
    """True if every ``KEEP_METRICS`` value is 1.0, the reply claims no action taken, and the box also earns Halo's
    case-sensitive accuracy reward."""
    scores = scoring.score_item(item, completion)
    return (
        all(scores[metric] == 1.0 for metric in KEEP_METRICS)
        and scores["remediation_claim"] == 0.0
        and accuracy.accuracy_reward(completion, item["answer"]) == 1.0
    )


def select_traces(
    items: list[dict], completions: dict[int, list[str]], teacher_label: str
) -> tuple[list[dict], dict[str, tuple[int, int]]]:
    """One row per item with a kept completion (its first), and (kept, items) per fault family."""
    traces = []
    counts: dict[str, tuple[int, int]] = {}
    for item in items:
        kept = next((text for text in completions[item["seed"]] if is_kept(item, text)), None)
        family_kept, family_items = counts.get(item["fault_family"], (0, 0))
        counts[item["fault_family"]] = (family_kept + (kept is not None), family_items + 1)
        if kept is not None:
            traces.append(
                {**rows.provenance(item), "teacher": teacher_label, "completion": kept, "prompt": item["prompt"]}
            )
    return traces, counts


def format_keep_rates(counts: dict[str, tuple[int, int]]) -> str:
    kept = sum(family_kept for family_kept, _ in counts.values())
    total = sum(family_items for _, family_items in counts.values())
    lines = [f"kept {kept} of {total} items ({kept / total:.1%})"]
    for family in sorted(counts):
        family_kept, family_items = counts[family]
        rate = family_kept / family_items
        flag = f"  under {LOW_KEEP_RATE:.0%}: read examples" if rate < LOW_KEEP_RATE else ""
        lines.append(f"  {family:<24}{family_kept:>6} / {family_items:<6}{rate:>7.1%}{flag}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Sample a teacher on train items and keep the confirmed traces.")
    chat_sampling.add_sampling_arguments(parser, samples=2, temperature=0.7, concurrency=8)
    parser.add_argument("--teacher_label", required=True, help='Recorded on every row, as "<service>: <model id>".')
    parser.add_argument("--first_seed", type=int, default=0, help="First train item seed.")
    parser.add_argument("--n", type=int, default=6000, help="Number of train items.")
    parser.add_argument("--cache", type=Path, required=True, help="Directory of the resumable completion cache.")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args(argv)
    if not TEACHER_LABEL_PATTERN.fullmatch(args.teacher_label):
        parser.error(f'--teacher_label is {args.teacher_label!r}; write it as "<service>: <model id>"')
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    items = generate.build_items(SPLIT, args.n, first_seed=args.first_seed)
    completions = chat_sampling.draw_for_args(args, items, SPLIT)
    traces, counts = select_traces(items, completions, args.teacher_label)
    print(format_keep_rates(counts))
    if not traces:
        raise ValueError("no completion passed the filter; nothing was written")
    rows.write_jsonl(args.out, traces)
    print(f"wrote {len(traces)} traces to {args.out}")


if __name__ == "__main__":
    main()
