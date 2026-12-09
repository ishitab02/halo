"""Teacher investigations for the SFT warm start: a teacher model investigates ``train`` incidents through the four
tools, and only episodes that end with a perfectly formatted, grounded-correct reply, with no nudge or cut turn, are
kept as Halo SFT rows (OpenAI tool-call messages plus the tool schema). Writes every episode, the kept rows and a
token count. Run: ``python scripts/grounded_pager/investigation_teacher.py --base_url URL --model ID --teacher_label
"nebius: ID" --api_key_env NEBIUS_API_KEY --n 50 --out /tmp/gp-teacher``."""

import argparse
import json
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import (  # noqa: E402
    generate,
    investigation,
    investigation_eval_local,
    investigation_rows,
    task,
)

TEACHER_SPLITS = ("train", "train_shared", "train_metrics")
TOOLS_FIELD = "tools"


def build_records(split: str, first_seed: int, n: int, faults: tuple[str, ...] = ()) -> list[dict]:
    """Incidents of training split ``split`` for seeds ``first_seed`` to ``first_seed + n - 1``, only of ``faults``
    when given; ValueError for a split outside ``TEACHER_SPLITS``, seeds outside the split or a fault it never
    injects."""
    if split not in TEACHER_SPLITS:
        raise ValueError(f"{split!r} is not a training split; teacher traces come from {', '.join(TEACHER_SPLITS)}")
    spec = task.SPLITS[split]
    unknown = set(faults) - set(spec.faults)
    if unknown:
        raise ValueError(f"faults {sorted(unknown)} never occur in the {split} split")
    if first_seed < spec.first_seed or first_seed + n > spec.first_seed + spec.size:
        raise ValueError(f"seeds {first_seed}..{first_seed + n - 1} fall outside the {split} split")
    incidents = [generate.build_incident(split, seed) for seed in range(first_seed, first_seed + n)]
    return [
        {**incident.item, "_incident": incident}
        for incident in incidents
        if not faults or incident.item["fault_family"] in faults
    ]


def is_clean_success(episode: dict) -> bool:
    """Grounded-correct with a valid format, ended by the model's own reply, and with no synthetic user turn."""
    scores = episode["info"][investigation.SCORES_KEY]
    users = [message for message in episode["messages"] if message["role"] == "user"]
    return (
        episode["info"]["completed"]
        and not episode["truncated"]
        and scores["grounded_correct"] == 1.0
        and scores["format_ok"] == 1.0
        and len(users) == 1
    )


def sft_row(episode: dict, tools: list[dict], teacher: str) -> dict:
    """The kept episode as a Halo SFT row: the conversation, the tool schema and the incident's provenance."""
    _, split, seed = episode["id"].split("-")
    provenance = investigation_rows.build_row(split, int(seed), teacher=teacher, include_bundle=False)
    del provenance["prompt"]  # the opening is the first user message; a prompt column would read as prompt/completion
    messages = [
        {key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id", "name") if key in message}
        for message in episode["messages"]
    ]
    return {**provenance, "messages": messages, TOOLS_FIELD: tools, "sampling_seed": episode["sampling_seed"]}


def usage_summary(episodes: list[dict], kept: int, price_in: float | None, price_out: float | None) -> dict:
    prompt = sum(episode["info"]["eval_stats"]["prompt_tokens"] for episode in episodes)
    completion = sum(episode["info"]["eval_stats"]["completion_tokens"] for episode in episodes)
    summary = {
        "episodes": len(episodes),
        "kept": kept,
        "keep_rate": round(kept / len(episodes), 4),
        "prompt_tokens": prompt,
        "completion_tokens": completion,
    }
    if price_in is not None and price_out is not None:
        cost = (prompt * price_in + completion * price_out) / 1_000_000
        summary["cost_usd"] = round(cost, 6)
        summary["cost_usd_per_kept"] = round(cost / kept, 6) if kept else None
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base_url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--teacher_label", required=True, help='Provenance stamp, "<service>: <model>".')
    parser.add_argument("--api_key_env", required=True, help="Environment variable holding the API key.")
    parser.add_argument("--split", choices=TEACHER_SPLITS, default=TEACHER_SPLITS[0])
    parser.add_argument("--n", type=int, required=True, help="Incidents to attempt.")
    parser.add_argument("--first_seed", type=int, help="First incident seed (default: the split's first seed).")
    parser.add_argument("--sampling_seed", type=int, default=0)
    parser.add_argument("--faults", nargs="+", default=(), help="Attempt only incidents of these fault families.")
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--price_in", type=float, help="USD per million prompt tokens, for the cost line.")
    parser.add_argument("--price_out", type=float, help="USD per million completion tokens, for the cost line.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory outside the repository.")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(REPO_ROOT):
        parser.error("--out must be outside the repository")
    if args.first_seed is None:
        args.first_seed = task.SPLITS[args.split].first_seed
    if args.api_key_env not in os.environ:
        raise SystemExit(f"--api_key_env names {args.api_key_env}, which is not set in the environment")

    backend = investigation_eval_local.OpenAIAgentBackend(
        args.base_url,
        args.model,
        investigation_eval_local.INVESTIGATION_SAMPLING,
        args.concurrency,
        os.environ[args.api_key_env],
    )
    episodes = investigation_eval_local.run_split_seed(
        backend,
        build_records(args.split, args.first_seed, args.n, tuple(args.faults)),
        split=args.split,
        seed=args.sampling_seed,
    )
    tools = investigation_eval_local.investigation_tools_schema()
    rows = [sft_row(episode, tools, args.teacher_label) for episode in episodes if is_clean_success(episode)]

    args.out.mkdir(parents=True, exist_ok=True)
    tag = f"{args.split}-seed{args.first_seed}-n{args.n}-s{args.sampling_seed}" + "".join(
        f"-{fault}" for fault in args.faults
    )
    (args.out / f"episodes-{tag}.jsonl").write_text(
        "".join(json.dumps(episode) + "\n" for episode in episodes), encoding="utf-8"
    )
    (args.out / f"sft-{tag}.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    summary = usage_summary(episodes, len(rows), args.price_in, args.price_out)
    (args.out / f"usage-{tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
