"""The JSONL row files of the Grounded Pager data builders: reading and writing them, an item's provenance fields,
the prompt-size cut and the mix of task rows with general rows at a fixed share."""

import argparse
import json
import random
from collections.abc import Callable
from pathlib import Path

from scripts.grounded_pager import task

PROVENANCE_FIELDS = ("id", "split", "seed", "generator_version", "fault_family", "topology_hash")

Pair = tuple[dict, dict]


def read_jsonl(path: Path) -> list[dict]:
    """The rows of ``path``; raises when the file is missing or holds none."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} holds no rows")
    return rows


def write_jsonl(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        handle.writelines(json.dumps(row, ensure_ascii=False) + "\n" for row in rows)


def write_mix(pairs: list[Pair], counts: dict[str, int], out: Path, meta_out: Path) -> None:
    """Rows to ``out`` and their provenance to ``meta_out``, line for line; prints the counts."""
    write_jsonl(out, [row for row, _ in pairs])
    write_jsonl(meta_out, [meta for _, meta in pairs])
    for name, count in counts.items():
        print(f"{name}: {count}")
    print(f"wrote {len(pairs)} rows to {out} and their provenance to {meta_out}")


def provenance(item: dict) -> dict:
    return {field: item[field] for field in PROVENANCE_FIELDS}


def validate_messages(messages: object, where: str) -> None:
    """Raises unless ``messages`` is a non-empty list of ``{"role", "content"}`` entries with string content."""
    if not isinstance(messages, list) or not messages:
        raise ValueError(f"{where}: expected a non-empty message list, found {type(messages).__name__}")
    for message in messages:
        if not isinstance(message, dict) or not isinstance(message.get("content"), str) or "role" not in message:
            raise ValueError(f"{where}: every message carries a role and string content, found {message!r}")


def _within_prompt_chars(
    pairs: list[Pair], prompt_of: Callable[[dict], list[dict]], max_prompt_chars: int
) -> list[Pair]:
    return [
        pair for pair in pairs if sum(len(message["content"]) for message in prompt_of(pair[0])) <= max_prompt_chars
    ]


def general_count(task_count: int, share: float) -> int:
    """How many general rows make ``share`` of a mix that holds ``task_count`` task rows."""
    if not 0.0 <= share < 1.0:
        raise ValueError(f"--general_share is {share}; it lies in [0, 1)")
    return round(task_count * share / (1.0 - share))


def mix_rows(
    task_pairs: list[Pair],
    general_pairs: list[Pair],
    prompt_of: Callable[[dict], list[dict]],
    share: float,
    max_prompt_chars: int,
    seed: int,
) -> tuple[list[Pair], dict[str, int]]:
    """Every task pair plus a random draw of general pairs making up ``share`` of the result, shuffled by ``seed``.
    Pairs whose prompt (``prompt_of`` a row) is over ``max_prompt_chars`` characters are dropped first. With no
    general rows nothing is mixed in. Also returns the counts read, dropped and written per kind. Raises if the
    general pool is too small or no row is left."""
    task_kept = _within_prompt_chars(task_pairs, prompt_of, max_prompt_chars)
    general_kept = _within_prompt_chars(general_pairs, prompt_of, max_prompt_chars)
    wanted = general_count(len(task_kept), share) if general_pairs else 0
    if wanted > len(general_kept):
        raise ValueError(
            f"a {share} general share of {len(task_kept)} task rows takes {wanted} general rows, "
            f"but only {len(general_kept)} are usable; pass a larger --general file or a smaller --general_share"
        )
    if not task_kept:
        raise ValueError(f"no task row holds a prompt of at most {max_prompt_chars} characters")
    rng = random.Random(seed)
    mixed = task_kept + rng.sample(general_kept, wanted)
    rng.shuffle(mixed)
    counts = {
        "task_rows_read": len(task_pairs),
        "task_rows_over_prompt_chars": len(task_pairs) - len(task_kept),
        "task_rows_written": len(task_kept),
        "general_rows_read": len(general_pairs),
        "general_rows_over_prompt_chars": len(general_pairs) - len(general_kept),
        "general_rows_written": wanted,
    }
    return mixed, counts


def add_mix_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--general", type=Path, help="Local JSONL of general rows to mix in; nothing is downloaded.")
    parser.add_argument("--general_source", help="Where --general came from, recorded in the meta file.")
    parser.add_argument("--general_share", type=float, default=0.15, help="Share of general rows in the output.")
    parser.add_argument(
        "--max_prompt_chars",
        type=int,
        default=task.MAX_PROMPT_CHARS,
        help="Rows whose prompt messages hold more characters are dropped.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Seeds the general draw and the shuffle.")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--meta_out", type=Path, required=True, help="Provenance per row, in the order of --out.")


def validate_mix_arguments(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Exits with a usage error unless ``--general`` and ``--general_source`` come together."""
    if (args.general is None) != (args.general_source is None):
        parser.error("--general and --general_source are given together")


def general_meta(source: str, row_index: int) -> dict:
    return {"source": source, "row_index": row_index}
