"""Rows for the investigation environment: the opening a responder sees, the answer, and the split and seed the
environment rebuilds the incident from. Run: ``python scripts/grounded_pager/investigation_rows.py --split gate --n 100
--out gate.jsonl``."""

import argparse
import json
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate, investigation, task  # noqa: E402


def build_row(split: str, seed: int) -> dict:
    incident = generate.build_incident(split, seed)
    item = incident.item
    return {
        "id": item["id"],
        "prompt": investigation.open_investigation(incident).opening(),
        "answer": item["answer"],
        "split": split,
        "seed": seed,
        "fault_family": item["fault_family"],
        "generator_version": task.GENERATOR_VERSION,
    }


def build_rows(split: str, n: int, first_seed: int | None = None) -> list[dict]:
    """Rows for seeds ``first_seed`` onward (the split's first seed by default); ValueError outside the split."""
    start = task.SPLITS[split].first_seed if first_seed is None else first_seed
    return [build_row(split, seed) for seed in range(start, start + n)]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=tuple(task.SPLITS))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--item_seed", type=int, default=None, help="first seed; the split's first seed by default")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    rows = build_rows(args.split, args.n, args.item_seed)
    args.out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


if __name__ == "__main__":
    main()
