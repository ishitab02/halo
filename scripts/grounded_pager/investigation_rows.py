"""Rows for the investigation environment: the opening a responder sees, full item provenance, bundle SHA-256 and
rendered bundle, and the split and seed the environment rebuilds from. Run: ``python
scripts/grounded_pager/investigation_rows.py --split gate --n 100 --out gate.jsonl``."""

import argparse
import hashlib
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate, investigation, rows, task  # noqa: E402


def bundle_sha256(bundle_text: str) -> str:
    return hashlib.sha256(bundle_text.encode("utf-8")).hexdigest()


def build_row(
    split: str,
    seed: int,
    *,
    teacher: str | None = None,
    include_bundle: bool = True,
) -> dict:
    """One investigation row with opening prompt, answer, provenance and bundle SHA-256."""
    if teacher is not None and not teacher.strip():
        raise ValueError("teacher must be a non-empty string when provided")
    incident = generate.build_incident(split, seed)
    item = incident.item
    bundle_text = incident.bundle.text
    row = {
        **rows.provenance(item),
        "n_services": item["n_services"],
        "n_lines": item["n_lines"],
        "red_herrings": item["red_herrings"],
        "bundle_sha256": bundle_sha256(bundle_text),
        "prompt": investigation.open_investigation(incident).opening(),
        "answer": item["answer"],
    }
    if include_bundle:
        row["rendered_bundle"] = bundle_text
    if teacher is not None:
        row["teacher"] = teacher
    return row


def build_rows(
    split: str,
    n: int,
    first_seed: int | None = None,
    *,
    teacher: str | None = None,
    include_bundle: bool = True,
) -> list[dict]:
    """Rows for seeds ``first_seed`` onward (the split's first seed by default); ValueError outside the split."""
    if split not in task.SPLITS:
        raise ValueError(f"unknown split {split!r}; task.SPLITS holds {', '.join(task.SPLITS)}")
    spec = task.SPLITS[split]
    start = spec.first_seed if first_seed is None else first_seed
    stop = None if spec.size is None else spec.first_seed + spec.size
    if n < 0 or start < spec.first_seed or (stop is not None and start + n > stop):
        raise ValueError(
            f"seeds {start} to {start + n - 1} fall outside split {split!r}, "
            f"which owns {spec.first_seed} to {'any larger seed' if stop is None else stop - 1}"
        )
    return [
        build_row(split, seed, teacher=teacher, include_bundle=include_bundle)
        for seed in range(start, start + n)
    ]


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=tuple(task.SPLITS))
    parser.add_argument("--n", type=int, required=True)
    parser.add_argument("--item_seed", type=int, default=None, help="first seed; the split's first seed by default")
    parser.add_argument("--teacher", default=None, help="optional teacher identifier stamped on every row")
    parser.add_argument(
        "--no_rendered_bundle",
        "--omit_rendered_bundle",
        action="store_false",
        dest="include_bundle",
        help="omit rendered_bundle from rows while keeping bundle_sha256",
    )
    parser.add_argument("--out", type=Path, required=True)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    built = build_rows(
        args.split,
        args.n,
        args.item_seed,
        teacher=args.teacher,
        include_bundle=args.include_bundle,
    )
    rows.write_jsonl(args.out, built)


if __name__ == "__main__":
    main()
