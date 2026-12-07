"""Contamination check between training rows and eval items: exact duplicates by SHA-256 of the normalized bundle, near
duplicates by MinHash over 5-token shingles with LSH."""

import argparse
import hashlib
import json
import re
import struct
import sys
from collections import defaultdict
from operator import eq
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import scoring  # noqa: E402

SHINGLE_TOKENS = 5
PERMUTATIONS = 128
# 64 bands of 2 rows propose a pair of Jaccard similarity s with probability 1 - (1 - s^2)^64: 0.93 at s = 0.2.
BANDS = 64
NEAR_DUPLICATE_THRESHOLD = 0.8
HISTOGRAM_BINS = 10
LISTED_PAIRS = 10

_ROWS_PER_BAND = PERMUTATIONS // BANDS
_SIGNATURE_FORMAT = f"<{PERMUTATIONS}I"
_SIGNATURE_BYTES = struct.calcsize(_SIGNATURE_FORMAT)


_LINE_ID = re.compile(r"l\d{3}")


def normalize_bundle(text: str) -> str:
    return " ".join(text.lower().split())


def row_bundle(row: dict) -> str:
    """The normalized user turn of an item (``prompt``) or an SFT row (``messages``). Raises if the row has neither or
    the turn is empty."""
    if "prompt" in row:
        messages = row["prompt"]
    elif "messages" in row:
        messages = row["messages"]
    else:
        raise ValueError(f"row_bundle: row {row.get('id')!r} has neither 'prompt' nor 'messages'")
    bundle = normalize_bundle(scoring.user_turn(messages))
    if not bundle:
        raise ValueError(f"row_bundle: row {row.get('id')!r} has an empty user turn")
    return bundle


def bundle_digest(bundle: str) -> str:
    return hashlib.sha256(bundle.encode()).hexdigest()


def minhash_signature(bundle: str) -> tuple[int, ...]:
    """``PERMUTATIONS`` minima over the bundle's shingles, one per 32-bit slice of each shingle's SHAKE-256 output.
    Line IDs are left out of the shingles, so a renumbered copy of a bundle still matches it."""
    tokens = [token for token in bundle.split() if not _LINE_ID.fullmatch(token)]
    count = max(len(tokens) - SHINGLE_TOKENS + 1, 1)
    shingles = {" ".join(tokens[start : start + SHINGLE_TOKENS]) for start in range(count)}
    hashes = [
        struct.unpack(_SIGNATURE_FORMAT, hashlib.shake_256(shingle.encode()).digest(_SIGNATURE_BYTES))
        for shingle in shingles
    ]
    return tuple(map(min, zip(*hashes, strict=True)))


def estimate_jaccard(left: tuple[int, ...], right: tuple[int, ...]) -> float:
    return sum(map(eq, left, right)) / PERMUTATIONS


def _band_keys(signature: tuple[int, ...]) -> list[tuple[int, ...]]:
    return [(band, *signature[band * _ROWS_PER_BAND : (band + 1) * _ROWS_PER_BAND]) for band in range(BANDS)]


def _pair_order(pair: tuple[float, str, str]) -> tuple[float, str, str]:
    similarity, train_id, eval_id = pair
    return (-similarity, train_id, eval_id)


def build_report(train_rows: list[dict], eval_rows: list[dict]) -> dict:
    """Exact and near-duplicate overlap of ``eval_rows`` with ``train_rows``. Only pairs LSH proposes are compared; an
    eval row with no proposed pair counts as 0.0 and is tallied in ``eval_rows_without_candidate``."""
    if not train_rows or not eval_rows:
        raise ValueError(
            f"build_report: {len(train_rows)} train rows and {len(eval_rows)} eval rows; both are required"
        )
    train_bundles = [row_bundle(row) for row in train_rows]
    train_ids_by_digest = defaultdict(list)
    buckets = defaultdict(list)
    train_signatures = []
    for index, bundle in enumerate(train_bundles):
        train_ids_by_digest[bundle_digest(bundle)].append(train_rows[index]["id"])
        signature = minhash_signature(bundle)
        train_signatures.append(signature)
        for key in _band_keys(signature):
            buckets[key].append(index)

    exact_pairs = []
    near_pairs = []
    pairs_above_threshold = 0
    without_candidate = 0
    histogram = [0] * HISTOGRAM_BINS
    for row in eval_rows:
        bundle = row_bundle(row)
        exact_pairs.extend(
            {"train_id": train_id, "eval_id": row["id"]}
            for train_id in train_ids_by_digest.get(bundle_digest(bundle), ())
        )
        signature = minhash_signature(bundle)
        candidates = {index for key in _band_keys(signature) for index in buckets.get(key, ())}
        closest = 0.0
        for index in candidates:
            similarity = estimate_jaccard(train_signatures[index], signature)
            closest = max(closest, similarity)
            pairs_above_threshold += similarity > NEAR_DUPLICATE_THRESHOLD
            near_pairs.append((similarity, train_rows[index]["id"], row["id"]))
        if len(near_pairs) > 100 * LISTED_PAIRS:
            near_pairs = sorted(near_pairs, key=_pair_order)[:LISTED_PAIRS]
        without_candidate += not candidates
        histogram[min(int(closest * HISTOGRAM_BINS), HISTOGRAM_BINS - 1)] += 1

    listed = sorted(near_pairs, key=_pair_order)[:LISTED_PAIRS]
    return {
        "train_rows": len(train_rows),
        "eval_rows": len(eval_rows),
        "shingle_tokens": SHINGLE_TOKENS,
        "permutations": PERMUTATIONS,
        "bands": BANDS,
        "near_duplicate_threshold": NEAR_DUPLICATE_THRESHOLD,
        "exact_duplicate_pairs": len(exact_pairs),
        "exact_duplicates": exact_pairs[:LISTED_PAIRS],
        "max_jaccard_estimate": listed[0][0] if listed else 0.0,
        "pairs_above_threshold": pairs_above_threshold,
        "eval_rows_without_candidate": without_candidate,
        "max_similarity_histogram": {
            f"{start / HISTOGRAM_BINS:.1f}-{(start + 1) / HISTOGRAM_BINS:.1f}": count
            for start, count in enumerate(histogram)
        },
        "top_pairs": [
            {"train_id": train_id, "eval_id": eval_id, "jaccard_estimate": similarity}
            for similarity, train_id, eval_id in listed
        ],
    }


def load_rows(paths: list[Path]) -> list[dict]:
    """Every JSONL row of ``paths``; a row without an ``id`` takes ``<file name>:<line number>``."""
    rows = []
    for path in paths:
        for number, line in enumerate(path.read_text().splitlines(), start=1):
            if line.strip():
                row = json.loads(line)
                row.setdefault("id", f"{path.name}:{number}")
                rows.append(row)
    return rows


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description="Report exact and near-duplicate bundles shared by train and eval rows."
    )
    parser.add_argument("--train", nargs="+", type=Path, required=True, help="Training JSONL files.")
    parser.add_argument("--eval", nargs="+", type=Path, required=True, help="Eval JSONL files.")
    parser.add_argument("--out", type=Path, required=True, help="Where the JSON report is written.")
    args = parser.parse_args(argv)
    report = build_report(load_rows(args.train), load_rows(args.eval))
    report = {
        "train_files": [str(path) for path in args.train],
        "eval_files": [str(path) for path in args.eval],
    } | report
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({key: value for key, value in report.items() if key != "top_pairs"}, indent=2))


if __name__ == "__main__":
    main()
