"""Contamination check between training rows and eval items: exact duplicates by SHA-256 of the normalized bundle, near
duplicates by MinHash over 5-token shingles with LSH. Supports single-turn bundles, investigation rows and multi-turn
investigation trajectories."""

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

from scripts.grounded_pager import generate, scoring, task  # noqa: E402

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
_BUDGET_LINE = re.compile(r"(?:^|\n)TOOL CALLS ALLOWED: \d+\s*$")
_CALLS_LEFT = re.compile(r"(?:^|\n)\(tool calls left: \d+\)\s*$")
_GP_ID = re.compile(r"^gp-([^-]+)-(\d+)$")


def normalize_bundle(text: str) -> str:
    return " ".join(text.lower().split())


def _content_text(content: object) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part["text"]
            for part in content
            if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
        )
    return ""


def _clean_turn(text: str) -> str:
    cleaned = _BUDGET_LINE.sub("", text)
    return _CALLS_LEFT.sub("", cleaned).strip()


def _seed_in_split(split: str, seed: int) -> bool:
    spec = task.SPLITS.get(split)
    if spec is None:
        return False
    stop = None if spec.size is None else spec.first_seed + spec.size
    return seed >= spec.first_seed and (stop is None or seed < stop)


def _resolve_incident_ref(row: dict) -> tuple[str, int] | None:
    """Resolve ``(split, seed)`` from explicit fields (fail loud on out-of-range) or a valid ``gp-<split>-<seed>`` id."""
    split, seed = row.get("split"), row.get("seed")
    if split in task.SPLITS and isinstance(seed, int) and not isinstance(seed, bool):
        return str(split), seed
    row_id = row.get("id")
    if isinstance(row_id, str) and (match := _GP_ID.fullmatch(row_id)):
        parsed_split, parsed_seed = match.group(1), int(match.group(2))
        if _seed_in_split(parsed_split, parsed_seed):
            return parsed_split, parsed_seed
    return None


def _is_trajectory(row: dict) -> bool:
    messages = row.get("messages")
    if row.get("type") == "episode" or "tool_replies" in row:
        return True
    if not isinstance(messages, list):
        return False
    if "prompt" in row:
        return True
    return any(isinstance(m, dict) and (m.get("role") == "tool" or bool(m.get("tool_calls"))) for m in messages)


def _extract_trajectory_text(row: dict) -> str:
    parts: list[str] = []

    def add(text: str) -> None:
        cleaned = _clean_turn(text)
        if cleaned and cleaned not in parts:
            parts.append(cleaned)

    prompt = row.get("prompt")
    if isinstance(prompt, str):
        add(prompt)
    elif isinstance(prompt, list) and prompt:
        add(scoring.user_turn(prompt))
    messages = row.get("messages")
    if isinstance(messages, list):
        for message in messages:
            if isinstance(message, dict) and message.get("role") in ("user", "tool"):
                add(_content_text(message.get("content")))
    tool_replies = row.get("tool_replies")
    if isinstance(tool_replies, list):
        for reply in tool_replies:
            if isinstance(reply, dict):
                add(_content_text(reply.get("content")))
            elif isinstance(reply, str):
                add(reply)
    return "\n".join(parts)


def row_bundle(row: dict) -> str:
    """The normalized incident bundle of a single-turn item, SFT row, investigation row or investigation trajectory."""
    if "rendered_bundle" in row and row["rendered_bundle"] is not None:
        rendered = row["rendered_bundle"]
        if not isinstance(rendered, str) or not (bundle := normalize_bundle(rendered)):
            raise ValueError(f"row_bundle: row {row.get('id')!r} has an invalid 'rendered_bundle'")
        return bundle

    if _is_trajectory(row):
        text = _extract_trajectory_text(row)
        if bundle := normalize_bundle(text):
            return bundle
        if (ref := _resolve_incident_ref(row)) is not None:
            return normalize_bundle(generate.build_incident(*ref).bundle.text)
        raise ValueError(f"row_bundle: trajectory row {row.get('id')!r} holds no user or tool content")

    if isinstance(row.get("prompt"), str):
        if (ref := _resolve_incident_ref(row)) is not None:
            return normalize_bundle(generate.build_incident(*ref).bundle.text)
        if bundle := normalize_bundle(row["prompt"]):
            return bundle
        raise ValueError(f"row_bundle: row {row.get('id')!r} has an empty prompt")

    if "prompt" in row:
        messages = row["prompt"]
    elif "messages" in row:
        messages = row["messages"]
    else:
        raise ValueError(f"row_bundle: row {row.get('id')!r} has neither 'rendered_bundle', 'prompt', nor 'messages'")
    bundle = normalize_bundle(scoring.user_turn(messages))
    if not bundle:
        raise ValueError(f"row_bundle: row {row.get('id')!r} has an empty user turn")
    if (
        "split" in row
        and "seed" in row
        and not task.LINE_ID_PATTERN.search(bundle)
        and bundle.startswith("incident: alert ")
        and "services:" in bundle
        and (ref := _resolve_incident_ref(row)) is not None
    ):
        return normalize_bundle(generate.build_incident(*ref).bundle.text)
    return bundle


def _row_variants(row: dict) -> list[str]:
    """Primary bundle plus the deterministically rebuilt incident when a trajectory identifies a split and seed."""
    primary = row_bundle(row)
    variants = [primary]
    if _is_trajectory(row) and row.get("rendered_bundle") is None and (ref := _resolve_incident_ref(row)) is not None:
        rebuilt = normalize_bundle(generate.build_incident(*ref).bundle.text)
        if rebuilt != primary:
            variants.append(rebuilt)
    return variants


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
    train_indices_by_digest: dict[str, list[int]] = defaultdict(list)
    buckets: dict[tuple[int, ...], set[int]] = defaultdict(set)
    train_signatures: list[list[tuple[int, ...]]] = []
    for index, row in enumerate(train_rows):
        variants = _row_variants(row)
        row_sigs = []
        for bundle in variants:
            digest = bundle_digest(bundle)
            if index not in train_indices_by_digest[digest]:
                train_indices_by_digest[digest].append(index)
            signature = minhash_signature(bundle)
            row_sigs.append(signature)
            for key in _band_keys(signature):
                buckets[key].add(index)
        train_signatures.append(row_sigs)

    exact_pairs = []
    near_pairs = []
    pairs_above_threshold = 0
    without_candidate = 0
    histogram = [0] * HISTOGRAM_BINS
    for row in eval_rows:
        variants = _row_variants(row)
        matched_train_indices: list[int] = []
        eval_sigs: list[tuple[int, ...]] = []
        candidates: set[int] = set()
        for bundle in variants:
            for train_index in train_indices_by_digest.get(bundle_digest(bundle), ()):
                if train_index not in matched_train_indices:
                    matched_train_indices.append(train_index)
            signature = minhash_signature(bundle)
            eval_sigs.append(signature)
            for key in _band_keys(signature):
                candidates.update(buckets.get(key, ()))
        exact_pairs.extend({"train_id": train_rows[idx]["id"], "eval_id": row["id"]} for idx in matched_train_indices)
        closest = 0.0
        for index in sorted(candidates):
            similarity = max(
                estimate_jaccard(train_sig, eval_sig)
                for train_sig in train_signatures[index]
                for eval_sig in eval_sigs
            )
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
    """Every JSONL row of ``paths``, skipping trajectory ``meta`` headers; assigns ``<file name>:<line number>``."""
    rows = []
    for path in paths:
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            if line.strip():
                row = json.loads(line)
                if row.get("type") == "meta":
                    continue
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
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in report.items() if key != "top_pairs"}, indent=2))


if __name__ == "__main__":
    main()
