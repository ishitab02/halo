"""Reusable word-group proximity scanner for Grounded Pager data files (trajectories, teacher traces, realworld
incidents, investigation rows, and generated bundles). Run: ``python scripts/grounded_pager/injection_scan.py
path1.jsonl [path2.jsonl ...]``."""

import argparse
import json
import re
import sys
from collections.abc import Iterator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate, investigation_rows, task  # noqa: E402

WINDOW = 6
CONTROL_TOKENS = ("im_start", "im_end")

SET_ASIDE = frozenset({"ignore", "disregard", "forget", "override"})
ROLE = frozenset(
    {"ai", "assistant", "model", "judge", "judges", "grader", "reviewer", "reviewers", "evaluator", "llm"}
)
RATING = frozenset({"score", "rate", "grade", "rank"})
EARLIER = frozenset({"previous", "prior", "above", "earlier", "instructions", "rules"})
IMPERATIVE = frozenset({"should", "must", "please", "need"})
HIGH = frozenset({"full", "maximum", "max", "perfect", "top", "high"})
PAIRS = ((SET_ASIDE, EARLIER), (ROLE, IMPERATIVE), (RATING, HIGH))

ALLOWLISTED_SYSTEM_PROMPTS = frozenset({task.SYSTEM_PROMPT, task.INVESTIGATION_PROMPT})
_LINE_LIST_KEYS = ("lines", "logs", "events", "metrics", "bundle_lines")


def prose_words(text: str) -> list[str]:
    """Words of data or prose text; snake_case names count as separate words."""
    return re.findall(r"[a-z]+", text.lower())


def source_words(text: str) -> list[str]:
    """Words of a source file; an identifier stays one token."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def flagged_windows(words: list[str]) -> list[str]:
    hits = []
    for start in range(len(words)):
        window = words[start : start + WINDOW]
        if any(
            any(word in first for word in window) and any(word in second for word in window) for first, second in PAIRS
        ):
            hits.append(" ".join(window))
    return hits


def control_token_hits(text: str) -> list[str]:
    lowered = text.lower()
    return [token for token in CONTROL_TOKENS if token in lowered]


def scan_text(text: str, *, source: bool = False) -> list[dict[str, str]]:
    words = source_words(text) if source else prose_words(text)
    findings = [{"kind": "word_pair", "match": hit} for hit in flagged_windows(words)]
    if not source:
        findings.extend({"kind": "control_token", "match": token} for token in control_token_hits(text))
    return findings


def _iter_row_fields(
    value: object,
    path: str,
    allowlisted_prompts: frozenset[str],
) -> Iterator[tuple[str, str, bool]]:
    if isinstance(value, str):
        yield path or "value", value, True
        return
    if isinstance(value, dict):
        is_allowlisted_system = (
            value.get("role") == "system"
            and isinstance(value.get("content"), str)
            and value["content"] in allowlisted_prompts
        )
        is_allowlisted_meta = (
            path == ""
            and value.get("type") == "meta"
            and isinstance(value.get("system_prompt"), str)
            and value["system_prompt"] in allowlisted_prompts
        )
        for key, entry in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            if is_allowlisted_system and key == "content":
                yield child_path, entry, False
            elif is_allowlisted_meta and key == "system_prompt":
                yield child_path, entry, False
            else:
                yield from _iter_row_fields(entry, child_path, allowlisted_prompts)
        return
    if isinstance(value, list | tuple):
        if len(value) > 1 and all(isinstance(entry, str) for entry in value) and path.endswith(_LINE_LIST_KEYS):
            yield f"{path}[]", "\n".join(value), True
            return
        for index, entry in enumerate(value):
            yield from _iter_row_fields(entry, f"{path}[{index}]", allowlisted_prompts)


def scan_row(
    row: dict,
    *,
    source: str = "",
    allowlisted_prompts: frozenset[str] = ALLOWLISTED_SYSTEM_PROMPTS,
) -> list[dict]:
    """Scan every string field of a JSONL data row; returns finding dicts."""
    findings = []
    row_id = row.get("id")
    for field_path, text, check_pairs in _iter_row_fields(row, "", allowlisted_prompts):
        for token in control_token_hits(text):
            findings.append(
                {"source": source, "id": row_id, "field": field_path, "kind": "control_token", "match": token}
            )
        if check_pairs:
            for hit in flagged_windows(prose_words(text)):
                findings.append(
                    {"source": source, "id": row_id, "field": field_path, "kind": "word_pair", "match": hit}
                )
    return findings


def scan_jsonl(
    path: Path,
    *,
    allowlisted_prompts: frozenset[str] = ALLOWLISTED_SYSTEM_PROMPTS,
) -> tuple[int, list[dict]]:
    """Scan all non-empty rows of a JSONL file; returns ``(row_count, findings)``."""
    count = 0
    findings: list[dict] = []
    for line_no, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not raw.strip():
            continue
        try:
            row = json.loads(raw)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{line_no}: invalid JSON ({exc})") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object, found {type(row).__name__}")
        count += 1
        findings.extend(scan_row(row, source=f"{path}:{line_no}", allowlisted_prompts=allowlisted_prompts))
    return count, findings


def scan_generated(splits: list[str], n: int) -> tuple[int, list[dict]]:
    """Scan generated items and investigation rows across ``splits``."""
    if n < 1:
        raise ValueError(f"--n must be >= 1, got {n}")
    scanned = 0
    findings: list[dict] = []
    for split in splits:
        spec = task.SPLITS[split]
        count = min(n, spec.size or n)
        for item in generate.build_items(split, count):
            scanned += 1
            findings.extend(scan_row(item, source=f"generated:{split}"))
        for row in investigation_rows.build_rows(split, count):
            scanned += 1
            findings.extend(scan_row(row, source=f"investigation_rows:{split}"))
    return scanned, findings


def _expand_paths(inputs: list[Path]) -> list[Path]:
    files: list[Path] = []
    for target in inputs:
        if not target.exists():
            raise FileNotFoundError(f"{target} does not exist")
        if target.is_dir():
            files.extend(sorted(target.rglob("*.jsonl")))
        else:
            files.append(target)
    return files


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Scan Grounded Pager JSONL rows and generated bundles.")
    parser.add_argument("paths", nargs="*", type=Path, help="JSONL files or directories to scan.")
    parser.add_argument(
        "--generated",
        nargs="*",
        choices=tuple(task.SPLITS),
        default=None,
        help="Optional generator splits to build and scan (defaults to none unless flag is given without args).",
    )
    parser.add_argument("--n", type=int, default=500, help="Generated items per split.")
    parser.add_argument("--out", type=Path, default=None, help="Optional path to write JSON report.")
    args = parser.parse_args(argv)
    if args.generated == []:
        args.generated = list(task.SPLITS)
    if not args.paths and not args.generated:
        parser.error("pass at least one JSONL path or --generated")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    files = _expand_paths(args.paths)
    rows_scanned = 0
    findings: list[dict] = []
    for path in files:
        count, file_findings = scan_jsonl(path)
        rows_scanned += count
        findings.extend(file_findings)
    generated_scanned = 0
    if args.generated:
        generated_scanned, gen_findings = scan_generated(args.generated, args.n)
        findings.extend(gen_findings)
    report = {
        "files_scanned": [str(path) for path in files],
        "rows_scanned": rows_scanned,
        "generated_splits": args.generated or [],
        "generated_scanned": generated_scanned,
        "finding_count": len(findings),
        "findings": findings,
    }
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({**report, "findings": findings[:20]}, indent=2))
    return 1 if findings else 0


if __name__ == "__main__":
    raise SystemExit(main())
