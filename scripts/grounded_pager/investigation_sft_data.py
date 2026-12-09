"""The Investigating Pager SFT dataset: kept teacher investigations mixed with general chat rows at a fixed share,
written as one file because Halo refuses to concatenate a tool-call ``messages`` column with a plain chat one. Rows
the injection scanner flags are dropped before the mix. Run as ``python scripts/grounded_pager/investigation_sft_data.py
--teacher sft-a.jsonl sft-b.jsonl --general chat.jsonl --general_source NAME --out mixed.jsonl --meta_out meta.jsonl``."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import (  # noqa: E402
    injection_scan,
    investigation_teacher,
    openrca_slice,
    rows,
    sft_data,
)

TEACHER_SOURCE = "teacher_investigation"
OPENRCA_SOURCE = "openrca_investigation"
OPENRCA_PROVENANCE_FIELDS = ("id", "split", "license", "window_start", "fault_family", "teacher")


def teacher_pair(row: dict) -> rows.Pair:
    """One kept investigation, unchanged, and its provenance; raises unless it is a row of a training split or an
    OpenRCA trace, carries the tool schema and ends with the final reply."""
    where = f"teacher row {row.get('id')!r}"
    rows.validate_messages(row.get("messages"), where)
    if row["split"] not in (*investigation_teacher.TEACHER_SPLITS, openrca_slice.OPENRCA_SPLIT):
        raise ValueError(
            f"{where}: expected an incident of {investigation_teacher.TEACHER_SPLITS}, found {row['split']!r}"
        )
    if not row.get(investigation_teacher.TOOLS_FIELD):
        raise ValueError(f"{where}: the {investigation_teacher.TOOLS_FIELD!r} column is missing or empty")
    last = row["messages"][-1]
    if last["role"] != "assistant" or not last["content"].strip():
        raise ValueError(f"{where}: the investigation ends without the teacher's reply")
    if row["split"] == openrca_slice.OPENRCA_SPLIT:
        provenance = {name: row[name] for name in OPENRCA_PROVENANCE_FIELDS}
        return row, {"source": OPENRCA_SOURCE, "origin": row["source"], **provenance}
    meta = {"source": TEACHER_SOURCE, **rows.provenance(row), "teacher": row["teacher"]}
    return row, {**meta, "sampling_seed": row["sampling_seed"]}


def general_pair(row: dict, source: str, row_index: int) -> rows.Pair:
    """One general chat row as ``id``, ``source`` and ``messages``; raises on a row with no id."""
    if "id" not in row:
        raise ValueError(f"{source} row {row_index}: the row carries no id")
    pair, meta = sft_data.general_pair(row, source, row_index)
    return {"id": row["id"], "source": source, **pair}, meta


def _prompt_messages(row: dict) -> list[dict]:
    return row["messages"][:-1]


def _unflagged(pairs: list[rows.Pair]) -> list[rows.Pair]:
    return [pair for pair in pairs if not injection_scan.scan_row(pair[0])]


def _incident_key(row: dict) -> tuple:
    # Teacher ids carry a sampling-seed suffix and scripted ids do not, so one incident is (split, seed).
    return (row["split"], row["seed"]) if "seed" in row else (row["split"], row["id"])


def _first_trace_per_incident(teacher_rows: list[dict]) -> list[dict]:
    seen: set[tuple] = set()
    kept = []
    for row in teacher_rows:
        key = _incident_key(row)
        if key not in seen:
            seen.add(key)
            kept.append(row)
    return kept


def build_mixed_pairs(
    teacher_rows: list[dict],
    general: list[dict],
    general_source: str | None,
    general_share: float,
    max_prompt_chars: int,
    seed: int,
    one_trace_per_incident: bool = False,
) -> tuple[list[rows.Pair], dict[str, int]]:
    """The shuffled SFT rows with their provenance, and the counts dropped by the scanner plus the ``rows.mix_rows``
    counts; raises on a repeated teacher row id. With ``one_trace_per_incident`` the first row of each incident, in
    input order, is kept and later rows of the same incident are dropped and counted."""
    if len({row["id"] for row in teacher_rows}) != len(teacher_rows):
        raise ValueError("the teacher rows repeat an id; pass each sft file once")
    deduplicated = _first_trace_per_incident(teacher_rows) if one_trace_per_incident else teacher_rows
    same_incident_dropped = len(teacher_rows) - len(deduplicated)
    teacher_pairs = [teacher_pair(row) for row in deduplicated]
    general_pairs = [general_pair(row, general_source, index) for index, row in enumerate(general)]
    teacher_kept, general_kept = _unflagged(teacher_pairs), _unflagged(general_pairs)
    pairs, counts = rows.mix_rows(teacher_kept, general_kept, _prompt_messages, general_share, max_prompt_chars, seed)
    flagged = {
        "task_rows_same_incident_dropped": same_incident_dropped,
        "task_rows_flagged": len(teacher_pairs) - len(teacher_kept),
        "general_rows_flagged": len(general_pairs) - len(general_kept),
    }
    return pairs, {**flagged, **counts}


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build the investigation SFT rows from teacher rows and general chat."
    )
    parser.add_argument("--teacher", type=Path, nargs="+", required=True, help="sft-*.jsonl files of the teacher run.")
    parser.add_argument(
        "--one_trace_per_incident",
        action="store_true",
        help="Keep one trace per incident, the first in --teacher order, instead of refusing a repeated incident.",
    )
    rows.add_mix_arguments(parser)
    args = parser.parse_args(argv)
    rows.validate_mix_arguments(parser, args)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pairs, counts = build_mixed_pairs(
        [row for path in args.teacher for row in rows.read_jsonl(path)],
        rows.read_jsonl(args.general) if args.general else [],
        args.general_source,
        args.general_share,
        args.max_prompt_chars,
        args.seed,
        args.one_trace_per_incident,
    )
    rows.write_mix(pairs, counts, args.out, args.meta_out)


if __name__ == "__main__":
    main()
