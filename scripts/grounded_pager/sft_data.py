"""The Grounded Pager SFT dataset: teacher traces as ``messages`` rows, mixed with general chat rows at a fixed
share, plus a meta file holding each row's provenance in the same order.
Run as ``python scripts/grounded_pager/sft_data.py --traces traces.jsonl --out train_sft.jsonl --meta_out meta.jsonl``."""

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import rows, task  # noqa: E402

TRACE_SOURCE = "teacher_trace"
TRACE_SPLIT = "train"


def trace_pair(trace: dict) -> rows.Pair:
    """The ``messages`` row of one teacher trace and its provenance; raises on a trace that is not a train trace."""
    where = f"trace {trace.get('id')!r}"
    rows.validate_messages(trace["prompt"], where)
    if trace["split"] != TRACE_SPLIT or trace["prompt"][0] != {"role": "system", "content": task.SYSTEM_PROMPT}:
        raise ValueError(f"{where}: expected a {TRACE_SPLIT!r} item opening with task.SYSTEM_PROMPT")
    if not trace["completion"].strip():
        raise ValueError(f"{where}: the completion is blank")
    messages = [*trace["prompt"], {"role": "assistant", "content": trace["completion"]}]
    return {"messages": messages}, {"source": TRACE_SOURCE, **rows.provenance(trace), "teacher": trace["teacher"]}


def general_pair(row: dict, source: str, row_index: int) -> rows.Pair:
    """The ``messages`` row of one general chat row; raises unless it ends with a non-blank assistant turn."""
    where = f"{source} row {row_index}"
    rows.validate_messages(row.get("messages"), where)
    last = row["messages"][-1]
    if last["role"] != "assistant" or not last["content"].strip():
        raise ValueError(f"{where}: the conversation ends without an assistant reply")
    return {"messages": row["messages"]}, rows.general_meta(source, row_index)


def _prompt_messages(row: dict) -> list[dict]:
    return row["messages"][:-1]


def build_sft_pairs(
    traces: list[dict],
    general: list[dict],
    general_source: str | None,
    general_share: float,
    max_prompt_chars: int,
    seed: int,
) -> tuple[list[rows.Pair], dict[str, int]]:
    """The shuffled SFT rows with their provenance, and the ``rows.mix_rows`` counts; raises on a repeated item."""
    if len({trace["id"] for trace in traces}) != len(traces):
        raise ValueError("the traces repeat an item id; teacher_traces.py writes one trace per item")
    return rows.mix_rows(
        [trace_pair(trace) for trace in traces],
        [general_pair(row, general_source, index) for index, row in enumerate(general)],
        _prompt_messages,
        general_share,
        max_prompt_chars,
        seed,
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the SFT rows from teacher traces and general chat rows.")
    parser.add_argument("--traces", type=Path, required=True, help="Output of teacher_traces.py.")
    rows.add_mix_arguments(parser)
    args = parser.parse_args(argv)
    rows.validate_mix_arguments(parser, args)
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    pairs, counts = build_sft_pairs(
        rows.read_jsonl(args.traces),
        rows.read_jsonl(args.general) if args.general else [],
        args.general_source,
        args.general_share,
        args.max_prompt_chars,
        args.seed,
    )
    rows.write_mix(pairs, counts, args.out, args.meta_out)


if __name__ == "__main__":
    main()
