"""Supervised SFT rows from OpenRCA incidents of the training days. The steps are scripted: read the metrics of every
service the opening's overview names, in its order. The final reply is the record's own root component and reason,
with that component's largest metric moves as evidence; an incident whose root the overview does not name is left out.
Run: ``python scripts/grounded_pager/openrca_traces.py --rows train_rows.jsonl --out DIR``."""

import argparse
import json
import random
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import (  # noqa: E402
    investigation,
    investigation_baselines,
    investigation_eval_local,
    investigation_teacher,
    openrca_slice,
    rows,
    task,
)

TRACE_LABEL = "script: openrca_traces"
WHY_TEMPLATES = (
    "Of the services checked, {service} shows the largest metric moves in the window: {facts}.",
    "{service} is where the metrics moved furthest: {facts}.",
    "The cited lines are {service}'s own metrics: {facts}.",
)
# Ordered most-specific first; first matching rule supplies the KPI substrings preferred as evidence.
CAUSE_METRIC_HINTS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("oom", "heap", "memory"), ("heap", "jvmmemory", "mem", "gc")),
    (("jvm_cpu",), ("jvm_cpuload", "jvm_thread", "cpuload", "cpuutil", "cpu")),
    (("cpu",), ("cpucpuutil", "cpuusertime", "singlecpuutil", "cpuload", "cpu")),
    (("disk_space", "space"), ("filesystem", "fsused", "fsavail", "fsinode", "fs")),
    (("disk", "i_o", "io"), ("dskread", "dskrtps", "dskwrite", "dsk", "cpuwio", "disk", "io")),
    (("network", "packet", "latency", "delay", "loss"), ("net", "tcp", "packet", "bandwidth", "mrt", "rr", "sr")),
    (("db", "conn"), ("mysql", "conn", "thread", "lock", "innodb", "session", "tnsping")),
)


def _overview_services(row: dict) -> list[str]:
    return [entry.split(" ", 1)[0] for entry in row["overview"]]


def _cause_aligned_lines(lines: list[dict], fault: str) -> list[dict]:
    """Prefer root metric lines whose KPI name matches the training record's cause domain, then pad with top movers."""
    lower = fault.lower()
    hints: tuple[str, ...] = ()
    for keys, tokens in CAUSE_METRIC_HINTS:
        if any(k in lower for k in keys):
            hints = tokens
            break
    if not hints:
        return lines[: task.MAX_EVIDENCE_IDS]
    matched = [line for line in lines if any(hint in line["text"].lower() for hint in hints)]
    others = [line for line in lines if line not in matched]
    return (matched + others)[: task.MAX_EVIDENCE_IDS]


def _final_reply(row: dict, rng: random.Random) -> str:
    root = row["root_service"]
    metric_lines = [line for line in row["lines"] if line["service"] == root and line["section"] == "METRICS"]
    cited = _cause_aligned_lines(metric_lines, row["fault_family"])
    facts = "; ".join(line["text"].split(" ", 2)[2] for line in cited)
    why = rng.choice(WHY_TEMPLATES).format(service=root, facts=facts)
    return investigation_baselines.format_reply(root, row["fault_family"], [line["line_id"] for line in cited], why)


def build_trace(row: dict) -> dict | None:
    """The SFT row of one incident, or ``None`` when its overview does not name the root or the root has no metric
    line to cite. Raises if the scripted investigation does not end with the record's answer."""
    services = _overview_services(row)
    if row["root_service"] not in services or len(services) > investigation_eval_local.DEFAULT_CALL_BUDGET:
        return None
    if not any(line["service"] == row["root_service"] and line["section"] == "METRICS" for line in row["lines"]):
        return None
    rng = random.Random(row["id"])

    def respond(conversation: list[dict], tools: list[dict], seed: int, turn: int) -> str:
        del tools, seed, turn
        read = sum(message["role"] == "tool" for message in conversation)
        if read == len(services):
            return _final_reply(row, rng)
        call = {"name": "read_metrics", "arguments": {investigation.SERVICE_PARAMETER: services[read]}}
        return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"

    record = {**row, "_view": openrca_slice.OpenRCAIncident.from_row(row)}
    (episode,) = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", respond),
        [record],
        split=openrca_slice.OPENRCA_SPLIT,
        seed=0,
    )
    scores = episode["info"][investigation.SCORES_KEY]
    if not (episode["info"]["completed"] and scores["exact_acc"] == scores["format_ok"] == 1.0):
        raise ValueError(f"scripted investigation of {row['id']} did not end with its answer: {scores}")
    if scores["cited_unseen"]:
        raise ValueError(f"scripted investigation of {row['id']} cites a line it did not read")
    messages = [
        {key: message[key] for key in ("role", "content", "tool_calls", "tool_call_id", "name") if key in message}
        for message in episode["messages"]
    ]
    return {
        "id": row["id"],
        "split": row["split"],
        "source": row["source"],
        "license": row["license"],
        "window_start": row["window_start"],
        "fault_family": row["fault_family"],
        "answer": row["answer"],
        "teacher": TRACE_LABEL,
        "messages": messages,
        investigation_teacher.TOOLS_FIELD: investigation_eval_local.investigation_tools_schema(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", type=Path, required=True, help="Rows file written by openrca_slice.py.")
    parser.add_argument("--out", type=Path, required=True, help="Output directory outside the repository.")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(REPO_ROOT):
        parser.error("--out must be outside the repository")
    incidents = rows.read_jsonl(args.rows)
    traces = [trace for trace in map(build_trace, incidents) if trace is not None]
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"sft-openrca-{args.rows.stem}.jsonl"
    out.write_text("".join(json.dumps(trace) + "\n" for trace in traces), encoding="utf-8")
    print(json.dumps({"incidents": len(incidents), "traces": len(traces)}))


if __name__ == "__main__":
    main()
