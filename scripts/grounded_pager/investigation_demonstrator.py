"""A scripted investigator that writes demonstrations for incidents the teacher does not solve. It reads only tool
replies: it follows the dependency a service's errors name, and at a service that blames nobody and shows no fault of
its own it asks who else calls that service. Kept traces pass the same check as teacher traces.
Run: ``python scripts/grounded_pager/investigation_demonstrator.py --split train_shared --n 2000 --out DIR``."""

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Generator
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import (  # noqa: E402
    investigation,
    investigation_baselines,
    investigation_eval_local,
    investigation_teacher,
    task,
)
from scripts.grounded_pager.investigation_baselines import ParsedEvent, ParsedLog, ParsedMetric  # noqa: E402

DEMONSTRATOR_LABEL = "script: investigation_demonstrator"
ERROR_WEIGHT = 2
WHY_TEMPLATES = (
    "On {service}, {facts}.",
    "{service} is where the fault sits: {facts}.",
    "The cited lines are {service}'s own: {facts}.",
)


def _blamed_service(logs: list[ParsedLog], services: tuple[str, ...], visited: set[str]) -> str | None:
    """The unvisited service that the warning and error lines name most, errors counting double."""
    votes: Counter[str] = Counter()
    for log in logs:
        if log.level == "INFO":
            continue
        for service in services:
            if service not in visited and investigation_baselines.mentions_service(log.body, service):
                votes[service] += ERROR_WEIGHT if log.level == "ERROR" else 1
    return votes.most_common(1)[0][0] if votes else None


def _fact(record: ParsedLog | ParsedMetric | ParsedEvent) -> str:
    if isinstance(record, ParsedLog):
        return f"its log line {record.line_id} reads: {record.body}"
    if isinstance(record, ParsedMetric):
        return f"{record.name} went from {record.before:g} to {record.after:g} {record.unit}".rstrip()
    return f"event {record.line_id} records: {record.text}"


def investigate(opening_text: str, rng: random.Random, call_budget: int) -> Generator[tuple[str, str], str, str]:
    """One investigation as a coroutine: yields ``(query, service)``, is sent the tool's reply, and returns the final
    reply. ``rng`` orders the two evidence queries and picks the wording of the last line."""
    opening = investigation_baselines.parse_opening(opening_text)
    logs_of: dict[str, list[ParsedLog]] = {}
    metrics_of: dict[str, list[ParsedMetric]] = {}

    def has_own_fault(service: str) -> bool:
        return bool(investigation_baselines.infer_fault_from_records(logs_of[service], metrics_of.get(service, []), [])[1])

    current, root, left = opening.alert_service, None, call_budget
    while left and root is None:
        logs_of[current] = investigation_baselines.parse_logs((yield "read_logs", current))
        left -= 1
        blamed = _blamed_service(logs_of[current], opening.services, set(logs_of))
        if blamed is not None:
            current = blamed
        elif has_own_fault(current):
            root = current
        else:
            if left and not any(log.level != "INFO" for log in logs_of[current]):
                metrics_of[current] = investigation_baselines.parse_metrics((yield "read_metrics", current))
                left -= 1
                if has_own_fault(current):
                    root = current
                    break
            break
    if root is None and left:
        callers = investigation_baselines.parse_dependencies((yield "list_dependencies", current)).callers
        left -= 1
        for caller in callers:
            if caller in logs_of or not left:
                continue
            logs_of[caller] = investigation_baselines.parse_logs((yield "read_logs", caller))
            left -= 1
            if has_own_fault(caller):
                root = caller
                break
            if left and not any(log.level != "INFO" for log in logs_of[caller]):
                metrics_of[caller] = investigation_baselines.parse_metrics((yield "read_metrics", caller))
                left -= 1
                if has_own_fault(caller):
                    root = caller
                    break
    if root is None:
        cited = [log.line_id for log in logs_of[current] if log.level != "INFO"]
        why = f"{current} is the last service reached."
        return investigation_baselines.format_reply(
            current, investigation_baselines.DEFAULT_MOST_COMMON_FAULT, cited, why
        )

    metrics: list[ParsedMetric] = list(metrics_of.get(root, ()))
    events: list[ParsedEvent] = []
    followups = ("read_events",) if root in metrics_of else rng.sample(("read_events", "read_metrics"), 2)
    for query in followups:
        if not left:
            break
        reply = yield query, root
        left -= 1
        if query == "read_events":
            events = investigation_baselines.parse_events(reply)
        else:
            metrics = investigation_baselines.parse_metrics(reply)
    fault, cited = investigation_baselines.infer_fault_from_records(logs_of[root], metrics, events)
    by_id = {record.line_id: record for record in (*logs_of[root], *metrics, *events)}
    chosen = []
    for kind in (ParsedLog, ParsedMetric, ParsedEvent):
        chosen += [line_id for line_id in cited if isinstance(by_id[line_id], kind)][:1]
    facts = "; ".join(_fact(by_id[line_id]) for line_id in chosen)
    why = rng.choice(WHY_TEMPLATES).format(service=root, facts=facts)
    return investigation_baselines.format_reply(
        root, fault or investigation_baselines.DEFAULT_MOST_COMMON_FAULT, chosen, why
    )


def respond(conversation: list[dict], tools: list[dict], seed: int, turn: int) -> str:
    """The next assistant turn for ``conversation``: the policy is replayed over the tool replies so far."""
    del tools, turn
    opening = next(message["content"] for message in conversation if message["role"] == "user")
    policy = investigate(opening, random.Random(f"{seed}:{opening}"), investigation_eval_local.DEFAULT_CALL_BUDGET)
    try:
        step = next(policy)
        for message in conversation:
            if message["role"] == "tool":
                step = policy.send(message["content"])
    except StopIteration as finished:
        return finished.value
    query, service = step
    call = {"name": query, "arguments": {investigation.SERVICE_PARAMETER: service}}
    return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"


def demonstrate(split: str, first_seed: int, n: int, sampling_seed: int = 0) -> tuple[list[dict], int]:
    """The SFT rows of the investigations that end grounded and correct, and the number attempted."""
    records = investigation_teacher.build_records(split, first_seed, n)
    backend = investigation_eval_local.MockAgentBackend("scripted", respond)
    episodes = investigation_eval_local.run_split_seed(backend, records, split=split, seed=sampling_seed)
    tools = investigation_eval_local.investigation_tools_schema()
    kept = [episode for episode in episodes if investigation_teacher.is_clean_success(episode)]
    return [investigation_teacher.sft_row(episode, tools, DEMONSTRATOR_LABEL) for episode in kept], len(episodes)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=investigation_teacher.TEACHER_SPLITS, required=True)
    parser.add_argument("--n", type=int, required=True, help="Incidents to attempt.")
    parser.add_argument("--first_seed", type=int, help="First incident seed (default: the split's first seed).")
    parser.add_argument("--out", type=Path, required=True, help="Output directory outside the repository.")
    args = parser.parse_args()
    if args.out.resolve().is_relative_to(REPO_ROOT):
        parser.error("--out must be outside the repository")
    first_seed = task.SPLITS[args.split].first_seed if args.first_seed is None else args.first_seed
    rows, attempted = demonstrate(args.split, first_seed, args.n)
    args.out.mkdir(parents=True, exist_ok=True)
    out = args.out / f"sft-demonstrator-{args.split}-seed{first_seed}-n{args.n}.jsonl"
    out.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    print(json.dumps({"attempted": attempted, "kept": len(rows), "keep_rate": round(len(rows) / attempted, 4)}))


if __name__ == "__main__":
    main()
