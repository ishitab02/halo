"""Standalone rerunnable Grounded Pager investigation eval: multi-turn tool-calling loop over
``Investigation`` (``call_budget=8``, ``max_turns=12``), pure-Python mock backend for CPU tests, and batched
in-process ``transformers`` inference for single-GPU runs. Run: ``python
scripts/grounded_pager/investigation_eval_local.py --model Qwen/Qwen3-4B-Instruct-2507 --out /tmp/gp-out``."""

import argparse
import ast
import contextlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Any, Protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import eval as pager_eval  # noqa: E402
from scripts.grounded_pager import (  # noqa: E402
    generate,
    investigation,
    investigation_report,
    openrca_slice,
    scoring,
    task,
)
from scripts.grounded_pager.render import (  # noqa: E402
    EVENTS,
    LOGS,
    METRICS,
    Bundle,
    EventRecord,
    LogRecord,
    MetricRecord,
    NumberedLine,
)
from scripts.grounded_pager.topology import Topology  # noqa: E402

DEFAULT_CALL_BUDGET = 8
DEFAULT_MAX_TURNS = 12
DEFAULT_MAX_TOOL_CALLS_PER_TURN = 5
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_BATCH_SIZE = 32
INVESTIGATION_SAMPLING = pager_eval.Sampling(
    temperature=0.7,
    top_p=0.8,
    top_k=20,
    max_new_tokens=DEFAULT_MAX_NEW_TOKENS,
)
VALID_TOOL_NAMES = frozenset(query.name for query in investigation.QUERIES)
REQUEST_ATTEMPTS = 5
RETRY_STATUS_CODES = frozenset({429, 500, 502, 503, 504})
RETRY_BACKOFF_SECONDS = 2.0

# Matches Halo's NativeToolUseEnvironment / TurnRecoveryMixin recovery messages.
LENGTH_CUTOFF_NUDGE = (
    "Your previous turn was cut off before you made a tool call, so nothing was recorded. Make "
    "your tool call now with the best solution you have."
)
LENGTH_CUTOFF_IN_CALL_NUDGE = (
    "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
    "nothing was recorded. Make the call again, keeping your reasoning out of its arguments."
)
LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING = (
    "Your previous turn reached its length limit while writing a tool call, so the call was not run and "
    "nothing was recorded. Make the call again, keeping your working out of its arguments."
)
EMPTY_TURN_NUDGE = (
    "Your previous turn ended without a tool call or an answer (a call written inside your reasoning "
    "is not run), so nothing was recorded. Make your tool call now, or give your final answer, with the "
    "best solution you have."
)
EMPTY_TURN_NUDGE_NO_REASONING = (
    "Your previous turn ended without a tool call or an answer, so nothing was recorded. Make your tool call "
    "now, or give your final answer, with the best solution you have."
)

# Sized so one model's run, three seeds, fits 30 minutes at the measured rate below: base, trained and fresh-item runs
# together fit the 2-hour eval. heldout 200 is the whole heldout split.
DEFAULT_ITEM_COUNTS = {**pager_eval.DEFAULT_ITEM_COUNTS, "test": 100, "heldout": 200}

# The slowest rate measured for a fine-tuned Qwen3-4B (bf16, sdpa, batch 32) on one H100; a fine-tune makes more tool
# calls per episode than the base. The H200 figure is that rate scaled by 0.7 and is not measured.
H100_EPISODE_SECONDS_AT_BS32 = 1.25
H200_EPISODE_SECONDS_AT_BS32 = 0.88
COLD_MODEL_LOAD_SECONDS = 90.0
JUDGE_BUDGET_SECONDS = 1800.0

_TOOL_CALL_BLOCK = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_SERVICE_MAP_HEADER = "SERVICE MAP:"
_EVENTS_HEADER = f"{EVENTS}:"
_METRICS_HEADER_PREFIX = f"{METRICS}"
_LOGS_HEADER = f"{LOGS}:"
_EVENT_PREFIX = re.compile(r"^(L\d{3})\s+\S+\s+(.*)$")
_METRIC_PREFIX = re.compile(r"^(L\d{3})\s+(\S+)\s+.*$")
_LOG_PREFIX = re.compile(r"^(L\d{3})\s+\S+\s+(\S+)\s+.*$")
_LITERAL_ERRORS = (SyntaxError, ValueError, TypeError, MemoryError, RecursionError)


@dataclass(frozen=True)
class TurnOutput:
    """One model turn decoded from raw generation text into visible content, thinking, and Hermes tool calls."""

    raw_text: str
    content: str
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    cut_tool_calls: list[dict[str, Any]] | None = None
    thinking: str | None = None
    finish_reason: str = "stop"
    completion_tokens: int = 0
    prompt_tokens: int = 0


class AgentBackend(Protocol):
    def begin_seed(self, seed: int) -> None: ...

    def generate_turns(
        self,
        conversations: list[list[dict[str, Any]]],
        tools: list[dict[str, Any]],
        seed: int,
        turn: int,
    ) -> list[TurnOutput]: ...


def investigation_tools_schema() -> list[dict[str, Any]]:
    """OpenAI-format tool definitions matching ``InvestigationEnvironment.get_tools_schema()``."""
    return [
        {
            "type": "function",
            "function": {
                "name": query.name,
                "description": query.description,
                "parameters": {
                    "type": "object",
                    "properties": {
                        investigation.SERVICE_PARAMETER: {
                            "type": "string",
                            "description": investigation.SERVICE_DESCRIPTION,
                        }
                    },
                    "required": [investigation.SERVICE_PARAMETER],
                },
            },
        }
        for query in investigation.QUERIES
    ]


def build_investigation_system_prompt(*, omit_heldout_fault_names: bool = False) -> str:
    """``task.INVESTIGATION_PROMPT``, optionally stripped of held-out fault names (checklist item 37)."""
    if not omit_heldout_fault_names:
        return task.INVESTIGATION_PROMPT
    full_list = ", ".join(task.FAULTS)
    train_list = ", ".join(task.TRAIN_FAULTS)
    if full_list not in task.INVESTIGATION_PROMPT:
        raise ValueError("task.INVESTIGATION_PROMPT no longer lists task.FAULTS as expected")
    prompt = task.INVESTIGATION_PROMPT.replace(full_list, train_list, 1)
    for fault in task.HELDOUT_FAULTS:
        if fault in prompt:
            raise ValueError(f"held-out fault name {fault!r} survived omission in system prompt")
    return prompt


def _split_thinking(raw_text: str, *, prompt_opened_think: bool) -> tuple[str | None, str]:
    """Separate optional ``<think>...</think>`` reasoning from the visible turn body."""
    if prompt_opened_think:
        if "</think>" in raw_text:
            thinking, _, body = raw_text.partition("</think>")
            return thinking.strip(), body
        return raw_text.strip(), ""
    stripped = raw_text.lstrip()
    if stripped.startswith("<think>"):
        after_open = stripped[len("<think>") :]
        if "</think>" in after_open:
            thinking, _, body = after_open.partition("</think>")
            return thinking.strip(), body
        return after_open.strip(), ""
    return None, raw_text


def _encode_tool_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        return arguments
    return json.dumps(arguments, ensure_ascii=False)


def parse_hermes_turn(
    raw_text: str,
    *,
    finish_reason: str = "stop",
    prompt_opened_think: bool = False,
    completion_tokens: int = 0,
    turn: int = 0,
) -> TurnOutput:
    """Parse a Hermes / Qwen3 assistant turn into ``TurnOutput``.

    A length-cut turn never executes tool calls; malformed JSON inside ``<tool_call>`` stays unparsed in
    ``content`` so the episode closes as unparsed rather than executing garbage.
    """
    thinking, body = _split_thinking(raw_text, prompt_opened_think=prompt_opened_think)
    parsed_calls: list[dict[str, Any]] = []
    consumed_spans: list[tuple[int, int]] = []

    for index, match in enumerate(_TOOL_CALL_BLOCK.finditer(body)):
        inner = match.group(1).strip()
        try:
            payload = json.loads(inner)
        except json.JSONDecodeError:
            continue
        if not isinstance(payload, dict) or not isinstance(payload.get("name"), str):
            continue
        args = payload.get("arguments", {})
        parsed_calls.append(
            {
                "id": f"call_{turn}_{index}",
                "type": "function",
                "function": {"name": payload["name"], "arguments": _encode_tool_arguments(args)},
            }
        )
        consumed_spans.append(match.span())

    if finish_reason == "length":
        has_partial = "<tool_call>" in body
        cut_calls = parsed_calls if parsed_calls else None
        if cut_calls is None and has_partial:
            cut_calls = [{"id": f"call_{turn}_0", "type": "function", "function": {"name": "", "arguments": ""}}]
        return TurnOutput(
            raw_text=raw_text,
            content=body.strip(),
            tool_calls=[],
            cut_tool_calls=cut_calls,
            thinking=thinking,
            finish_reason=finish_reason,
            completion_tokens=completion_tokens,
        )

    if consumed_spans:
        chunks = []
        cursor = 0
        for start, end in consumed_spans:
            chunks.append(body[cursor:start])
            cursor = end
        chunks.append(body[cursor:])
        visible = "".join(chunks).strip()
    else:
        visible = body.strip()

    return TurnOutput(
        raw_text=raw_text,
        content=visible,
        tool_calls=parsed_calls,
        cut_tool_calls=None,
        thinking=thinking,
        finish_reason=finish_reason,
        completion_tokens=completion_tokens,
    )


def _match_service_in_text(text: str, services: Sequence[str]) -> str:
    """Best-matching service name mentioned in an event line, preferring longest exact identifier match."""
    ordered = sorted(set(services), key=len, reverse=True)
    best_pos = len(text) + 1
    best_service = ""
    for service in ordered:
        pattern = re.compile(rf"(?<![a-z0-9_]){re.escape(service)}(?:_tls)?(?![a-z0-9_])")
        match = pattern.search(text)
        if match and match.start() < best_pos:
            best_pos = match.start()
            best_service = service
    return best_service


def _parse_bundle_into_investigation(item: dict) -> investigation.Investigation:
    """Rebuild an ``Investigation`` view from an item's structured fields or rendered Grounded Pager bundle."""
    bundle_text = scoring.user_turn(item["prompt"])
    lines = bundle_text.splitlines()
    edges: list[tuple[str, str]] = []
    services_seen: list[str] = []

    def add_service(name: str) -> None:
        if name and name not in services_seen:
            services_seen.append(name)

    if isinstance(item.get("topology"), dict):
        topo = item["topology"]
        for svc in topo.get("services") or topo.get("kinds") or ():
            add_service(str(svc))
        for pair in topo.get("edges") or ():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                caller, callee = str(pair[0]), str(pair[1])
                add_service(caller)
                add_service(callee)
                if (caller, callee) not in edges:
                    edges.append((caller, callee))

    section = ""
    event_rows: list[tuple[str, str]] = []
    metric_rows: list[tuple[str, str, str]] = []
    log_rows: list[tuple[str, str, str]] = []
    explicit_line_services = item.get("line_services") if isinstance(item.get("line_services"), dict) else {}

    for raw_line in lines:
        if raw_line == _SERVICE_MAP_HEADER:
            section = _SERVICE_MAP_HEADER
            continue
        if raw_line == _EVENTS_HEADER:
            section = EVENTS
            continue
        if raw_line.startswith(_METRICS_HEADER_PREFIX) and raw_line.endswith(":"):
            section = METRICS
            continue
        if raw_line == _LOGS_HEADER:
            section = LOGS
            continue

        if section == _SERVICE_MAP_HEADER and " -> " in raw_line:
            caller, callees_part = raw_line.split(" -> ", 1)
            caller = caller.strip()
            add_service(caller)
            for callee in (part.strip() for part in callees_part.split(",") if part.strip()):
                add_service(callee)
                if (caller, callee) not in edges:
                    edges.append((caller, callee))
        elif section == EVENTS:
            if match := _EVENT_PREFIX.match(raw_line):
                event_rows.append((match.group(1), raw_line))
        elif section == METRICS:
            if match := _METRIC_PREFIX.match(raw_line):
                svc = explicit_line_services.get(match.group(1), match.group(2).rstrip(":"))
                add_service(svc)
                metric_rows.append((match.group(1), svc, raw_line))
        elif section == LOGS and (match := _LOG_PREFIX.match(raw_line)):
            svc = explicit_line_services.get(match.group(1), match.group(2).rstrip(":"))
            add_service(svc)
            log_rows.append((match.group(1), svc, raw_line))

    if "answer" in item and "|" in str(item["answer"]):
        add_service(str(item["answer"]).split("|", 1)[0])

    numbered: list[NumberedLine] = []
    for line_id, raw_line in event_rows:
        svc = explicit_line_services.get(line_id) or _match_service_in_text(raw_line, services_seen)
        numbered.append(NumberedLine(line_id, EVENTS, raw_line, EventRecord(0, svc, raw_line)))
    for line_id, svc, raw_line in metric_rows:
        numbered.append(NumberedLine(line_id, METRICS, raw_line, MetricRecord(svc, "", "", "", "")))
    for line_id, svc, raw_line in log_rows:
        numbered.append(NumberedLine(line_id, LOGS, raw_line, LogRecord(0, svc, "", raw_line, "")))

    kinds = dict.fromkeys(services_seen, "service")
    if isinstance(item.get("topology"), dict) and isinstance(item["topology"].get("kinds"), dict):
        for svc, kind in item["topology"]["kinds"].items():
            kinds[str(svc)] = str(kind)
    return investigation.Investigation(
        Topology(kinds=kinds, edges=tuple(edges), consumer=None), Bundle(bundle_text, tuple(numbered))
    )


def open_investigation_from_record(record: dict) -> tuple[dict, investigation.Investigation]:
    """Return ``(item, Investigation)`` from either a ``generate.Incident`` record or a plain item dict."""
    if "_incident" in record:
        incident = record["_incident"]
        return incident.item, investigation.open_investigation(incident)
    if "_view" in record:
        return {key: value for key, value in record.items() if key != "_view"}, record["_view"]
    return record, _parse_bundle_into_investigation(record)


def load_openrca_records(path: Path) -> tuple[list[dict], dict[str, Any]]:
    """The eval records of an ``openrca_slice.py`` rows file, each carrying its incident as the tool surface."""
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if not rows:
        raise ValueError(f"{path} holds no OpenRCA rows; build them with openrca_slice.py")
    records = [{**row, "_view": openrca_slice.OpenRCAIncident.from_row(row)} for row in rows]
    return records, {"source": openrca_slice.OPENRCA_REPO, "rows_file": path.name, "n": len(records)}


def build_split_records(split: str, n: int | None, item_seed_offset: int) -> tuple[list[dict], dict[str, Any]]:
    """Build evaluation records for ``split``.

    For ``heldout`` with ``item_seed_offset == 0`` and ``n > 200``, stitches ``heldout`` (200 items) with
    ``fresh_heldout`` for the remaining ``n - 200`` items without modifying ``task.py`` (item 27).
    """
    if split == pager_eval.REALWORLD_SPLIT:
        items = pager_eval.load_realworld_items()
        records = []
        for item in items:
            root_service, fault_family = item["answer"].split("|", 1)
            records.append(
                {
                    **item,
                    "root_service": item.get("root_service", root_service),
                    "fault_family": item.get("fault_family", fault_family),
                }
            )
        return records, {"source": "realworld/incidents.jsonl", "n": len(records)}

    if item_seed_offset < 0:
        raise ValueError(f"--item_seed_offset is {item_seed_offset}; it cannot be negative")
    if item_seed_offset and split not in pager_eval.FRESH_SPLITS:
        raise ValueError(f"--item_seed_offset applies to {sorted(pager_eval.FRESH_SPLITS)} only, not to {split!r}")
    if n is None or n < 1:
        raise ValueError(f"split {split!r} requires a positive item count, got {n!r}")

    if split == "heldout" and item_seed_offset == 0:
        heldout_spec = task.SPLITS["heldout"]
        assert heldout_spec.size is not None
        if n > heldout_spec.size:
            fresh_spec = task.SPLITS["fresh_heldout"]
            first_n = heldout_spec.size
            rest_n = n - first_n
            first_incidents = [
                generate.build_incident("heldout", seed)
                for seed in range(heldout_spec.first_seed, heldout_spec.first_seed + first_n)
            ]
            rest_incidents = [
                generate.build_incident("fresh_heldout", seed)
                for seed in range(fresh_spec.first_seed, fresh_spec.first_seed + rest_n)
            ]
            records = [{**inc.item, "_incident": inc} for inc in (*first_incidents, *rest_incidents)]
            source = {
                "source": "generator",
                "generator_splits": [
                    {"generator_split": "heldout", "first_seed": heldout_spec.first_seed, "n": first_n},
                    {"generator_split": "fresh_heldout", "first_seed": fresh_spec.first_seed, "n": rest_n},
                ],
                "n": n,
            }
            return records, source

    generator_split = pager_eval.FRESH_SPLITS[split] if item_seed_offset else split
    spec = task.SPLITS[generator_split]
    if spec.size is not None and item_seed_offset + n > spec.size:
        raise ValueError(
            f"--n_{split} is {n} at offset {item_seed_offset}, but split {generator_split!r} holds {spec.size} seeds"
        )
    first_seed = spec.first_seed + item_seed_offset
    incidents = [generate.build_incident(generator_split, seed) for seed in range(first_seed, first_seed + n)]
    records = [{**inc.item, "_incident": inc} for inc in incidents]
    return records, {"source": "generator", "generator_split": generator_split, "first_seed": first_seed, "n": n}


def _parse_call_arguments(raw_args: Any) -> dict[str, Any] | None:
    if isinstance(raw_args, dict):
        return raw_args
    if not isinstance(raw_args, str):
        return None
    raw = raw_args.strip() or "{}"
    with contextlib.suppress(*_LITERAL_ERRORS):
        try:
            loaded = json.loads(raw)
        except json.JSONDecodeError:
            loaded = ast.literal_eval(raw)
        if isinstance(loaded, dict):
            return loaded
    return None


def _execute_tool_call(
    tool_call: dict[str, Any],
    view: investigation.Investigation,
    calls_used: int,
    call_budget: int,
    seen_ids: set[str],
) -> tuple[dict[str, Any], int]:
    tc_id = str(tool_call.get("id") or "")
    fn = tool_call.get("function") if isinstance(tool_call.get("function"), dict) else {}
    name = str(fn.get("name") or "")
    if name not in VALID_TOOL_NAMES:
        reply = f"Error: Unknown tool '{name}'. Available tools: {', '.join(sorted(VALID_TOOL_NAMES))}"
        return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used

    args = _parse_call_arguments(fn.get("arguments"))
    if args is None:
        reply = f"Error: {name}: missing a required argument: '{investigation.SERVICE_PARAMETER}'"
        return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used

    unknown = [key for key in args if key != investigation.SERVICE_PARAMETER]
    if unknown:
        reply = (
            f"Error: {name}: unknown argument {', '.join(map(repr, unknown))}; "
            f"its arguments are {investigation.SERVICE_PARAMETER}"
        )
        return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used

    service_val = args.get(investigation.SERVICE_PARAMETER)
    if service_val is None:
        reply = f"Error: {name}: missing a required argument: '{investigation.SERVICE_PARAMETER}'"
        return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used
    if isinstance(service_val, bool) or not isinstance(service_val, (str, int, float)):
        reply = f"Error: {name}: {investigation.SERVICE_PARAMETER} must be a string, got {type(service_val).__name__}"
        return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used

    if calls_used >= call_budget:
        reply = "Error: no tool calls left; reply with the root cause now"
        return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used

    calls_used += 1
    raw_reply = view.answer(name, str(service_val))
    seen_ids.update(task.LINE_ID_PATTERN.findall(raw_reply))
    reply = f"{raw_reply}\n(tool calls left: {call_budget - calls_used})"
    return {"role": "tool", "content": reply, "tool_call_id": tc_id, "name": name}, calls_used


def grade_episode(item: dict, reply: str, seen_ids: set[str], *, completed: bool) -> tuple[dict[str, float], float]:
    """Grade one episode identically to ``InvestigationEnvironment._grade_episode``."""
    if not completed:
        return dict.fromkeys(investigation.OUTCOME_METRICS, 0.0), 0.0
    scores = scoring.score_item(item, reply)
    cited = set(scoring.parse_completion(reply).cited)
    scores["cited_unseen"] = float(bool(cited - seen_ids))
    if scores["cited_unseen"]:
        scores["grounded_correct"] = 0.0
    outcome = {name: float(scores[name]) for name in investigation.OUTCOME_METRICS}
    reward = 0.5 * outcome["exact_acc"] + 0.5 * outcome["grounded_correct"]
    return outcome, reward


@dataclass
class _EpisodeState:
    index: int
    item: dict
    view: investigation.Investigation
    messages: list[dict[str, Any]]
    calls_used: int = 0
    seen_ids: set[str] = field(default_factory=set)
    done: bool = False
    completed: bool = False
    truncated: bool = False
    final_response: str = ""
    generations: int = 0
    completion_tokens: int = 0
    prompt_tokens: int = 0
    empty_turns: int = 0
    length_cutoff_turns: int = 0
    length_cutoff_in_call_turns: int = 0


def _nudge_message(kind: str, *, reasoned: bool) -> str:
    if kind == "empty":
        return EMPTY_TURN_NUDGE if reasoned else EMPTY_TURN_NUDGE_NO_REASONING
    if kind == "length_in_call":
        return LENGTH_CUTOFF_IN_CALL_NUDGE if reasoned else LENGTH_CUTOFF_IN_CALL_NUDGE_NO_REASONING
    return LENGTH_CUTOFF_NUDGE


def _step_episode(
    state: _EpisodeState,
    turn_out: TurnOutput,
    *,
    call_budget: int,
    max_turns: int,
    max_tool_calls_per_turn: int,
    turn_index: int,
) -> None:
    state.generations += 1
    state.completion_tokens += turn_out.completion_tokens
    state.prompt_tokens += turn_out.prompt_tokens
    assistant_msg: dict[str, Any] = {"role": "assistant", "content": turn_out.content}
    if turn_out.tool_calls:
        assistant_msg["tool_calls"] = turn_out.tool_calls[:max_tool_calls_per_turn]
    if turn_out.cut_tool_calls:
        assistant_msg["cut_tool_calls"] = turn_out.cut_tool_calls
    if turn_out.thinking:
        assistant_msg["thinking"] = turn_out.thinking
    state.messages.append(assistant_msg)

    last_turn = turn_index + 1 >= max_turns
    if turn_out.tool_calls:
        for tc in turn_out.tool_calls[:max_tool_calls_per_turn]:
            tool_msg, state.calls_used = _execute_tool_call(
                tc, state.view, state.calls_used, call_budget, state.seen_ids
            )
            state.messages.append(tool_msg)
        if last_turn:
            state.truncated = True
            state.done = True
        return

    if turn_out.finish_reason == "length":
        state.length_cutoff_turns += 1
        in_call = bool(turn_out.cut_tool_calls) or "<tool_call>" in turn_out.raw_text
        if in_call:
            state.length_cutoff_in_call_turns += 1
        if last_turn:
            state.truncated = True
            state.done = True
            return
        reasoned = bool(turn_out.thinking and turn_out.thinking.strip())
        kind = "length_in_call" if in_call else "length"
        state.messages.append({"role": "user", "content": _nudge_message(kind, reasoned=reasoned)})
        return

    if not turn_out.content.strip():
        state.empty_turns += 1
        if last_turn:
            state.truncated = True
            state.done = True
            return
        reasoned = bool(turn_out.thinking and turn_out.thinking.strip())
        state.messages.append({"role": "user", "content": _nudge_message("empty", reasoned=reasoned)})
        return

    state.completed = True
    state.done = True
    state.final_response = turn_out.content


def _conversation_for_engine(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Strip persisted reasoning and debug keys so each turn sees the standard conversation view."""
    view = []
    for msg in messages:
        entry = {"role": msg["role"], "content": msg.get("content", "")}
        if msg.get("name"):
            entry["name"] = msg["name"]
        if msg.get("tool_calls"):
            entry["tool_calls"] = msg["tool_calls"]
        if msg.get("tool_call_id"):
            entry["tool_call_id"] = msg["tool_call_id"]
        view.append(entry)
    return view


def run_split_seed(
    backend: AgentBackend,
    records: list[dict],
    *,
    split: str,
    seed: int,
    call_budget: int = DEFAULT_CALL_BUDGET,
    max_turns: int = DEFAULT_MAX_TURNS,
    max_tool_calls_per_turn: int = DEFAULT_MAX_TOOL_CALLS_PER_TURN,
    omit_heldout_fault_names: bool = False,
) -> list[dict[str, Any]]:
    """Play one full pass over ``records`` under ``seed`` and return trajectory-compatible episode dicts."""
    system_prompt = build_investigation_system_prompt(omit_heldout_fault_names=omit_heldout_fault_names)
    tools = investigation_tools_schema()
    states: list[_EpisodeState] = []
    for index, record in enumerate(records):
        item, view = open_investigation_from_record(record)
        opening = f"{view.opening()}\nTOOL CALLS ALLOWED: {call_budget}"
        prompt = item.get("system_prompt", system_prompt)
        messages = [{"role": "system", "content": prompt}, {"role": "user", "content": opening}]
        states.append(_EpisodeState(index=index, item=item, view=view, messages=messages))

    backend.begin_seed(seed)
    for turn in range(max_turns):
        active = [state for state in states if not state.done]
        if not active:
            break
        convs = [_conversation_for_engine(state.messages) for state in active]
        outputs = backend.generate_turns(convs, tools, seed, turn)
        if len(outputs) != len(active):
            raise ValueError(f"split {split!r} turn {turn}: {len(outputs)} outputs for {len(active)} active episodes")
        for state, turn_out in zip(active, outputs, strict=True):
            _step_episode(
                state,
                turn_out,
                call_budget=call_budget,
                max_turns=max_turns,
                max_tool_calls_per_turn=max_tool_calls_per_turn,
                turn_index=turn,
            )

    episodes: list[dict[str, Any]] = []
    for state in states:
        scores, reward = grade_episode(state.item, state.final_response, state.seen_ids, completed=state.completed)
        episodes.append(
            {
                "type": "episode",
                "index": state.index,
                "id": state.item["id"],
                "split": split,
                "sampling_seed": seed,
                "sample_index": 0,
                "reward": reward,
                "success": bool(scores["grounded_correct"] >= 1.0),
                "generation_error": None,
                "messages": state.messages,
                "done": True,
                "truncated": state.truncated,
                "info": {
                    "completed": state.completed,
                    investigation.CALLS_KEY: state.calls_used,
                    "pager_seen_ids": sorted(state.seen_ids),
                    investigation.SCORES_KEY: scores,
                    "fault_family": state.item["fault_family"],
                    "root_service": state.item["root_service"],
                    "topology_hash": state.item.get("topology_hash") or state.view.topology.digest(),
                    "topology_services": list(state.view.services),
                    "eval_stats": {
                        "generations": state.generations,
                        "tool_calls": state.calls_used,
                        "completion_tokens": state.completion_tokens,
                        "prompt_tokens": state.prompt_tokens,
                        "length_capped": state.length_cutoff_turns > 0,
                        "empty_turns": state.empty_turns,
                        "length_cutoff_turns": state.length_cutoff_turns,
                        "length_cutoff_in_call_turns": state.length_cutoff_in_call_turns,
                    },
                },
            }
        )
    return episodes


def estimate_runtime(total_episodes: int, *, batch_size: int = DEFAULT_BATCH_SIZE) -> dict[str, Any]:
    """Conservative 1xH100 / 1xH200 runtime estimate (seconds and minutes) for Qwen3-4B bf16 + sdpa."""
    scale = max(1.0, DEFAULT_BATCH_SIZE / max(1, batch_size))
    h100_seconds = round(COLD_MODEL_LOAD_SECONDS + total_episodes * H100_EPISODE_SECONDS_AT_BS32 * scale, 1)
    h200_seconds = round(COLD_MODEL_LOAD_SECONDS + total_episodes * H200_EPISODE_SECONDS_AT_BS32 * scale, 1)
    return {
        "total_episodes": total_episodes,
        "batch_size": batch_size,
        "assumed_model": "Qwen/Qwen3-4B-Instruct-2507 (bf16, sdpa)",
        "cold_load_seconds": COLD_MODEL_LOAD_SECONDS,
        "h100_seconds": h100_seconds,
        "h100_minutes": round(h100_seconds / 60.0, 2),
        "h100_within_30m_budget": h100_seconds <= JUDGE_BUDGET_SECONDS,
        "h200_seconds": h200_seconds,
        "h200_minutes": round(h200_seconds / 60.0, 2),
        "h200_within_30m_budget": h200_seconds <= JUDGE_BUDGET_SECONDS,
    }


def evaluate(
    backend: AgentBackend,
    model_name: str,
    splits: list[str],
    seeds: list[int],
    out_dir: Path,
    records_by_split: dict[str, list[dict]],
    item_sources: dict[str, dict] | None = None,
    *,
    call_budget: int = DEFAULT_CALL_BUDGET,
    max_turns: int = DEFAULT_MAX_TURNS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    omit_heldout_fault_names: bool = False,
    sampling: pager_eval.Sampling = INVESTIGATION_SAMPLING,
) -> dict[str, Any]:
    """Run multi-turn investigations across ``splits`` and ``seeds``, persist JSONL + ``summary.json`` outside repo."""
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError(f"seeds {seeds} are empty or repeat a value")
    model_dir = pager_eval.require_outside_repo(out_dir) / pager_eval.model_slug(model_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    tools = investigation_tools_schema()
    system_prompt = build_investigation_system_prompt(omit_heldout_fault_names=omit_heldout_fault_names)
    started = time.monotonic()
    split_summaries: dict[str, Any] = {}
    total_episodes = 0

    for split in splits:
        records = records_by_split[split]
        per_seed_summaries: dict[str, dict] = {}
        for seed in seeds:
            episodes = run_split_seed(
                backend,
                records,
                split=split,
                seed=seed,
                call_budget=call_budget,
                max_turns=max_turns,
                omit_heldout_fault_names=omit_heldout_fault_names,
            )
            total_episodes += len(episodes)
            meta = {
                "type": "meta",
                "model": model_name,
                "split": split,
                "seed": seed,
                "call_budget": call_budget,
                "max_turns": max_turns,
                "omit_heldout_fault_names": omit_heldout_fault_names,
                "sampling": asdict(sampling),
                "system_prompt": system_prompt,
                "tools": tools,
                "generator_version": task.GENERATOR_VERSION,
                "git_commit": pager_eval.get_git_commit(),
            }
            traj_path = model_dir / f"{split}-seed{seed}.jsonl"
            with traj_path.open("w", encoding="utf-8") as handle:
                handle.write(json.dumps(meta) + "\n")
                handle.writelines(json.dumps(episode) + "\n" for episode in episodes)
            per_seed_summaries[str(seed)] = investigation_report.summarize(episodes)

        aggregated = investigation_report.aggregate_summaries(per_seed_summaries)
        split_summaries[split] = {
            "n_items": len(records),
            "mean": aggregated["mean"],
            "std": aggregated["std"],
            "per_seed": per_seed_summaries,
        }

    elapsed = max(round(time.monotonic() - started, 3), 1e-6)
    summary = {
        "model": model_name,
        "seeds": seeds,
        "call_budget": call_budget,
        "max_turns": max_turns,
        "batch_size": batch_size,
        "omit_heldout_fault_names": omit_heldout_fault_names,
        "sampling": asdict(sampling),
        "generator_version": task.GENERATOR_VERSION,
        "git_commit": pager_eval.get_git_commit(),
        "item_sources": item_sources,
        "wall_clock_seconds": round(elapsed, 3),
        "throughput_episodes_per_second": round(total_episodes / elapsed, 3),
        "runtime_estimate": estimate_runtime(total_episodes, batch_size=batch_size),
        "splits": split_summaries,
    }
    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


class MockAgentBackend:
    """Pure-Python mock/echo backend for CPU tests and smoke checks without ``torch`` or ``transformers``.

    Modes:
    - ``"echo"``: replies immediately by echoing the opening prompt (0 tool calls, deterministic smoke).
    - ``"scripted"``: invokes a user-supplied ``responder(conversation, tools, seed, turn)`` callback.
    """

    def __init__(
        self,
        mode: str = "echo",
        responder: Callable[[list[dict[str, Any]], list[dict[str, Any]], int, int], str | TurnOutput] | None = None,
    ):
        if mode not in ("echo", "scripted"):
            raise ValueError(f"MockAgentBackend mode must be 'echo' or 'scripted', got {mode!r}")
        if mode == "scripted" and responder is None:
            raise ValueError("MockAgentBackend(mode='scripted') requires a responder callback")
        self.mode = mode
        self.responder = responder
        self.calls: list[tuple[int, int, int]] = []

    def begin_seed(self, seed: int) -> None:
        return None

    def generate_turns(
        self,
        conversations: list[list[dict[str, Any]]],
        tools: list[dict[str, Any]],
        seed: int,
        turn: int,
    ) -> list[TurnOutput]:
        self.calls.append((seed, turn, len(conversations)))
        outputs: list[TurnOutput] = []
        for conv in conversations:
            if self.mode == "echo":
                reply = f"ECHO: {conv[-1]['content'][:120]}"
                outputs.append(parse_hermes_turn(reply, completion_tokens=len(reply.split()), turn=turn))
            else:
                assert self.responder is not None
                result = self.responder(conv, tools, seed, turn)
                if isinstance(result, TurnOutput):
                    outputs.append(result)
                else:
                    outputs.append(parse_hermes_turn(result, completion_tokens=len(result.split()), turn=turn))
        return outputs


class OpenAIAgentBackend:
    """Pure-Python OpenAI ``/v1/chat/completions`` multi-turn backend using ``urllib.request``."""

    def __init__(
        self,
        base_url: str,
        model_name: str,
        sampling: pager_eval.Sampling,
        concurrency: int,
        api_key: str | None,
    ):
        root = base_url.rstrip("/")
        self.url = f"{root}/chat/completions" if root.endswith("/v1") else f"{root}/v1/chat/completions"
        self.model_name = model_name
        self.sampling = sampling
        self.concurrency = max(1, concurrency)
        self.headers = {"Content-Type": "application/json"}
        if api_key is not None:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def begin_seed(self, seed: int) -> None:
        return None

    def generate_turns(
        self,
        conversations: list[list[dict[str, Any]]],
        tools: list[dict[str, Any]],
        seed: int,
        turn: int,
    ) -> list[TurnOutput]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda conv: self._complete(conv, tools, seed, turn), conversations))

    def _complete(
        self, conversation: list[dict[str, Any]], tools: list[dict[str, Any]], seed: int, turn: int
    ) -> TurnOutput:
        turn_out, usage = self._request_turn(conversation, tools, seed, turn)
        return replace(turn_out, prompt_tokens=int(usage.get("prompt_tokens") or 0))

    def _post(self, payload: bytes) -> dict[str, Any]:
        """POST with retries on a rate limit, a server error or a dropped connection; the last failure raises."""
        for attempt in range(REQUEST_ATTEMPTS):
            request = urllib.request.Request(self.url, data=payload, headers=self.headers)
            try:
                with urllib.request.urlopen(request, timeout=pager_eval.REQUEST_TIMEOUT_SECONDS) as response:
                    return json.load(response)
            except urllib.error.HTTPError as error:
                if error.code not in RETRY_STATUS_CODES or attempt + 1 == REQUEST_ATTEMPTS:
                    raise
            except (urllib.error.URLError, TimeoutError):
                if attempt + 1 == REQUEST_ATTEMPTS:
                    raise
            time.sleep(RETRY_BACKOFF_SECONDS * 2**attempt)
        raise AssertionError("unreachable")

    def _request_turn(
        self, conversation: list[dict[str, Any]], tools: list[dict[str, Any]], seed: int, turn: int
    ) -> tuple[TurnOutput, dict[str, Any]]:
        body: dict[str, Any] = {
            "model": self.model_name,
            "messages": conversation,
            "tools": tools,
            "temperature": self.sampling.temperature,
            "top_p": self.sampling.top_p,
            "top_k": self.sampling.top_k,
            "max_tokens": self.sampling.max_new_tokens,
            "seed": seed,
        }
        data = self._post(json.dumps(body).encode())
        choice = data["choices"][0]
        msg = choice["message"]
        content = msg.get("content") or ""
        finish_reason = choice.get("finish_reason") or "stop"
        usage = data.get("usage") or {}
        completion_tokens = int(usage.get("completion_tokens") or 0)
        tool_calls = msg.get("tool_calls") or []
        if tool_calls:
            normalized = [
                {
                    "id": str(tc.get("id") or f"call_{turn}_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str((tc.get("function") or {}).get("name") or ""),
                        "arguments": _encode_tool_arguments((tc.get("function") or {}).get("arguments", {})),
                    },
                }
                for idx, tc in enumerate(tool_calls)
            ]
            if finish_reason == "length":
                return TurnOutput(
                    raw_text=content,
                    content=content.strip(),
                    tool_calls=[],
                    cut_tool_calls=normalized,
                    finish_reason=finish_reason,
                    completion_tokens=completion_tokens,
                ), usage
            return TurnOutput(
                raw_text=content,
                content=content.strip(),
                tool_calls=normalized,
                finish_reason=finish_reason,
                completion_tokens=completion_tokens,
            ), usage
        return parse_hermes_turn(
            content, finish_reason=finish_reason, completion_tokens=completion_tokens, turn=turn
        ), usage


def build_transformers_agent_backend(
    model_name: str,
    batch_size: int,
    sampling: pager_eval.Sampling,
) -> AgentBackend:
    # torch and transformers are absent where the Mac CPU tests run.
    from scripts.grounded_pager.investigation_transformers_backend import TransformersAgentBackend  # noqa: PLC0415

    return TransformersAgentBackend(model_name, batch_size, sampling)


def format_table(summary: dict[str, Any]) -> str:
    def cell(value: float | None) -> str:
        return f"{'n/a':>8}" if value is None else f"{value:8.4f}"

    lines = [f"{summary['model']}  seeds={summary['seeds']}  omit_heldout={summary['omit_heldout_fault_names']}"]
    for split, result in summary["splits"].items():
        lines.append(f"\n{split} ({result['n_items']} items)")
        lines.append(f"  {'metric':<32}{'mean':>8}{'std':>8}")
        for metric in investigation_report.SUMMARY_REPORT_METRICS:
            lines.append(f"  {metric:<32}{cell(result['mean'].get(metric))}{cell(result['std'].get(metric))}")
    return "\n".join(lines)


def default_splits() -> list[str]:
    splits = ["test", "heldout"]
    if pager_eval.REALWORLD_PATH.is_file():
        splits.append(pager_eval.REALWORLD_SPLIT)
    return splits


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Standalone rerunnable Grounded Pager investigation eval (transformers or mock backend)."
    )
    parser.add_argument("--model", required=True, help="Public Hub id or local model directory.")
    parser.add_argument(
        "--splits",
        nargs="+",
        choices=(*pager_eval.EVAL_SPLITS, openrca_slice.OPENRCA_SPLIT),
        default=None,
        help="Splits to evaluate (defaults to test, heldout, and realworld if present).",
    )
    parser.add_argument(
        "--openrca_rows",
        type=Path,
        help=f"Rows file written by openrca_slice.py; read by the {openrca_slice.OPENRCA_SPLIT} split.",
    )
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="Sampling seeds.")
    parser.add_argument(
        "--item_seed_offset",
        "--item_seed",
        type=int,
        default=0,
        help="0 uses fixed test/heldout items; positive draws fresh/fresh_heldout starting at first_seed + offset.",
    )
    for split, count in DEFAULT_ITEM_COUNTS.items():
        parser.add_argument(f"--n_{split}", type=int, default=count, help=f"Items in the {split} split.")
    parser.add_argument("--call_budget", type=int, default=DEFAULT_CALL_BUDGET)
    parser.add_argument("--max_turns", type=int, default=DEFAULT_MAX_TURNS)
    parser.add_argument("--batch_size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--temperature", type=float, default=INVESTIGATION_SAMPLING.temperature)
    parser.add_argument("--top_p", type=float, default=INVESTIGATION_SAMPLING.top_p)
    parser.add_argument("--top_k", type=int, default=INVESTIGATION_SAMPLING.top_k)
    parser.add_argument("--max_new_tokens", type=int, default=INVESTIGATION_SAMPLING.max_new_tokens)
    parser.add_argument(
        "--omit_heldout_fault_names",
        action="store_true",
        help="Omit held-out fault names from the system prompt vocabulary list.",
    )
    parser.add_argument(
        "--backend",
        choices=("transformers", "mock_echo"),
        default="transformers",
        help="Inference backend (default: in-process transformers bf16+sdpa; mock_echo for pure-Python tests).",
    )
    parser.add_argument(
        "--base_url",
        help="Optional OpenAI-compatible server URL (replaces in-process transformers; runs pure-Python over HTTP).",
    )
    parser.add_argument(
        "--api_key_env",
        help="Environment variable holding the bearer token for --base_url.",
    )
    parser.add_argument(
        "--estimate_only",
        action="store_true",
        help="Print the 1xH100 / 1xH200 runtime estimate for the configured workload and exit.",
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory, strictly outside the repository.")
    args = parser.parse_args(argv)
    if args.api_key_env and not args.base_url:
        parser.error("--api_key_env is used only with --base_url")
    if (openrca_slice.OPENRCA_SPLIT in (args.splits or ())) != (args.openrca_rows is not None):
        parser.error(f"--openrca_rows and the {openrca_slice.OPENRCA_SPLIT} split are given together")
    if args.base_url and args.backend != "transformers":
        parser.error("--base_url cannot be combined with --backend mock_echo")
    for split in DEFAULT_ITEM_COUNTS:
        if getattr(args, f"n_{split}") < 1:
            parser.error(f"--n_{split} must be at least 1")
    if args.call_budget < 1 or args.max_turns < 1 or args.batch_size < 1:
        parser.error("--call_budget, --max_turns, and --batch_size must be at least 1")
    return args


def _backend_from_args(args: argparse.Namespace, sampling: pager_eval.Sampling) -> AgentBackend:
    if args.backend == "mock_echo":
        return MockAgentBackend(mode="echo")
    if args.base_url:
        api_key = None
        if args.api_key_env:
            if args.api_key_env not in os.environ:
                raise SystemExit(f"--api_key_env names {args.api_key_env}, which is not set in the environment")
            api_key = os.environ[args.api_key_env]
        return OpenAIAgentBackend(args.base_url, args.model, sampling, args.batch_size, api_key)
    return build_transformers_agent_backend(args.model, args.batch_size, sampling)


def main(argv: list[str] | None = None, backend: AgentBackend | None = None) -> None:
    """Run the eval CLI; ``backend``, when given, replaces the one ``--backend`` would build."""
    args = parse_args(argv)
    pager_eval.require_outside_repo(args.out)
    splits = list(args.splits) if args.splits is not None else default_splits()
    records_by_split: dict[str, list[dict]] = {}
    item_sources: dict[str, dict] = {}
    for split in splits:
        if split == openrca_slice.OPENRCA_SPLIT:
            records_by_split[split], item_sources[split] = load_openrca_records(args.openrca_rows)
            continue
        n = getattr(args, f"n_{split}", None)
        records_by_split[split], item_sources[split] = build_split_records(split, n, args.item_seed_offset)

    total_episodes = sum(len(records_by_split[split]) for split in splits) * len(args.seeds)
    if args.estimate_only:
        print(json.dumps(estimate_runtime(total_episodes, batch_size=args.batch_size), indent=2))
        return

    sampling = pager_eval.Sampling(
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
        max_new_tokens=args.max_new_tokens,
    )
    if backend is None:
        backend = _backend_from_args(args, sampling)

    summary = evaluate(
        backend,
        args.model,
        splits,
        args.seeds,
        args.out,
        records_by_split,
        item_sources,
        call_budget=args.call_budget,
        max_turns=args.max_turns,
        batch_size=args.batch_size,
        omit_heldout_fault_names=args.omit_heldout_fault_names,
        sampling=sampling,
    )
    print(format_table(summary))


if __name__ == "__main__":
    main()
