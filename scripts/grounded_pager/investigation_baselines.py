"""Deterministic scripted baselines and topology budget checks for the four-tool investigation view.
Operates strictly through ``Investigation.opening()`` and ``Investigation.answer(query, service)``.
Run: ``python scripts/grounded_pager/investigation_baselines.py --split gate --n 100``."""

import argparse
import hashlib
import json
import random
import re
import statistics
import sys
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from types import MappingProxyType
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate, investigation, scoring, task  # noqa: E402

DEFAULT_CALL_BUDGET = 8
DEFAULT_MOST_COMMON_FAULT = task.TRAIN_FAULTS[0]
EXACT_ACCURACY_CEILING = 0.40

_INCIDENT_PATTERN = re.compile(r'^INCIDENT: alert "([a-z0-9_]+)\s+([^"]+)" fired at (\S+)$')
_WINDOW_PATTERN = re.compile(r"^WINDOW: (\S+) to (\S+)$")
_LOG_LINE_PATTERN = re.compile(r"^(L\d{3})\s+(\S+)\s+([a-z0-9_]+)\s+(.*)$")
_METRIC_LINE_PATTERN = re.compile(
    r"^(L\d{3})\s+([a-z0-9_]+)\s+([a-z0-9_]+)\s+([^\s]+)\s+->\s+([^\s]+)(?:\s+(.*))?$"
)
_EVENT_LINE_PATTERN = re.compile(r"^(L\d{3})\s+(\S+)\s+(.*)$")

_METRIC_FAULTS: dict[str, tuple[str, Callable[[float, float], bool]]] = {
    "pool_utilization": ("conn_pool_exhaustion", lambda before, after: after >= 95.0 and after - before >= 10.0),
    "handler_errors": ("bad_deploy", lambda before, after: after >= 20.0 and after > before),
    "dns_servfail": ("dns_failure", lambda before, after: after >= 10.0 and after > before),
    "tls_handshake_failures": ("cert_expiry", lambda before, after: after >= 10.0 and after > before),
    "disk_used": ("disk_full", lambda before, after: after >= 98.0 and after > before),
    "memory_used": ("memory_leak_oom", lambda before, after: after >= 97.0 and after > before),
    "ready_replicas": ("config_error", lambda before, after: after == 0.0 and before > 0.0),
    "quota_used": ("upstream_rate_limit", lambda before, after: after >= 95.0 and after - before >= 10.0),
    "ntp_offset": ("clock_skew", lambda before, after: after >= 30.0 and after > before),
    "consumer_lag": ("queue_consumer_stall", lambda before, after: after >= 1000.0 and after > before),
}

_ROOT_LOG_PATTERNS: dict[str, tuple[str, ...]] = {
    "conn_pool_exhaustion": (
        "acquiring connection from pool",
        "pool checkout timed out",
        "pool saturated",
        "no free connection",
        "connection pool exhausted:",
        "could not obtain connection",
        "connection wait queue",
        "acquire timeout",
        "pooled connections busy",
        "0 idle of",
    ),
    "bad_deploy": (
        "failed after rollout",
        "no occurrences before",
        "regression in ",
        "first seen in release",
        "new exception class",
        "error absent in ",
        "error rate jumped",
        "panic:",
        "unhandled ",
    ),
    "dns_failure": (
        "servfail resolving",
        "forward plugin",
        "resolver upstream",
        "answered servfail",
        "upstream timeout: read udp",
        "rcode=servfail",
        "cannot reach forwarder",
        "marked down",
    ),
    "cert_expiry": (
        "expired certificate",
        "is past notafter",
        "alert=certificate_expired",
        "certificate serial",
        "rejected server certificate",
        "certificate_expired",
        "no longer valid",
        "tls sessions refused",
    ),
    "disk_full": (
        "no space left on device",
        "enospc",
        "errno 28",
        "device out of space",
        "no free space on",
        "0 bytes free",
        "no free blocks",
        "wal append failed",
        "checkpoint aborted",
        "fsync ",
    ),
    "memory_leak_oom": (
        "after a complete gc",
        "old generation keeps growing",
        "rss grew",
        "full gc freed under 1%",
        "approaching container limit",
        "allocation failure",
        "resident memory up",
        "out of memory soon",
    ),
    "config_error": (
        "startup failed: invalid value",
        "refusing to start",
        "code 78",
        "rejected at boot",
        "config validation error",
        "bad configuration",
        "failed validation",
        "boot aborted",
    ),
    "upstream_rate_limit": (
        "429 too many requests, retry-after",
        "http 429 returned to caller",
        "quota bucket empty",
        "rate limit hit for key",
        "quota exceeded for key",
        "requests over quota",
        "req/min allowance used up",
        "requests refused since quota ran out",
    ),
    "clock_skew": (
        "system clock offset",
        "chronyd",
        "clock drift",
        "iat is ",
        "iat in the future",
        "local clock",
        "ahead of cluster time",
    ),
    "queue_consumer_stall": (
        "consumer group",
        "no offsets committed",
        "rebalance in progress",
        "poll timeout exceeded",
        "handler blocked on partition",
        "consumer heartbeat expired",
    ),
}

_TRIGGER_EVENT_PATTERNS: dict[str, tuple[str, ...]] = {
    "bad_deploy": ("rolled out", "replacing "),
    "cert_expiry": ("reached notafter", "renewal order not completed", "_tls expired"),
    "memory_leak_oom": ("oomkilled", "oom killer", "after the kill"),
    "config_error": ("config change", "config rev", "crashloopbackoff", "back-off restarting container"),
}

_VICTIM_PATTERNS: dict[str, tuple[str, ...]] = {
    "conn_pool_exhaustion": (
        "no connection available",
        "pool busy upstream",
        "connection wait timeout",
        "connection wait queue over limit",
        "could not get a connection",
        "connection limit reached",
    ),
    "bad_deploy": (
        "500 internal server error",
        "unexpected 5xx",
        "responded 500",
        "unhandled exception",
        "status 500, body truncated",
        "internal error from",
    ),
    "dns_failure": (
        "no such host",
        "server misbehaving",
        "dns resolution failed",
        "temporary failure in name resolution",
        "eai_again",
        "resolver returned servfail",
    ),
    "cert_expiry": (
        "x509:",
        "certificate has expired",
        "failed to verify certificate",
        "certificate_verify_failed",
        "remote certificate rejected",
        "certificate validity period ended",
    ),
    "disk_full": ("storage error", "could not persist record", "on write path", "record not stored"),
    "memory_leak_oom": (
        "connection reset by peer",
        "closed connection mid-response",
        "dropped the connection",
        "502 bad gateway",
        "eof reading response",
        "socket closed by remote",
    ),
    "config_error": (
        "connection refused",
        "no healthy upstream",
        "not accepting connections",
        "econnrefused",
        "0 endpoints ready",
    ),
    "upstream_rate_limit": (
        "http 429 from",
        "retries exhausted calling",
        "says rate limited",
        "throttled request",
        "429 too many requests from",
        "quota error from",
    ),
    "clock_skew": ("401 unauthorized", "token not yet valid", "iat check", "issued in the future", "401 from"),
    "queue_consumer_stall": ("enqueue to", "backpressure from", "publish to", "send buffer exhausted"),
}


@dataclass(frozen=True)
class OpeningInfo:
    alert_service: str
    alert_symptom: str
    alert_time: datetime
    window_start: datetime
    window_end: datetime
    services: tuple[str, ...]


@dataclass(frozen=True)
class ParsedLog:
    line_id: str
    timestamp: datetime
    service: str
    level: str
    body: str


@dataclass(frozen=True)
class ParsedMetric:
    line_id: str
    service: str
    name: str
    before: float
    after: float
    unit: str


@dataclass(frozen=True)
class ParsedEvent:
    line_id: str
    timestamp: datetime
    text: str


@dataclass(frozen=True)
class Dependencies:
    callees: tuple[str, ...]
    callers: tuple[str, ...]


@dataclass(frozen=True)
class BaselineSpec:
    name: str
    run: Callable[["ToolSession", int], str]
    call_budget: int | None


class ToolSession:
    """Budgeted access to one ``Investigation`` through ``opening()`` and ``answer(query, service)`` only."""

    def __init__(self, view: investigation.Investigation, call_budget: int | None = DEFAULT_CALL_BUDGET):
        if call_budget is not None and (
            isinstance(call_budget, bool) or not isinstance(call_budget, int) or call_budget < 1
        ):
            raise ValueError(f"call_budget must be an integer >= 1 or None, got {call_budget!r}")
        self._view = view
        self.call_budget = call_budget
        self.calls: list[tuple[str, str, str]] = []
        self.seen_ids: set[str] = set()

    @property
    def calls_used(self) -> int:
        return len(self.calls)

    @property
    def calls_left(self) -> int | None:
        return None if self.call_budget is None else self.call_budget - len(self.calls)

    def has_budget(self) -> bool:
        return self.call_budget is None or len(self.calls) < self.call_budget

    def opening(self) -> str:
        return self._view.opening()

    def ask(self, query: str, service: str) -> str:
        if not self.has_budget():
            raise RuntimeError(f"tool call budget of {self.call_budget} reached")
        reply = self._view.answer(query, service)
        self.calls.append((query, service, reply))
        self.seen_ids.update(task.LINE_ID_PATTERN.findall(reply))
        return reply


def parse_opening(text: str) -> OpeningInfo:
    """Parse the alert service, timestamp, window bounds and alphabetical service list from ``opening()``."""
    lines = text.splitlines()
    if len(lines) < 3:
        raise ValueError(f"expected at least 3 opening lines, got {len(lines)}")
    incident_match = _INCIDENT_PATTERN.match(lines[0])
    window_match = _WINDOW_PATTERN.match(lines[1])
    if incident_match is None or window_match is None or not lines[2].startswith("SERVICES: "):
        raise ValueError(f"malformed investigation opening: {text!r}")
    services = tuple(item.strip() for item in lines[2].removeprefix("SERVICES: ").split(",") if item.strip())
    return OpeningInfo(
        alert_service=incident_match.group(1),
        alert_symptom=incident_match.group(2),
        alert_time=datetime.fromisoformat(incident_match.group(3)),
        window_start=datetime.fromisoformat(window_match.group(1)),
        window_end=datetime.fromisoformat(window_match.group(2)),
        services=services,
    )


def _detect_log_level(body: str) -> str:
    lowered = body.lower()
    if (
        '"level":"error"' in lowered
        or "level=error" in lowered
        or ": error " in lowered
        or "[error]" in lowered
        or lowered.startswith("warning failed ")
    ):
        return "ERROR"
    if (
        '"level":"warn"' in lowered
        or "level=warn" in lowered
        or ": warn " in lowered
        or "[warn]" in lowered
        or lowered.startswith("warning degraded ")
    ):
        return "WARN"
    return "INFO"


def parse_logs(reply: str) -> list[ParsedLog]:
    parsed = []
    for line in reply.splitlines():
        match = _LOG_LINE_PATTERN.match(line)
        if match is None:
            continue
        parsed.append(
            ParsedLog(
                line_id=match.group(1),
                timestamp=datetime.fromisoformat(match.group(2)),
                service=match.group(3),
                level=_detect_log_level(match.group(4)),
                body=match.group(4),
            )
        )
    return parsed


def parse_metrics(reply: str) -> list[ParsedMetric]:
    parsed = []
    for line in reply.splitlines():
        match = _METRIC_LINE_PATTERN.match(line)
        if match is None:
            continue
        try:
            before, after = float(match.group(4)), float(match.group(5))
        except ValueError:
            continue
        parsed.append(
            ParsedMetric(
                line_id=match.group(1),
                service=match.group(2),
                name=match.group(3),
                before=before,
                after=after,
                unit=(match.group(6) or "").strip(),
            )
        )
    return parsed


def parse_events(reply: str) -> list[ParsedEvent]:
    parsed = []
    for line in reply.splitlines():
        match = _EVENT_LINE_PATTERN.match(line)
        if match is None:
            continue
        parsed.append(
            ParsedEvent(
                line_id=match.group(1),
                timestamp=datetime.fromisoformat(match.group(2)),
                text=match.group(3),
            )
        )
    return parsed


def _parse_dep_targets(line: str) -> tuple[str, ...]:
    raw = line.split(": ", 1)[1].strip()
    return () if raw == "nothing" else tuple(item.strip() for item in raw.split(",") if item.strip())


def parse_dependencies(reply: str) -> Dependencies:
    lines = reply.splitlines()
    if len(lines) < 2 or ": " not in lines[0] or ": " not in lines[1]:
        raise ValueError(f"malformed dependency reply: {reply!r}")
    return Dependencies(callees=_parse_dep_targets(lines[0]), callers=_parse_dep_targets(lines[1]))


def _match_fault(text: str, table: dict[str, tuple[str, ...]]) -> str | None:
    lowered = text.lower()
    for fault, patterns in table.items():
        if any(pattern in lowered for pattern in patterns):
            return fault
    return None


def _is_trigger_event(text: str) -> str | None:
    lowered = text.lower()
    if "log_level" in lowered or "all fields valid" in lowered:
        return None
    return _match_fault(text, _TRIGGER_EVENT_PATTERNS)


def _is_faulted_metric(metric: ParsedMetric) -> str | None:
    entry = _METRIC_FAULTS.get(metric.name)
    if entry is None:
        return None
    fault, predicate = entry
    return fault if predicate(metric.before, metric.after) else None


def _format_reply(service: str, fault: str, cited: list[str], why: str) -> str:
    unique = list(dict.fromkeys(cited))[: task.MAX_EVIDENCE_IDS]
    evidence = ", ".join(unique) if unique else "none"
    return f"ROOT_CAUSE: \\boxed{{{service}|{fault}}}\nEVIDENCE: {evidence}\nWHY: {why}"


def _infer_fault_from_records(
    logs: list[ParsedLog],
    metrics: list[ParsedMetric],
    events: list[ParsedEvent],
    fallback_logs: Sequence[ParsedLog] = (),
) -> tuple[str | None, list[str]]:
    fault: str | None = None
    cited: list[str] = []
    for log in logs:
        if log.level == "INFO":
            continue
        matched = _match_fault(log.body, _ROOT_LOG_PATTERNS)
        if matched is not None:
            fault = fault or matched
            cited.append(log.line_id)
    for metric in metrics:
        matched = _is_faulted_metric(metric)
        if matched is not None:
            fault = fault or matched
            cited.append(metric.line_id)
    for event in events:
        matched = _is_trigger_event(event.text)
        if matched is not None:
            fault = fault or matched
            cited.append(event.line_id)
    if fault is None:
        for log in [*logs, *fallback_logs]:
            if log.level != "INFO":
                matched = _match_fault(log.body, _VICTIM_PATTERNS)
                if matched is not None:
                    fault = matched
                    break
    return fault, cited


def _mentions_service(text: str, service: str) -> bool:
    return re.search(rf"(?<![a-z0-9_]){re.escape(service)}(?![a-z0-9_])", text) is not None


def _fallback_lines(
    logs: list[ParsedLog], metrics: list[ParsedMetric], events: list[ParsedEvent], session_seen: set[str]
) -> list[str]:
    anomalous = [log.line_id for log in logs if log.level != "INFO"]
    if anomalous:
        return anomalous
    metric_ids = [metric.line_id for metric in metrics]
    if metric_ids:
        return metric_ids
    event_ids = [event.line_id for event in events]
    if event_ids:
        return event_ids
    log_ids = [log.line_id for log in logs]
    if log_ids:
        return log_ids
    return sorted(session_seen)


def deepest_failing(session: ToolSession, seed: int = 0) -> str:
    """Follow ``list_dependencies`` from the alerting service to the deepest failing service within the budget."""
    del seed
    opening = parse_opening(session.opening())
    logs_cache: dict[str, list[ParsedLog]] = {}
    deps_cache: dict[str, Dependencies] = {}
    metrics_cache: dict[str, list[ParsedMetric]] = {}
    events_cache: dict[str, list[ParsedEvent]] = {}

    def read_logs_for(service: str) -> list[ParsedLog]:
        if service not in logs_cache and session.has_budget():
            logs_cache[service] = parse_logs(session.ask("read_logs", service))
        return logs_cache.get(service, [])

    def read_deps_for(service: str) -> Dependencies:
        if service not in deps_cache and session.has_budget():
            deps_cache[service] = parse_dependencies(session.ask("list_dependencies", service))
        return deps_cache.get(service, Dependencies((), ()))

    current = opening.alert_service
    visited = {current}
    while session.has_budget():
        current_logs = read_logs_for(current)
        if not session.has_budget():
            break
        deps = read_deps_for(current)
        unvisited = [callee for callee in deps.callees if callee not in visited]
        if not unvisited:
            break
        non_info_text = " ".join(log.body for log in current_logs if log.level != "INFO")
        prioritized = sorted(unvisited, key=lambda callee: (0 if _mentions_service(non_info_text, callee) else 1))
        next_service: str | None = None
        warn_candidate: str | None = None
        for callee in prioritized:
            if not session.has_budget():
                break
            visited.add(callee)
            callee_logs = read_logs_for(callee)
            if any(log.level == "ERROR" for log in callee_logs):
                next_service = callee
                break
            if any(log.level == "WARN" for log in callee_logs) and warn_candidate is None:
                warn_candidate = callee
        chosen_next = next_service or warn_candidate
        if chosen_next is None:
            break
        current = chosen_next

    if session.has_budget() and current not in metrics_cache:
        metrics_cache[current] = parse_metrics(session.ask("read_metrics", current))
    if session.has_budget() and current not in events_cache:
        events_cache[current] = parse_events(session.ask("read_events", current))

    logs = logs_cache.get(current, [])
    metrics = metrics_cache.get(current, [])
    events = events_cache.get(current, [])
    fault, cited = _infer_fault_from_records(logs, metrics, events, logs_cache.get(opening.alert_service, []))
    if not cited:
        cited = _fallback_lines(logs, metrics, events, session.seen_ids)
    return _format_reply(
        current,
        fault or DEFAULT_MOST_COMMON_FAULT,
        cited,
        "Selected the deepest failing service along the dependency chain.",
    )


def logs_in_order(session: ToolSession, seed: int = 0) -> str:
    """Read each service's logs in listed order up to the budget and select the strongest fault signal."""
    del seed
    opening = parse_opening(session.opening())
    by_service: dict[str, list[ParsedLog]] = {}
    for service in opening.services:
        if not session.has_budget():
            break
        by_service[service] = parse_logs(session.ask("read_logs", service))

    best: tuple[tuple[int, int], str, str, list[str]] | None = None
    for service, logs in by_service.items():
        diagnostic = [
            (log.line_id, matched)
            for log in logs
            if log.level != "INFO" and (matched := _match_fault(log.body, _ROOT_LOG_PATTERNS)) is not None
        ]
        errors = [log for log in logs if log.level == "ERROR"]
        warnings = [log for log in logs if log.level == "WARN"]
        rank_key = (len(diagnostic) * 10 + len(errors) * 2 + len(warnings), int(service != opening.alert_service))
        if best is None or rank_key > best[0]:
            fault = diagnostic[0][1] if diagnostic else None
            if fault is None:
                for log in errors + warnings:
                    fault = _match_fault(log.body, _VICTIM_PATTERNS)
                    if fault is not None:
                        break
            cited = [line_id for line_id, _ in diagnostic][: task.MAX_EVIDENCE_IDS]
            if not cited:
                cited = [log.line_id for log in errors + warnings][: task.MAX_EVIDENCE_IDS]
            if not cited:
                cited = [log.line_id for log in logs][: task.MAX_EVIDENCE_IDS]
            best = (rank_key, service, fault or DEFAULT_MOST_COMMON_FAULT, cited)

    if best is None:
        return _format_reply(opening.alert_service, DEFAULT_MOST_COMMON_FAULT, [], "No log lines observed.")
    _, chosen_service, chosen_fault, cited = best
    if not cited:
        cited = sorted(session.seen_ids)
    return _format_reply(chosen_service, chosen_fault, cited, "Selected from ordered log inspection.")


def alerting_only(session: ToolSession, seed: int = 0) -> str:
    """Query only the alerting service (logs, metrics, events) within the budget."""
    del seed
    opening = parse_opening(session.opening())
    target = opening.alert_service
    logs = parse_logs(session.ask("read_logs", target)) if session.has_budget() else []
    metrics = parse_metrics(session.ask("read_metrics", target)) if session.has_budget() else []
    events = parse_events(session.ask("read_events", target)) if session.has_budget() else []
    fault, cited = _infer_fault_from_records(logs, metrics, events)
    if not cited:
        cited = _fallback_lines(logs, metrics, events, session.seen_ids)
    return _format_reply(
        target,
        fault or DEFAULT_MOST_COMMON_FAULT,
        cited,
        "Queried only the alerting service.",
    )


def metrics_only(session: ToolSession, seed: int = 0) -> str:
    """Read metrics across services in order up to the budget and select the largest anomalous fault metric."""
    del seed
    opening = parse_opening(session.opening())
    anomalies: list[tuple[tuple[int, float], str, str, str]] = []
    all_metrics: list[ParsedMetric] = []
    queried: list[str] = []
    for service in opening.services:
        if not session.has_budget():
            break
        queried.append(service)
        metrics = parse_metrics(session.ask("read_metrics", service))
        all_metrics.extend(metrics)
        for metric in metrics:
            fault = _is_faulted_metric(metric)
            if fault is None:
                continue
            relative_delta = abs(metric.after - metric.before) / max(abs(metric.before), 1.0)
            rank_key = (int(service != opening.alert_service), relative_delta)
            anomalies.append((rank_key, service, fault, metric.line_id))

    if anomalies:
        anomalies.sort(reverse=True)
        _, chosen_service, chosen_fault, line_id = anomalies[0]
        return _format_reply(chosen_service, chosen_fault, [line_id], f"Metric line {line_id} changed sharply.")

    fallback_service = next((svc for svc in queried if svc != opening.alert_service), opening.alert_service)
    fallback_ids = [metric.line_id for metric in all_metrics if metric.service == fallback_service]
    if not fallback_ids:
        fallback_ids = [metric.line_id for metric in all_metrics]
    return _format_reply(
        fallback_service,
        DEFAULT_MOST_COMMON_FAULT,
        fallback_ids,
        "No faulted metric found within budget.",
    )


def random_most_common(
    session: ToolSession, seed: int = 0, most_common_fault: str = DEFAULT_MOST_COMMON_FAULT
) -> str:
    """Pick a seeded random service from ``opening()``, inspect it once for seen line IDs, and guess mode fault."""
    opening_text = session.opening()
    opening = parse_opening(opening_text)
    digest = hashlib.sha256(f"{seed}:{opening_text}".encode()).digest()
    rng = random.Random(int.from_bytes(digest, "big"))
    chosen = rng.choice(opening.services)
    cited: list[str] = []
    for query, parser in (
        ("read_logs", lambda r: [item.line_id for item in parse_logs(r)]),
        ("read_metrics", lambda r: [item.line_id for item in parse_metrics(r)]),
        ("read_events", lambda r: [item.line_id for item in parse_events(r)]),
    ):
        if cited or not session.has_budget():
            break
        cited = parser(session.ask(query, chosen))
    return _format_reply(chosen, most_common_fault, cited, "Seeded random service with default fault prior.")


def earliest_anomaly(session: ToolSession, seed: int = 0) -> str:
    """Query services up to the budget and select the service with the earliest anomaly in the window."""
    del seed
    opening = parse_opening(session.opening())
    logs_by: dict[str, list[ParsedLog]] = {}
    events_by: dict[str, list[ParsedEvent]] = {}
    candidates: list[tuple[bool, datetime, str, str]] = []

    for service in opening.services:
        if not session.has_budget():
            break
        logs = parse_logs(session.ask("read_logs", service))
        logs_by[service] = logs
        for log in logs:
            if log.level != "INFO":
                candidates.append((log.timestamp <= opening.alert_time, log.timestamp, log.line_id, service))

    for service in opening.services:
        if not session.has_budget():
            break
        events = parse_events(session.ask("read_events", service))
        events_by[service] = events
        for event in events:
            if _is_trigger_event(event.text) is not None:
                candidates.append((event.timestamp <= opening.alert_time, event.timestamp, event.line_id, service))

    before_alert = [item for item in candidates if item[0]]
    pool = before_alert or candidates
    if pool:
        pool.sort(key=lambda item: (item[1], item[2]))
        chosen_service = pool[0][3]
    else:
        chosen_service = opening.alert_service

    logs = logs_by.get(chosen_service, [])
    events = events_by.get(chosen_service, [])
    fault, cited = _infer_fault_from_records(logs, [], events)
    if not cited:
        cited = _fallback_lines(logs, [], events, session.seen_ids)
    return _format_reply(
        chosen_service,
        fault or DEFAULT_MOST_COMMON_FAULT,
        cited,
        "Selected the earliest non-info anomaly in the window.",
    )


def read_everything(session: ToolSession, seed: int = 0) -> str:
    """No-budget upper bound reading all four queries across every service and correlating graph, logs and metrics."""
    del seed
    opening = parse_opening(session.opening())
    deps_by: dict[str, Dependencies] = {}
    logs_by: dict[str, list[ParsedLog]] = {}
    metrics_by: dict[str, list[ParsedMetric]] = {}
    events_by: dict[str, list[ParsedEvent]] = {}

    for service in opening.services:
        deps_by[service] = (
            parse_dependencies(session.ask("list_dependencies", service))
            if session.has_budget()
            else Dependencies((), ())
        )
        logs_by[service] = parse_logs(session.ask("read_logs", service)) if session.has_budget() else []
        metrics_by[service] = parse_metrics(session.ask("read_metrics", service)) if session.has_budget() else []
        events_by[service] = parse_events(session.ask("read_events", service)) if session.has_budget() else []

    reachable = {opening.alert_service}
    frontier = [opening.alert_service]
    while frontier:
        next_frontier = []
        for node in frontier:
            for callee in deps_by.get(node, Dependencies((), ())).callees:
                if callee not in reachable:
                    reachable.add(callee)
                    next_frontier.append(callee)
        frontier = next_frontier
    queue_peers = {caller for node in reachable for caller in deps_by.get(node, Dependencies((), ())).callers}

    best: tuple[tuple[int, int, int, int, int, int, int], str, str, list[str]] | None = None
    for service in opening.services:
        diag_logs = [
            (log.line_id, log.timestamp, matched)
            for log in logs_by[service]
            if log.level != "INFO" and (matched := _match_fault(log.body, _ROOT_LOG_PATTERNS)) is not None
        ]
        trig_events = [
            (event.line_id, event.timestamp, matched)
            for event in events_by[service]
            if (matched := _is_trigger_event(event.text)) is not None
        ]
        faulted_metrics = [
            (metric.line_id, matched)
            for metric in metrics_by[service]
            if (matched := _is_faulted_metric(metric)) is not None
        ]
        candidate_faults = (
            {fault for _, _, fault in diag_logs}
            | {fault for _, _, fault in trig_events}
            | {fault for _, fault in faulted_metrics}
        )
        for fault in candidate_faults:
            pre_logs = [
                line_id for line_id, ts, log_fault in diag_logs if log_fault == fault and ts <= opening.alert_time
            ]
            all_logs = [line_id for line_id, _, log_fault in diag_logs if log_fault == fault]
            pre_events = [
                line_id for line_id, ts, ev_fault in trig_events if ev_fault == fault and ts <= opening.alert_time
            ]
            metric_ids = [line_id for line_id, metric_fault in faulted_metrics if metric_fault == fault]
            in_chain = service in reachable or (fault == "queue_consumer_stall" and service in queue_peers)
            late_only = bool(all_logs) and not pre_logs
            rank_key = (
                int(service != opening.alert_service),
                int(not late_only),
                int(bool(pre_logs)),
                int(in_chain),
                int(bool(metric_ids)),
                int(bool(pre_events)),
                len(pre_logs) + len(pre_events) + len(metric_ids),
            )
            cited = (pre_logs + pre_events + metric_ids) or (all_logs + metric_ids)
            if best is None or rank_key > best[0]:
                best = (rank_key, service, fault, cited)

    if best is None:
        return _format_reply(
            opening.alert_service,
            DEFAULT_MOST_COMMON_FAULT,
            sorted(session.seen_ids),
            "No diagnostic candidate found.",
        )
    _, chosen_service, chosen_fault, cited = best
    return _format_reply(
        chosen_service,
        chosen_fault,
        cited,
        "Full inspection matched pre-alert diagnostics and topology reachability.",
    )


BASELINES = MappingProxyType(
    {
        "deepest_failing": BaselineSpec("deepest_failing", deepest_failing, DEFAULT_CALL_BUDGET),
        "logs_in_order": BaselineSpec("logs_in_order", logs_in_order, DEFAULT_CALL_BUDGET),
        "alerting_only": BaselineSpec("alerting_only", alerting_only, DEFAULT_CALL_BUDGET),
        "metrics_only": BaselineSpec("metrics_only", metrics_only, DEFAULT_CALL_BUDGET),
        "random_most_common": BaselineSpec("random_most_common", random_most_common, DEFAULT_CALL_BUDGET),
        "earliest_anomaly": BaselineSpec("earliest_anomaly", earliest_anomaly, DEFAULT_CALL_BUDGET),
        "read_everything": BaselineSpec("read_everything", read_everything, None),
    }
)


def grade_reply(item: dict, reply: str, seen_ids: set[str] | frozenset[str]) -> dict[str, float]:
    """Score a reply and disallow grounded credit whenever any cited ID was absent from tool outputs."""
    scores = scoring.score_item(item, reply)
    cited = set(scoring.parse_completion(reply).cited)
    scores["cited_unseen"] = float(bool(cited - set(seen_ids)))
    if scores["cited_unseen"]:
        scores["grounded_correct"] = 0.0
    return scores


def run_baseline(
    name: str, incident: generate.Incident, seed: int = 0, call_budget: int | None = None
) -> dict[str, Any]:
    """Run one named baseline against ``incident`` and return its reply, call count, seen IDs and scores."""
    spec = BASELINES.get(name)
    if spec is None:
        raise ValueError(f"unknown baseline {name!r}; BASELINES holds {', '.join(BASELINES)}")
    effective_budget = spec.call_budget if call_budget is None else call_budget
    session = ToolSession(investigation.open_investigation(incident), call_budget=effective_budget)
    reply = spec.run(session, seed)
    if effective_budget is not None and session.calls_used > effective_budget:
        raise RuntimeError(f"baseline {name!r} used {session.calls_used} calls, exceeding budget {effective_budget}")
    scores = grade_reply(incident.item, reply, session.seen_ids)
    scores["tool_calls"] = float(session.calls_used)
    return {
        "id": incident.item["id"],
        "reply": reply,
        "seen_ids": sorted(session.seen_ids),
        "calls": [(query, service) for query, service, _ in session.calls],
        "scores": scores,
    }


def topology_stats(
    incidents: Sequence[generate.Incident], call_budget: int = DEFAULT_CALL_BUDGET
) -> dict[str, float | int]:
    """Compute service-count, 4*n_services query-space, and budget-exceeding percentages across ``incidents``."""
    if not incidents:
        raise ValueError("topology_stats: no incidents")
    if isinstance(call_budget, bool) or not isinstance(call_budget, int) or call_budget < 1:
        raise ValueError(f"call_budget must be an integer >= 1, got {call_budget!r}")
    queries_per_service = len(investigation.QUERIES)
    counts = [len(investigation.open_investigation(incident).services) for incident in incidents]
    query_spaces = [queries_per_service * count for count in counts]
    return {
        "n_incidents": len(incidents),
        "call_budget": call_budget,
        "queries_per_service": queries_per_service,
        "min_n_services": min(counts),
        "median_n_services": round(float(statistics.median(counts)), 2),
        "mean_n_services": round(statistics.fmean(counts), 2),
        "max_n_services": max(counts),
        "min_query_space": min(query_spaces),
        "median_query_space": round(float(statistics.median(query_spaces)), 2),
        "mean_query_space": round(statistics.fmean(query_spaces), 2),
        "max_query_space": max(query_spaces),
        "pct_services_exceeding_budget": round(100.0 * sum(count > call_budget for count in counts) / len(counts), 2),
        "pct_query_space_exceeding_budget": round(
            100.0 * sum(space > call_budget for space in query_spaces) / len(query_spaces), 2
        ),
    }


def evaluate_baseline(
    name: str, incidents: Sequence[generate.Incident], seed: int = 0, call_budget: int | None = None
) -> dict[str, Any]:
    """Run baseline ``name`` over ``incidents`` and summarize accuracy, grounding, format and call counts."""
    if not incidents:
        raise ValueError("evaluate_baseline: no incidents")
    spec = BASELINES.get(name)
    if spec is None:
        raise ValueError(f"unknown baseline {name!r}; BASELINES holds {', '.join(BASELINES)}")
    budget = spec.call_budget if call_budget is None else call_budget
    rows = [run_baseline(name, incident, seed=seed, call_budget=budget)["scores"] for incident in incidents]
    metric_keys = (*scoring.METRICS, "cited_unseen", "tool_calls")
    summary: dict[str, float | int | str | None] = {
        "baseline": name,
        "n": len(rows),
        "call_budget": budget,
    }
    for key in metric_keys:
        summary[key] = round(statistics.fmean(row[key] for row in rows), 4)
    summary["peak_tool_calls"] = int(max(row["tool_calls"] for row in rows))
    return summary


def evaluate_split(
    split: str,
    n: int,
    first_seed: int | None = None,
    seed: int = 0,
    call_budget: int = DEFAULT_CALL_BUDGET,
    names: tuple[str, ...] | list[str] | None = None,
) -> dict[str, Any]:
    """Build ``n`` incidents from ``split`` and return topology stats plus per-baseline summaries."""
    spec = task.SPLITS.get(split)
    if spec is None:
        raise ValueError(f"unknown split {split!r}; task.SPLITS holds {', '.join(task.SPLITS)}")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}")
    start = spec.first_seed if first_seed is None else first_seed
    incidents = [generate.build_incident(split, item_seed) for item_seed in range(start, start + n)]
    selected = tuple(BASELINES) if names is None else tuple(names)
    results = {
        name: evaluate_baseline(
            name,
            incidents,
            seed=seed,
            call_budget=None if BASELINES[name].call_budget is None else call_budget,
        )
        for name in selected
    }
    budgeted_exact = [
        float(entry["exact_acc"])
        for entry in results.values()
        if entry["call_budget"] is not None
    ]
    peak_budgeted_exact = max(budgeted_exact) if budgeted_exact else 0.0
    return {
        "split": split,
        "first_seed": start,
        "n": n,
        "seed": seed,
        "call_budget": call_budget,
        "topology": topology_stats(incidents, call_budget=call_budget),
        "baselines": results,
        "peak_budgeted_exact_acc": peak_budgeted_exact,
        "exceeds_ceiling": peak_budgeted_exact > EXACT_ACCURACY_CEILING,
    }


def format_report(report: dict[str, Any]) -> str:
    """Format topology statistics and per-baseline metrics into a compact readable report."""
    topo = report["topology"]
    lines = [
        f"split={report['split']} n={report['n']} first_seed={report['first_seed']} budget={report['call_budget']}",
        (
            f"topology: n_services median={topo['median_n_services']} mean={topo['mean_n_services']} "
            f"[{topo['min_n_services']}..{topo['max_n_services']}] | "
            f"4*n_services median={topo['median_query_space']} "
            f"[{topo['min_query_space']}..{topo['max_query_space']}] | "
            f"n>budget={topo['pct_services_exceeding_budget']}% | "
            f"4n>budget={topo['pct_query_space_exceeding_budget']}%"
        ),
        f"  {'baseline':<20}{'budget':>7}{'exact':>8}{'ground':>8}"
        f"{'fmt':>8}{'svc':>8}{'fault':>8}{'unseen':>8}{'calls':>8}",
    ]
    for name, row in report["baselines"].items():
        budget_str = "none" if row["call_budget"] is None else str(row["call_budget"])
        lines.append(
            f"  {name:<20}{budget_str:>7}"
            f"{row['exact_acc']:>8.4f}{row['grounded_correct']:>8.4f}{row['format_ok']:>8.4f}"
            f"{row['service_acc']:>8.4f}{row['fault_acc']:>8.4f}{row['cited_unseen']:>8.4f}{row['tool_calls']:>8.2f}"
        )
    lines.append(
        f"peak_budgeted_exact_acc={report['peak_budgeted_exact_acc']:.4f} "
        f"(ceiling={EXACT_ACCURACY_CEILING:.2f}, exceeds={report['exceeds_ceiling']})"
    )
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run deterministic scripted baselines on investigation items.")
    parser.add_argument("--split", required=True, choices=tuple(task.SPLITS))
    parser.add_argument("--n", required=True, type=int, help="Number of items to evaluate.")
    parser.add_argument("--first_seed", type=int, default=None, help="First item seed; defaults to split start.")
    parser.add_argument("--seed", type=int, default=0, help="RNG seed for random_most_common.")
    parser.add_argument(
        "--call_budget", type=int, default=DEFAULT_CALL_BUDGET, help="Tool call cap for scripted runs."
    )
    parser.add_argument("--baselines", nargs="+", choices=tuple(BASELINES), default=None)
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of the formatted table.")
    args = parser.parse_args(argv)
    if args.n < 1:
        parser.error("--n must be >= 1")
    if args.call_budget < 1:
        parser.error("--call_budget must be >= 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    report = evaluate_split(
        args.split,
        args.n,
        first_seed=args.first_seed,
        seed=args.seed,
        call_budget=args.call_budget,
        names=args.baselines,
    )
    if args.json:
        print(json.dumps(report, indent=2))
        return
    print(format_report(report))


if __name__ == "__main__":
    main()
