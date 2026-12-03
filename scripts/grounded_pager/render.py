"""Rendering of an incident bundle: the event, metric and log records, the five log layouts, timestamps, line IDs
and the assembly of the bundle text in its fixed section order."""

import json
import random
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta

from scripts.grounded_pager import task

INFO = "INFO"
WARN = "WARN"
ERROR = "ERROR"

ROOT = "root"
VICTIM = "victim"
HERRING = "herring"
BACKGROUND = "background"

EVENTS = "EVENTS"
METRICS = "METRICS"
LOGS = "LOGS"

LINE_RANGE = (60, 140)
LOG_LAYOUTS = ("json", "logfmt", "syslog", "k8s_event", "plain")
K8S_EVENT_HEADS = {INFO: "Normal Info", WARN: "Warning Degraded", ERROR: "Warning Failed"}


@dataclass(frozen=True)
class EventRecord:
    t: int
    service: str
    text: str
    gold: bool = False


@dataclass(frozen=True)
class MetricRecord:
    service: str
    name: str
    before: str
    after: str
    unit: str
    gold: bool = False


@dataclass(frozen=True)
class LogRecord:
    """One log line; ``spare`` above zero marks a line the size fit may drop, largest first."""

    t: int
    service: str
    level: str
    text: str
    role: str
    gold: bool = False
    spare: int = 0


@dataclass(frozen=True)
class LogStyle:
    layout: str
    origin: str


@dataclass(frozen=True)
class Clock:
    """Maps a second offset inside the window to an ISO-8601 UTC timestamp."""

    start: datetime

    def stamp(self, offset: int) -> str:
        return (self.start + timedelta(seconds=offset)).strftime("%Y-%m-%dT%H:%M:%SZ")


@dataclass(frozen=True)
class NumberedLine:
    line_id: str
    section: str
    text: str
    record: EventRecord | MetricRecord | LogRecord


@dataclass(frozen=True)
class Bundle:
    text: str
    lines: tuple[NumberedLine, ...]


def sample_clock(rng: random.Random) -> Clock:
    return Clock(datetime(2026, 1, 1, tzinfo=UTC) + timedelta(minutes=rng.randrange(330 * 24 * 60)))


def sample_styles(services: tuple[str, ...], rng: random.Random) -> dict[str, LogStyle]:
    """Draw one log layout per service, with the host or pod tag its layout prints."""
    styles = {}
    for service in services:
        layout = rng.choice(LOG_LAYOUTS)
        node, pid, pod = rng.randint(1, 9), rng.randint(10, 99), rng.randrange(16**3)
        origin = f"pod/{pod:03x}-{node}" if layout == "k8s_event" else f"node-{node} app[{pid}]"
        styles[service] = LogStyle(layout, origin)
    return styles


def render_log(record: LogRecord, style: LogStyle) -> str:
    match style.layout:
        case "json":
            return json.dumps({"level": record.level.lower(), "msg": record.text}, separators=(",", ":"))
        case "logfmt":
            return f"level={record.level.lower()} msg={json.dumps(record.text)}"
        case "syslog":
            return f"{style.origin}: {record.level} {record.text}"
        case "k8s_event":
            return f"{K8S_EVENT_HEADS[record.level]} {style.origin}: {record.text}"
        case "plain":
            return f"[{record.level}] {record.text}"
    raise ValueError(f"unknown log layout {style.layout!r}; LOG_LAYOUTS lists the supported ones")


def _time(record: EventRecord | LogRecord) -> int:
    return record.t


def assemble_bundle(
    alert: str,
    alert_at: int,
    window: int,
    map_lines: list[str],
    events: list[EventRecord],
    metrics: list[MetricRecord],
    logs: list[LogRecord],
    styles: dict[str, LogStyle],
    clock: Clock,
) -> Bundle:
    """Number events and logs in time order and metrics in the order given, one ID sequence across the sections."""
    numbered: list[NumberedLine] = []

    def number(section: str, body: str, record: EventRecord | MetricRecord | LogRecord) -> str:
        line_id = f"L{len(numbered) + 1:03d}"
        numbered.append(NumberedLine(line_id, section, f"{line_id} {body}", record))
        return numbered[-1].text

    out = [
        f'INCIDENT: alert "{alert}" fired at {clock.stamp(alert_at)}',
        f"WINDOW: {clock.stamp(0)} to {clock.stamp(window)}",
        "SERVICE MAP:",
        *map_lines,
        f"{EVENTS}:",
    ]
    out += [number(EVENTS, f"{clock.stamp(event.t)} {event.text}", event) for event in sorted(events, key=_time)]
    out.append(f"{METRICS} (5 min before -> last 5 min):")
    for metric in metrics:
        body = f"{metric.service} {metric.name} {metric.before} -> {metric.after} {metric.unit}"
        out.append(number(METRICS, body.rstrip(), metric))
    out.append(f"{LOGS}:")
    for log in sorted(logs, key=_time):
        body = f"{clock.stamp(log.t)} {log.service} {render_log(log, styles[log.service])}"
        out.append(number(LOGS, body, log))
    return Bundle("\n".join(out), tuple(numbered))


def verify_bundle_size(bundle: Bundle) -> None:
    """Raise when the bundle is outside the line range or over the character budget of the task."""
    low, high = LINE_RANGE
    if not low <= len(bundle.lines) <= high:
        raise ValueError(f"bundle has {len(bundle.lines)} numbered lines, outside LINE_RANGE {LINE_RANGE}")
    if len(bundle.text) > task.MAX_PROMPT_CHARS:
        raise ValueError(f"bundle has {len(bundle.text)} characters, over MAX_PROMPT_CHARS {task.MAX_PROMPT_CHARS}")
