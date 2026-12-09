"""Adapter converting a slice of the OpenRCA benchmark (Microsoft/OpenRCA) into the four-tool investigation
interface (``read_logs``, ``read_metrics``, ``read_events``, ``list_dependencies``) for eval-only scoring.
Run: ``python scripts/grounded_pager/openrca_slice.py --data_dir /path/to/OpenRCA/Bank --limit 20 --out openrca.jsonl``."""

import argparse
import csv
import hashlib
import json
import math
import re
import sys
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import investigation, scoring, task  # noqa: E402

OPENRCA_REPO = "https://github.com/microsoft/OpenRCA"
OPENRCA_LICENSE = "MIT (code) / CC-BY-NC-4.0 (telemetry and labels)"
OPENRCA_SPLIT = "openrca"
METRICS_PER_SERVICE = 12
LOGS_PER_SERVICE = 8
MAX_LOG_CHARS = 240
# A metric whose whole range is under this share of its magnitude is float noise, not movement.
MIN_RELATIVE_RANGE = 0.01
# Larger telemetry series use day-wide z-scores so 0->1 blips and 1% quantization noise do not outrank real spikes.
ZSCORE_MIN_SAMPLES = 10
ZSCORE_MIN_RELATIVE_RANGE = 0.05
ZSCORE_MIN_RANGE_SHARE = 0.25
SHARP_ZSCORE = 3.0
# A metric that crossed more than this share of its whole range inside the window counts as a sharp move (small series).
SHARP_MOVE_SHARE = 0.5
OVERVIEW_SERVICES = 5
OVERVIEW_COUNT_SLOTS = 2
_ID_COLUMNS = frozenset({"timestamp", "time", "startTime", "cmdb_id", "service", "serviceName", "tc", "itemid", "bomc_id"})


def system_prompt(faults: tuple[str, ...]) -> str:
    """The investigation prompt with the fault list replaced by ``faults``, the cause names of an OpenRCA system."""
    own = ", ".join(task.FAULTS)
    if own not in task.INVESTIGATION_PROMPT:
        raise ValueError("task.INVESTIGATION_PROMPT no longer lists task.FAULTS as one comma-separated run")
    return task.INVESTIGATION_PROMPT.replace(own, ", ".join(faults), 1)


@dataclass(frozen=True)
class OpenRCALine:
    line_id: str
    section: str
    service: str
    text: str


@dataclass(frozen=True)
class OpenRCAIncident:
    """One OpenRCA failure record exposed through the same 4-tool surface as ``Investigation``."""

    item_id: str
    window_start: str
    window_end: str
    alert_service: str
    services: tuple[str, ...]
    edges: tuple[tuple[str, str], ...]
    lines: tuple[OpenRCALine, ...]
    root_service: str
    fault_label: str
    overview: tuple[str, ...] = ()
    faults: tuple[str, ...] = ()

    @classmethod
    def from_row(cls, row: dict) -> "OpenRCAIncident":
        """The incident a ``to_row`` dict describes."""
        return cls(
            item_id=row["id"],
            window_start=row["window_start"],
            window_end=row["window_end"],
            alert_service=row["alert_service"],
            overview=tuple(row.get("overview", ())),
            faults=tuple(row.get("faults", ())),
            services=tuple(row["services"]),
            edges=tuple((caller, callee) for caller, callee in row["edges"]),
            lines=tuple(OpenRCALine(**line) for line in row["lines"]),
            root_service=row["root_service"],
            fault_label=row["fault_family"],
        )

    def opening(self) -> str:
        return (
            f'INCIDENT: alert "{self.alert_service} anomaly detected" fired at {self.window_end}\n'
            f"WINDOW: {self.window_start} to {self.window_end}\n"
            f"SERVICES: {', '.join(self.services)}"
            + (f"\nMETRICS THAT MOVED OVER HALF THEIR RANGE: {'; '.join(self.overview)}" if self.overview else "")
        )

    def answer(self, query: str, service: str) -> str:
        sections = {item.name: item.section for item in investigation.QUERIES}
        section = sections.get(query)
        if section is None:
            raise ValueError(f"unknown query {query!r}; QUERIES lists the supported ones")
        if service not in self.services:
            return f"no service named {service!r}; the services are: {', '.join(self.services)}"
        if section == investigation.NEIGHBOURS:
            callees = sorted({callee for caller, callee in self.edges if caller == service})
            callers = sorted({caller for caller, callee in self.edges if callee == service})
            return (
                f"{service} calls: {', '.join(callees) or 'nothing'}\n"
                f"{service} is called by: {', '.join(callers) or 'nothing'}"
            )
        matched = [line.text for line in self.lines if line.section == section and line.service == service]
        return "\n".join(matched) or f"no {section.lower()} recorded for {service} in the window"

    def to_row(self) -> dict:
        topology = json.dumps([self.services, self.edges])
        return {
            "id": self.item_id,
            "split": OPENRCA_SPLIT,
            "source": OPENRCA_REPO,
            "license": OPENRCA_LICENSE,
            "prompt": [{"role": "user", "content": "\n".join([self.opening(), *(line.text for line in self.lines)])}],
            "answer": f"{self.root_service}|{self.fault_label}",
            "root_service": self.root_service,
            "fault_family": self.fault_label,
            "gold_evidence": [],
            "topology_hash": hashlib.sha256(topology.encode()).hexdigest()[:16],
            "window_start": self.window_start,
            "window_end": self.window_end,
            "alert_service": self.alert_service,
            "overview": list(self.overview),
            "faults": list(self.faults),
            "system_prompt": system_prompt(self.faults),
            "n_services": len(self.services),
            "n_lines": len(self.lines),
            "services": list(self.services),
            "edges": [list(edge) for edge in self.edges],
            "lines": [
                {"line_id": line.line_id, "section": line.section, "service": line.service, "text": line.text}
                for line in self.lines
            ],
        }


@dataclass
class _Window:
    """The telemetry of one time window: metric series, log lines and span ownership, keyed by service."""

    start: int
    end: int
    metrics: dict[tuple[str, str, str], list[tuple[int, float]]] = field(default_factory=lambda: defaultdict(list))
    metric_days: dict[tuple[str, str, str], dict[str, int]] = field(
        default_factory=lambda: defaultdict(lambda: defaultdict(int))
    )
    logs: dict[str, list[tuple[int, str]]] = field(default_factory=lambda: defaultdict(list))
    span_service: dict[str, str] = field(default_factory=dict)
    span_parent: dict[str, str] = field(default_factory=dict)
    direct_edges: set[tuple[str, str]] = field(default_factory=set)

    def edges(self) -> list[tuple[str, str]]:
        found = set(self.direct_edges)
        for span, parent in self.span_parent.items():
            caller, callee = self.span_service.get(parent), self.span_service[span]
            if caller is not None and caller != callee:
                found.add((caller, callee))
        return sorted(found)


def _normalize_service(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw.strip().lower()).strip("_")
    return cleaned or "unknown_svc"


def _normalize_fault(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "_", raw.strip().lower()).strip("_")
    return cleaned or "unknown_fault"


def _parse_ts(raw: str) -> int:
    text = raw.strip()
    try:
        value = int(float(text))
    except ValueError:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if parsed.tzinfo is None:
            parsed = parsed.replace(tzinfo=UTC)
        return int(parsed.timestamp())
    return value // 1000 if value > 10_000_000_000 else value


def _format_ts(epoch: int) -> str:
    return datetime.fromtimestamp(epoch, tz=UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _format_value(value: float) -> str:
    return f"{value:.4g}"


def _iter_csv_rows(paths: list[Path]) -> Iterator[dict[str, str]]:
    for path in sorted(paths):
        with path.open(encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle)


def _load_records(data_dir: Path) -> list[dict[str, str]]:
    record_path = data_dir / "record.csv"
    if not record_path.is_file():
        raise FileNotFoundError(f"OpenRCA record.csv not found under {data_dir}")
    return list(_iter_csv_rows([record_path]))


def _record_ts(record: dict[str, str], where: str) -> int:
    raw = record.get("timestamp") or record.get("time") or record.get("datetime") or ""
    if not raw:
        raise ValueError(f"{where} has no timestamp")
    return _parse_ts(raw)


def _record_fault(record: dict[str, str]) -> str:
    return _normalize_fault(record.get("reason") or record.get("fault_type") or record.get("anomaly_type") or "fault")


def _metric_points(row: dict[str, str]) -> Iterator[tuple[str, str, str, float]]:
    """``(service, kpi, item_id, value)`` of one metric row, in long (``kpi_name``/``name``, ``value``) or wide layout."""
    service = _normalize_service(
        row.get("cmdb_id") or row.get("service") or row.get("serviceName") or row.get("tc") or "unknown"
    )
    item_id = (row.get("itemid") or "").strip()
    if "value" in row or "kpi_name" in row or "metric" in row or "name" in row:
        pairs = [(row.get("kpi_name") or row.get("name") or row.get("metric") or "kpi", row.get("value") or "")]
    else:
        pairs = [(column, value or "") for column, value in row.items() if column not in _ID_COLUMNS]
    for name, raw in pairs:
        try:
            value = float(raw)
        except ValueError:
            continue
        if math.isfinite(value):
            yield service, _normalize_service(name), item_id, value


@dataclass
class _MetricStats:
    """Running min, max and Welford mean/M2 for one ``(service, metric, item_id)`` over one telemetry day."""

    low: float
    high: float
    count: int = 0
    mean: float = 0.0
    m2: float = 0.0

    def update(self, value: float) -> None:
        if value < self.low:
            self.low = value
        if value > self.high:
            self.high = value
        self.count += 1
        delta = value - self.mean
        self.mean += delta / self.count
        self.m2 += delta * (value - self.mean)

    @property
    def std(self) -> float:
        return math.sqrt(self.m2 / (self.count - 1)) if self.count > 1 else 0.0


def _collect_telemetry(
    data_dir: Path, windows: dict[int, _Window], window_seconds: int
) -> dict[str, dict[tuple[str, str, str], _MetricStats]]:
    """Fills ``windows`` (keyed by window start) from every telemetry file in one pass each, and returns each
    metric's day-wide range and Welford moments keyed by telemetry day directory."""
    telemetry_root = data_dir / "telemetry"
    if not telemetry_root.is_dir():
        raise FileNotFoundError(f"OpenRCA telemetry/ directory not found under {data_dir}")

    def window_of(raw_ts: str) -> _Window | None:
        return windows.get(_parse_ts(raw_ts) // window_seconds * window_seconds) if raw_ts else None

    stats_by_day: dict[str, dict[tuple[str, str, str], _MetricStats]] = {}
    day_dirs = sorted(path for path in telemetry_root.iterdir() if path.is_dir())
    for day_dir in day_dirs:
        day_name = day_dir.name
        day_stats: dict[tuple[str, str, str], _MetricStats] = {}
        stats_by_day[day_name] = day_stats
        for row in _iter_csv_rows(list(day_dir.glob("metric/*.csv"))):
            raw_ts = row.get("timestamp") or row.get("time") or row.get("startTime") or ""
            if not raw_ts:
                continue
            ts = _parse_ts(raw_ts)
            window = windows.get(ts // window_seconds * window_seconds)
            for service, name, item_id, value in _metric_points(row):
                key = (service, name, item_id)
                entry = day_stats.get(key)
                if entry is None:
                    entry = _MetricStats(low=value, high=value)
                    day_stats[key] = entry
                entry.update(value)
                if window is not None:
                    window.metrics[key].append((ts, value))
                    window.metric_days[key][day_name] += 1
        for row in _iter_csv_rows(list(day_dir.glob("log/*.csv"))):
            raw_ts = row.get("timestamp") or row.get("time") or ""
            window = window_of(raw_ts)
            message = (row.get("value") or row.get("message") or row.get("log") or "").strip()
            if window is not None and message:
                service = _normalize_service(row.get("cmdb_id") or row.get("service") or "unknown")
                window.logs[service].append((_parse_ts(raw_ts), message))
        for row in _iter_csv_rows(list(day_dir.glob("trace/*.csv"))):
            window = window_of(row.get("timestamp") or row.get("start_time") or row.get("startTime") or "")
            span = (row.get("span_id") or row.get("id") or "").strip()
            service = _normalize_service(row.get("cmdb_id") or row.get("service") or row.get("serviceName") or "")
            if window is not None and span and service != "unknown_svc":
                window.span_service[span] = service
                parent = (row.get("parent_span") or row.get("parent_id") or row.get("pid") or "").strip()
                if parent:
                    window.span_parent[span] = parent
                downstream = _normalize_service(row.get("dsName") or "")
                if downstream != "unknown_svc" and downstream != service:
                    window.direct_edges.add((service, downstream))
    return stats_by_day


def _metric_moves(
    window: _Window, service: str, stats: dict[str, dict[tuple[str, str, str], _MetricStats]]
) -> list[tuple[float, bool, str, float, float]]:
    """The service's metrics as ``(-magnitude, is_sharp, name, first, extreme)``, sharpest anomaly first. Large
    telemetry series use per-day z-scores (filtering tiny quantization and binary 0/1 blips); multi-instance KPIs
    sharing a name via distinct ``itemid``s are evaluated independently and reduced to the sharpest instance."""
    best_by_name: dict[str, tuple[float, bool, str, float, float]] = {}
    for key, series in window.metrics.items():
        owner, name, _ = key
        if owner != service:
            continue
        day_counts = window.metric_days[key]
        day_name = max(day_counts, key=day_counts.__getitem__)
        entry = stats[day_name][key]
        span = entry.high - entry.low
        scale = max(abs(entry.high), abs(entry.low))
        ordered = sorted(series)
        first = ordered[0][1]
        if entry.count >= ZSCORE_MIN_SAMPLES:
            if span <= ZSCORE_MIN_RELATIVE_RANGE * scale:
                continue
            if entry.low == 0.0 and entry.high <= 1.0 and all(val in (0.0, 1.0) for _, val in ordered):
                continue
            std = entry.std
            if std <= 1e-9:
                continue
            extreme = max(
                (val for _, val in ordered),
                key=lambda val: (abs(val - entry.mean), abs(val - first)),
            )
            share = abs(extreme - first) / span
            if share < ZSCORE_MIN_RANGE_SHARE:
                continue
            zs = [abs(val - entry.mean) / std for _, val in ordered]
            excess_z = sum(z - SHARP_ZSCORE for z in zs if z > SHARP_ZSCORE)
            magnitude = SHARP_ZSCORE + excess_z if excess_z > 0.0 else max(zs)
            candidate = (-magnitude, magnitude > SHARP_ZSCORE, name, first, extreme)
        else:
            if span <= MIN_RELATIVE_RANGE * scale:
                continue
            extreme = max((val for _, val in ordered), key=lambda val: abs(val - first))
            share = abs(extreme - first) / span
            candidate = (-share, share > SHARP_MOVE_SHARE, name, first, extreme)
        prev = best_by_name.get(name)
        if prev is None or candidate < prev:
            best_by_name[name] = candidate
    return sorted(best_by_name.values())


def _metric_lines(moves: list[tuple[float, bool, str, float, float]], service: str) -> list[str]:
    return [
        f"{service} {name} {_format_value(first)} -> {_format_value(extreme)}"
        for _, _, name, first, extreme in moves[:METRICS_PER_SERVICE]
    ]


def _overview(moves: dict[str, list[tuple[float, bool, str, float, float]]]) -> tuple[str, ...]:
    """The ``OVERVIEW_SERVICES`` services with the sharpest anomalies: the top ``OVERVIEW_COUNT_SLOTS`` by count of
    sharp moves plus remaining slots filled by peak single-metric anomaly score so single-KPI components are not
    crowded out by high-KPI hosts. Each entry reads ``<service> <sharp> of <metrics>``."""
    sharp = {service: sum(is_sharp for _, is_sharp, *_ in ranked) for service, ranked in moves.items()}
    top_score = {service: sum(-score for score, *_ in ranked[:OVERVIEW_SERVICES]) for service, ranked in moves.items()}
    peak_score = {service: (-ranked[0][0] if ranked else 0.0) for service, ranked in moves.items()}
    by_count = sorted(
        (service for service in sharp if sharp[service]),
        key=lambda service: (-sharp[service], -top_score[service], service),
    )
    by_peak = sorted(
        (service for service in sharp if sharp[service]),
        key=lambda service: (-peak_score[service], -sharp[service], service),
    )
    chosen: list[str] = list(by_count[:OVERVIEW_COUNT_SLOTS])
    for service in (*by_peak, *by_count[OVERVIEW_COUNT_SLOTS:]):
        if service not in chosen and len(chosen) < OVERVIEW_SERVICES:
            chosen.append(service)
    return tuple(f"{service} {sharp[service]} of {len(moves[service])}" for service in chosen)


def _log_lines(window: _Window, service: str) -> list[str]:
    latest = sorted(window.logs.get(service, ()))[-LOGS_PER_SERVICE:]
    return [f"{_format_ts(ts)} {service} {message[:MAX_LOG_CHARS]}" for ts, message in latest]


def _build_incident(
    system: str,
    index: int,
    record: dict[str, str],
    window: _Window,
    stats: dict[str, dict[tuple[str, str, str], _MetricStats]],
    faults: tuple[str, ...],
) -> OpenRCAIncident | None:
    """The incident of one record, or ``None`` when its window holds no telemetry of the root service. Nothing shown
    to the model is chosen with the record's answer: every service gets the same line budget."""
    root = _normalize_service(record.get("component") or record.get("cmdb_id") or record.get("service") or "unknown")
    fault = _record_fault(record)
    edges = window.edges()
    services = sorted(
        {service for service, _, _ in window.metrics}
        | set(window.logs)
        | {service for edge in edges for service in edge}
    )
    if root not in services:
        return None
    callees = {callee for _, callee in edges}
    entries = sorted({caller for caller, _ in edges} - callees)
    moves = {service: _metric_moves(window, service, stats) for service in services}
    numbered: list[OpenRCALine] = []
    for section, lines_of in (
        ("METRICS", lambda name: _metric_lines(moves[name], name)),
        ("LOGS", lambda name: _log_lines(window, name)),
    ):
        for service in services:
            for text in lines_of(service):
                line_id = f"L{len(numbered) + 1:03d}"
                numbered.append(OpenRCALine(line_id, section, service, f"{line_id} {text}"))
    digest = hashlib.sha256(f"{system}:{index}:{window.start}:{root}".encode()).hexdigest()[:8]
    return OpenRCAIncident(
        item_id=f"openrca-{_normalize_service(system)}-{index}-{digest}",
        window_start=_format_ts(window.start),
        window_end=_format_ts(window.end),
        alert_service=entries[0] if entries else services[0],
        services=tuple(services),
        edges=tuple(edges),
        lines=tuple(numbered),
        root_service=root,
        fault_label=fault,
        overview=_overview(moves),
        faults=faults,
    )


def build_slice(data_dir: Path, limit: int = 20, window_seconds: int = 1800) -> list[OpenRCAIncident]:
    """Up to ``limit`` incidents from an OpenRCA system directory, in record order. An incident's window is the
    ``window_seconds`` block of the clock that holds the failure, as OpenRCA states its tasks; a record whose window
    has no telemetry of its root service under ``data_dir`` is passed over."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    records = _load_records(data_dir)
    starts = [
        _record_ts(record, f"record {index} in {data_dir / 'record.csv'}") // window_seconds * window_seconds
        for index, record in enumerate(records)
    ]
    windows = {start: _Window(start, start + window_seconds) for start in starts}
    spread = _collect_telemetry(data_dir, windows, window_seconds)
    faults = tuple(sorted({_record_fault(record) for record in records}))
    incidents = []
    for index, (record, start) in enumerate(zip(records, starts, strict=True)):
        incident = _build_incident(data_dir.name, index, record, windows[start], spread, faults)
        if incident is not None:
            incidents.append(incident)
    return incidents[:limit]


def names_root_service(episode: dict) -> bool:
    """Whether a finished eval episode's last reply boxes the incident's root service, whatever fault it names.
    OpenRCA's reasons are not this project's fault names, so the service half is the comparable score."""
    reply = next((m["content"] for m in reversed(episode["messages"]) if m["role"] == "assistant"), "") or ""
    item = {"answer": f"{episode['info']['root_service']}|"}
    return scoring.service_acc(item, scoring.parse_completion(reply))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=Path, required=True, help="OpenRCA system directory holding record.csv.")
    parser.add_argument("--limit", type=int, default=20)
    parser.add_argument("--window_seconds", type=int, default=1800)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    incidents = build_slice(args.data_dir, limit=args.limit, window_seconds=args.window_seconds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(inc.to_row()) + "\n" for inc in incidents), encoding="utf-8")
    print(f"wrote {len(incidents)} OpenRCA investigation rows to {args.out}")


if __name__ == "__main__":
    main()
