"""Adapter converting a slice of the OpenRCA benchmark (Microsoft/OpenRCA) into the four-tool investigation
interface (``read_logs``, ``read_metrics``, ``read_events``, ``list_dependencies``) for eval-only scoring.
Run: ``python scripts/grounded_pager/openrca_slice.py --data_dir /path/to/OpenRCA/Bank --limit 20 --out openrca.jsonl``."""

import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import investigation  # noqa: E402

OPENRCA_REPO = "https://github.com/microsoft/OpenRCA"
OPENRCA_LICENSE = "MIT (code) / CC-BY-SA-4.0 (telemetry)"
MAX_LINES_PER_SECTION = 40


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

    def opening(self) -> str:
        return (
            f'INCIDENT: alert "{self.alert_service} anomaly detected" fired at {self.window_end}\n'
            f"WINDOW: {self.window_start} to {self.window_end}\n"
            f"SERVICES: {', '.join(self.services)}"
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
        return {
            "id": self.item_id,
            "split": "openrca",
            "source": OPENRCA_REPO,
            "license": OPENRCA_LICENSE,
            "prompt": self.opening(),
            "answer": f"{self.root_service}|{self.fault_label}",
            "root_service": self.root_service,
            "fault_family": self.fault_label,
            "n_services": len(self.services),
            "n_lines": len(self.lines),
            "services": list(self.services),
            "edges": [list(edge) for edge in self.edges],
            "lines": [
                {"line_id": line.line_id, "section": line.section, "service": line.service, "text": line.text}
                for line in self.lines
            ],
        }


def _normalize_service(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw.strip().lower()).strip("_")
    return cleaned or "unknown_svc"


def _normalize_fault(raw: str) -> str:
    cleaned = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in raw.strip().lower()).strip("_")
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


def _read_csv_rows(paths: list[Path]) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    for path in sorted(paths):
        with path.open(encoding="utf-8", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    return rows


def _load_records(data_dir: Path) -> list[dict[str, str]]:
    record_path = data_dir / "record.csv"
    if not record_path.is_file():
        raise FileNotFoundError(f"OpenRCA record.csv not found under {data_dir}")
    return _read_csv_rows([record_path])


def _collect_window_telemetry(
    data_dir: Path, start_ts: int, end_ts: int
) -> tuple[list[tuple[int, str, str]], list[tuple[str, str, str, str, str]], list[tuple[str, str]]]:
    telemetry_root = data_dir / "telemetry"
    if not telemetry_root.is_dir():
        raise FileNotFoundError(f"OpenRCA telemetry/ directory not found under {data_dir}")

    logs: list[tuple[int, str, str]] = []
    for row in _read_csv_rows(list(telemetry_root.glob("*/log/*.csv"))):
        ts_raw = row.get("timestamp") or row.get("time") or ""
        if not ts_raw:
            continue
        ts = _parse_ts(ts_raw)
        if start_ts <= ts <= end_ts:
            svc = _normalize_service(row.get("cmdb_id") or row.get("service") or "unknown")
            msg = (row.get("value") or row.get("message") or row.get("log") or "").strip()
            if msg:
                logs.append((ts, svc, msg))

    metrics_by_key: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    for row in _read_csv_rows(list(telemetry_root.glob("*/metric/*.csv"))):
        ts_raw = row.get("timestamp") or row.get("time") or ""
        if not ts_raw:
            continue
        ts = _parse_ts(ts_raw)
        if start_ts <= ts <= end_ts:
            svc = _normalize_service(row.get("cmdb_id") or row.get("service") or row.get("tc") or "unknown")
            if "value" in row or "kpi_name" in row or "metric" in row:
                name = _normalize_service(row.get("kpi_name") or row.get("metric") or "kpi")
                val = (row.get("value") or "").strip()
                if val:
                    metrics_by_key[(svc, name)].append((ts, val))
            else:
                for col, raw_val in row.items():
                    if col in {"timestamp", "time", "cmdb_id", "service", "tc"}:
                        continue
                    val = (raw_val or "").strip()
                    if val:
                        metrics_by_key[(svc, _normalize_service(col))].append((ts, val))

    metrics: list[tuple[str, str, str, str, str]] = []
    for (svc, name), series in sorted(metrics_by_key.items()):
        series.sort(key=lambda item: item[0])
        metrics.append((svc, name, series[0][1], series[-1][1], ""))

    edges_set: set[tuple[str, str]] = set()
    span_svc: dict[str, str] = {}
    trace_rows = _read_csv_rows(list(telemetry_root.glob("*/trace/*.csv")))
    for row in trace_rows:
        ts_raw = row.get("timestamp") or row.get("start_time") or ""
        if ts_raw and not (start_ts <= _parse_ts(ts_raw) <= end_ts):
            continue
        span_id = (row.get("span_id") or "").strip()
        svc = _normalize_service(row.get("cmdb_id") or row.get("service") or "")
        if span_id and svc != "unknown_svc":
            span_svc[span_id] = svc
    for row in trace_rows:
        parent = (row.get("parent_span") or row.get("parent_id") or "").strip()
        child = (row.get("span_id") or "").strip()
        if parent in span_svc and child in span_svc and span_svc[parent] != span_svc[child]:
            edges_set.add((span_svc[parent], span_svc[child]))

    return sorted(logs), metrics, sorted(edges_set)


def build_slice(data_dir: Path, limit: int = 20, window_seconds: int = 1800) -> list[OpenRCAIncident]:
    """Convert up to ``limit`` records from an OpenRCA system directory into ``OpenRCAIncident`` objects."""
    if limit < 1:
        raise ValueError(f"limit must be >= 1, got {limit}")
    records = _load_records(data_dir)[:limit]
    incidents: list[OpenRCAIncident] = []
    for index, rec in enumerate(records):
        ts_raw = rec.get("timestamp") or rec.get("time") or rec.get("datetime") or ""
        if not ts_raw:
            raise ValueError(f"record {index} in {data_dir / 'record.csv'} has no timestamp")
        end_ts = _parse_ts(ts_raw)
        start_ts = end_ts - window_seconds
        root_svc = _normalize_service(rec.get("component") or rec.get("cmdb_id") or rec.get("service") or "unknown")
        fault_label = _normalize_fault(rec.get("reason") or rec.get("fault_type") or rec.get("anomaly_type") or "fault")
        logs, metrics, edges = _collect_window_telemetry(data_dir, start_ts, end_ts)

        services_set = {root_svc}
        services_set.update(svc for _, svc, _ in logs)
        services_set.update(svc for svc, *_ in metrics)
        services_set.update(svc for edge in edges for svc in edge)
        services = tuple(sorted(services_set))

        callers = [caller for caller, callee in edges if callee == root_svc]
        alert_service = callers[0] if callers else services[0]

        selected_metrics = sorted(
            metrics,
            key=lambda item: (item[0] not in {root_svc, alert_service}, item[0], item[1]),
        )[:MAX_LINES_PER_SECTION]
        selected_metrics.sort(key=lambda item: (item[0], item[1]))
        selected_logs = sorted(
            logs,
            key=lambda item: (item[1] not in {root_svc, alert_service}, item[0], item[1]),
        )[:MAX_LINES_PER_SECTION]
        selected_logs.sort(key=lambda item: (item[0], item[1]))

        numbered: list[OpenRCALine] = []
        line_num = 1
        for svc, name, before, after, unit in selected_metrics:
            lid = f"L{line_num:03d}"
            line_num += 1
            suffix = f" {unit}".rstrip()
            numbered.append(OpenRCALine(lid, "METRICS", svc, f"{lid} {svc} {name} {before} -> {after}{suffix}"))
        for ts, svc, msg in selected_logs:
            lid = f"L{line_num:03d}"
            line_num += 1
            numbered.append(OpenRCALine(lid, "LOGS", svc, f"{lid} {_format_ts(ts)} {svc} {msg}"))

        digest = hashlib.sha256(f"{data_dir.name}:{index}:{end_ts}:{root_svc}".encode()).hexdigest()[:8]
        incidents.append(
            OpenRCAIncident(
                item_id=f"openrca-{_normalize_service(data_dir.name)}-{index}-{digest}",
                window_start=_format_ts(start_ts),
                window_end=_format_ts(end_ts),
                alert_service=alert_service,
                services=services,
                edges=tuple(edges),
                lines=tuple(numbered),
                root_service=root_svc,
                fault_label=fault_label,
            )
        )
    return incidents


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
