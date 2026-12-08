"""Pure-Python tests for the OpenRCA real-telemetry four-tool adapter."""

import csv
import json
from pathlib import Path

import pytest

from scripts.grounded_pager import injection_scan, openrca_slice


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def _make_openrca_fixture(root: Path) -> Path:
    sys_dir = root / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1700001800", "component": "payment-db", "reason": "oom"}],
    )
    day = sys_dir / "telemetry" / "2023_11_14"
    _write_csv(
        day / "log" / "logs.csv",
        ["timestamp", "cmdb_id", "value"],
        [
            {"timestamp": "1700001500", "cmdb_id": "payment-db", "value": "OutOfMemoryError in buffer pool"},
            {"timestamp": "1700001600", "cmdb_id": "checkout-api", "value": "upstream timeout calling payment-db"},
            {"timestamp": "1700000000", "cmdb_id": "other-svc", "value": "outside window"},
        ],
    )
    _write_csv(
        day / "metric" / "metrics.csv",
        ["timestamp", "cmdb_id", "kpi_name", "value"],
        [
            {"timestamp": "1700001200", "cmdb_id": "payment-db", "kpi_name": "mem_pct", "value": "55.0"},
            {"timestamp": "1700001750", "cmdb_id": "payment-db", "kpi_name": "mem_pct", "value": "99.4"},
        ],
    )
    _write_csv(
        day / "trace" / "traces.csv",
        ["timestamp", "span_id", "parent_span", "cmdb_id"],
        [
            {"timestamp": "1700001550", "span_id": "s1", "parent_span": "", "cmdb_id": "checkout-api"},
            {"timestamp": "1700001560", "span_id": "s2", "parent_span": "s1", "cmdb_id": "payment-db"},
        ],
    )
    return sys_dir


def test_openrca_slice_exposes_four_tool_interface(tmp_path: Path) -> None:
    sys_dir = _make_openrca_fixture(tmp_path)
    incidents = openrca_slice.build_slice(sys_dir, limit=5, window_seconds=900)
    assert len(incidents) == 1
    inc = incidents[0]
    assert inc.root_service == "payment_db"
    assert inc.fault_label == "oom"
    assert inc.alert_service == "checkout_api"
    assert "INCIDENT: alert" in inc.opening()
    assert "checkout_api calls: payment_db" in inc.answer("list_dependencies", "checkout_api")
    assert "99.4" in inc.answer("read_metrics", "payment_db")
    assert "OutOfMemoryError" in inc.answer("read_logs", "payment_db")
    assert "no events recorded" in inc.answer("read_events", "payment_db")
    assert "outside window" not in inc.answer("read_logs", "other_svc")
    assert "no service named 'missing'" in inc.answer("read_logs", "missing")
    with pytest.raises(ValueError, match="unknown query"):
        inc.answer("bad_tool", "payment_db")


def test_openrca_cli_writes_clean_jsonl(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    sys_dir = _make_openrca_fixture(tmp_path)
    out = tmp_path / "openrca.jsonl"
    monkeypatch.setattr("sys.argv", ["openrca_slice.py", "--data_dir", str(sys_dir), "--out", str(out)])
    openrca_slice.main()
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 1
    assert rows[0]["split"] == "openrca"
    assert rows[0]["answer"] == "payment_db|oom"
    assert injection_scan.scan_row(rows[0]) == []


def test_openrca_bank_float_timestamps_and_metric_app_schema(tmp_path: Path) -> None:
    sys_dir = tmp_path / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1614841020.0", "component": "apache02", "reason": "cpu_spike"}],
    )
    day = sys_dir / "telemetry" / "2021_03_04"
    _write_csv(
        day / "log" / "log_service.csv",
        ["log_id", "timestamp", "cmdb_id", "log_name", "value"],
        [
            {"log_id": "1", "timestamp": "1614840900", "cmdb_id": "apache02", "log_name": "err", "value": "worker busy"},
            {"log_id": "2", "timestamp": "1614840950", "cmdb_id": "tomcat01", "log_name": "warn", "value": "slow backend"},
        ],
    )
    _write_csv(
        day / "metric" / "metric_app.csv",
        ["timestamp", "rr", "sr", "cnt", "mrt", "tc"],
        [
            {"timestamp": "1614840500", "rr": "99.0", "sr": "99.0", "cnt": "10", "mrt": "12.0", "tc": "apache02"},
            {"timestamp": "1614841000", "rr": "45.0", "sr": "45.0", "cnt": "90", "mrt": "850.0", "tc": "apache02"},
        ],
    )
    _write_csv(
        day / "trace" / "trace_span.csv",
        ["timestamp", "cmdb_id", "parent_id", "span_id", "trace_id", "duration"],
        [
            {"timestamp": "1614840910000", "cmdb_id": "tomcat01", "parent_id": "", "span_id": "s1", "trace_id": "t1", "duration": "900"},
            {"timestamp": "1614840915000", "cmdb_id": "apache02", "parent_id": "s1", "span_id": "s2", "trace_id": "t1", "duration": "850"},
        ],
    )
    incidents = openrca_slice.build_slice(sys_dir, limit=5, window_seconds=900)
    assert len(incidents) == 1
    inc = incidents[0]
    assert inc.root_service == "apache02"
    assert inc.alert_service == "tomcat01"
    assert "mrt 12.0 -> 850.0" in inc.answer("read_metrics", "apache02")
    assert "worker busy" in inc.answer("read_logs", "apache02")
    assert "tomcat01 calls: apache02" in inc.answer("list_dependencies", "tomcat01")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
