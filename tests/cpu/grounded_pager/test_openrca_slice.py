"""Pure-Python tests for the OpenRCA real-telemetry four-tool adapter."""

import csv
import json
from pathlib import Path

import pytest

from scripts.grounded_pager import injection_scan, investigation_eval_local, openrca_slice, task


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
            {
                "log_id": "1",
                "timestamp": "1614840900",
                "cmdb_id": "apache02",
                "log_name": "err",
                "value": "worker busy",
            },
            {
                "log_id": "2",
                "timestamp": "1614840950",
                "cmdb_id": "tomcat01",
                "log_name": "warn",
                "value": "slow backend",
            },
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
            {
                "timestamp": "1614840910000",
                "cmdb_id": "tomcat01",
                "parent_id": "",
                "span_id": "s1",
                "trace_id": "t1",
                "duration": "900",
            },
            {
                "timestamp": "1614840915000",
                "cmdb_id": "apache02",
                "parent_id": "s1",
                "span_id": "s2",
                "trace_id": "t1",
                "duration": "850",
            },
        ],
    )
    incidents = openrca_slice.build_slice(sys_dir, limit=5, window_seconds=900)
    assert len(incidents) == 1
    inc = incidents[0]
    assert inc.root_service == "apache02"
    assert inc.alert_service == "tomcat01"
    assert "mrt 12 -> 850" in inc.answer("read_metrics", "apache02")
    assert "worker busy" in inc.answer("read_logs", "apache02")
    assert "tomcat01 calls: apache02" in inc.answer("list_dependencies", "tomcat01")


def _make_busy_fixture(root: Path) -> Path:
    """Two services with the same telemetry volume, far more than the per-service line budget; ``db`` is the root."""
    sys_dir = root / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [
            {"timestamp": "1700001700", "component": "db", "reason": "high CPU usage"},
            {"timestamp": "1700009000", "component": "db", "reason": "high CPU usage"},
        ],
    )
    day = sys_dir / "telemetry" / "2023_11_14"
    logs, metrics = [], []
    for service in ("db", "web"):
        for step in range(30):
            ts = str(1700001000 + step * 20)
            logs.append({"timestamp": ts, "cmdb_id": service, "value": f"{service} line {step}"})
            for kpi in range(12):
                value = str(step * (kpi + 1))
                metrics.append({"timestamp": ts, "cmdb_id": service, "kpi_name": f"kpi{kpi:02d}", "value": value})
    _write_csv(day / "log" / "logs.csv", ["timestamp", "cmdb_id", "value"], logs)
    _write_csv(day / "metric" / "metrics.csv", ["timestamp", "cmdb_id", "kpi_name", "value"], metrics)
    return sys_dir


def test_every_service_gets_the_same_line_budget(tmp_path: Path) -> None:
    (inc,) = openrca_slice.build_slice(_make_busy_fixture(tmp_path), window_seconds=900)
    assert inc.root_service == "db" and inc.alert_service == "db"
    for section, budget in (("METRICS", openrca_slice.METRICS_PER_SERVICE), ("LOGS", openrca_slice.LOGS_PER_SERVICE)):
        per_service = {
            service: sum(line.section == section and line.service == service for line in inc.lines)
            for service in inc.services
        }
        assert per_service == {"db": budget, "web": budget}
    assert "web line 29" in inc.answer("read_logs", "web") and "web line 21" not in inc.answer("read_logs", "web")


def test_a_record_without_telemetry_in_its_window_is_passed_over(tmp_path: Path) -> None:
    incidents = openrca_slice.build_slice(_make_busy_fixture(tmp_path), window_seconds=900)
    assert [inc.window_start for inc in incidents] == ["2023-11-14T22:30:00Z"]


def test_a_row_rebuilds_the_same_incident(tmp_path: Path) -> None:
    (inc,) = openrca_slice.build_slice(_make_openrca_fixture(tmp_path), window_seconds=900)
    row = json.loads(json.dumps(inc.to_row()))
    assert openrca_slice.OpenRCAIncident.from_row(row) == inc
    assert row["gold_evidence"] == [] and row["answer"] == "payment_db|oom"


def test_rows_run_through_the_investigation_eval(tmp_path: Path) -> None:
    (inc,) = openrca_slice.build_slice(_make_openrca_fixture(tmp_path), window_seconds=900)
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(json.dumps(inc.to_row()) + "\n", encoding="utf-8")
    records, source = investigation_eval_local.load_openrca_records(rows_file)
    assert source["n"] == 1 and source["source"] == openrca_slice.OPENRCA_REPO

    def responder(conversation, tools, seed, turn):
        if turn == 0:
            call = {"name": "read_logs", "arguments": {"service": "payment_db"}}
            return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"
        return "ROOT_CAUSE: \\boxed{payment_db|memory_leak_oom}\nEVIDENCE: L002\nWHY: The line shows it."

    (episode,) = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", responder), records, split="openrca", seed=0
    )
    tool_reply = next(message for message in episode["messages"] if message["role"] == "tool")
    assert "OutOfMemoryError" in tool_reply["content"]
    scores = episode["info"]["pager_scores"]
    assert scores["exact_acc"] == 0.0 and scores["grounded_correct"] == 0.0
    assert openrca_slice.names_root_service(episode)
    wrong = {**episode, "info": {**episode["info"], "root_service": "checkout_api"}}
    assert not openrca_slice.names_root_service(wrong)
    assert episode["info"]["root_service"] == "payment_db"


def test_the_openrca_split_and_its_rows_file_come_together(tmp_path: Path) -> None:
    base = ["--model", "m", "--out", str(tmp_path)]
    with pytest.raises(SystemExit):
        investigation_eval_local.parse_args([*base, "--splits", "openrca"])
    with pytest.raises(SystemExit):
        investigation_eval_local.parse_args(
            [*base, "--splits", "test", "--openrca_rows", str(tmp_path / "rows.jsonl")]
        )


def test_the_overview_ranks_services_by_sharp_metric_moves_without_the_answer(tmp_path: Path) -> None:
    """``web`` has more metrics crossing half their range than the root ``db``, so it leads the overview."""
    sys_dir = tmp_path / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1700001700", "component": "db", "reason": "high CPU usage"}],
    )
    rows = []
    for service, sharp in (("db", 1), ("web", 3), ("cache", 0)):
        for kpi in range(4):
            high = "100" if kpi < sharp else "55"
            rows += [
                {"timestamp": "1699990000", "cmdb_id": service, "kpi_name": f"kpi{kpi}", "value": "0"},
                {"timestamp": "1699990100", "cmdb_id": service, "kpi_name": f"kpi{kpi}", "value": "100"},
                {"timestamp": "1700001000", "cmdb_id": service, "kpi_name": f"kpi{kpi}", "value": "40"},
                {"timestamp": "1700001500", "cmdb_id": service, "kpi_name": f"kpi{kpi}", "value": high},
            ]
    _write_csv(
        sys_dir / "telemetry" / "2023_11_14" / "metric" / "m.csv", ["timestamp", "cmdb_id", "kpi_name", "value"], rows
    )
    (inc,) = openrca_slice.build_slice(sys_dir, window_seconds=900)
    assert inc.overview == ("web 3 of 4", "db 1 of 4")
    assert inc.opening().splitlines()[-1] == "METRICS THAT MOVED OVER HALF THEIR RANGE: web 3 of 4; db 1 of 4"
    assert openrca_slice.OpenRCAIncident.from_row(json.loads(json.dumps(inc.to_row()))) == inc


def test_rows_carry_the_systems_cause_names_in_their_own_prompt(tmp_path: Path) -> None:
    sys_dir = _make_busy_fixture(tmp_path)
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [
            {"timestamp": "1700001700", "component": "db", "reason": "JVM Out of Memory (OOM) Heap"},
            {"timestamp": "1700009000", "component": "db", "reason": "high disk I/O read usage"},
        ],
    )
    (inc,) = openrca_slice.build_slice(sys_dir, window_seconds=900)
    assert inc.faults == ("high_disk_i_o_read_usage", "jvm_out_of_memory_oom_heap")
    row = inc.to_row()
    assert row["answer"] == "db|jvm_out_of_memory_oom_heap"
    assert "<fault> is one of: high_disk_i_o_read_usage, jvm_out_of_memory_oom_heap.\n" in row["system_prompt"]
    assert not any(fault in row["system_prompt"] for fault in task.FAULTS)
    rows_file = tmp_path / "rows.jsonl"
    rows_file.write_text(json.dumps(row) + "\n", encoding="utf-8")
    records, _ = investigation_eval_local.load_openrca_records(rows_file)
    reply = "ROOT_CAUSE: \\boxed{db|jvm_out_of_memory_oom_heap}\nEVIDENCE: L001\nWHY: The line shows it."
    (episode,) = investigation_eval_local.run_split_seed(
        investigation_eval_local.MockAgentBackend("scripted", lambda *_: reply), records, split="openrca", seed=0
    )
    assert episode["messages"][0]["content"] == row["system_prompt"]
    assert episode["info"]["pager_scores"]["exact_acc"] == 1.0


def test_openrca_telecom_schema_names_and_direct_edges(tmp_path: Path) -> None:
    sys_dir = tmp_path / "Telecom"
    _write_csv(
        sys_dir / "record.csv",
        ["level", "reason", "component", "timestamp", "datetime"],
        [{"level": "service", "reason": "CPU fault", "component": "docker_003", "timestamp": "1586535000", "datetime": "2020-04-11"}],
    )
    day = sys_dir / "telemetry" / "2020_04_11"
    _write_csv(
        day / "metric" / "metric_container.csv",
        ["itemid", "name", "bomc_id", "timestamp", "value", "cmdb_id"],
        [
            {"itemid": "1", "name": "cpu_util", "bomc_id": "Z1", "timestamp": "1586534500000", "value": "12.0", "cmdb_id": "docker_003"},
            {"itemid": "1", "name": "cpu_util", "bomc_id": "Z1", "timestamp": "1586535100000", "value": "98.5", "cmdb_id": "docker_003"},
        ],
    )
    _write_csv(
        day / "trace" / "trace_span.csv",
        ["callType", "startTime", "elapsedTime", "success", "traceId", "id", "pid", "cmdb_id", "dsName", "serviceName"],
        [
            {"callType": "JDBC", "startTime": "1586534800000", "elapsedTime": "5.0", "success": "True", "traceId": "t1", "id": "s1", "pid": "", "cmdb_id": "docker_003", "dsName": "db_003", "serviceName": ""},
        ],
    )
    (inc,) = openrca_slice.build_slice(sys_dir, limit=5, window_seconds=1800)
    assert inc.root_service == "docker_003" and inc.fault_label == "cpu_fault"
    assert "cpu_util 12 -> 98.5" in inc.answer("read_metrics", "docker_003")
    assert "docker_003 calls: db_003" in inc.answer("list_dependencies", "docker_003")


def test_sustained_anomaly_outranks_single_tick_blip(tmp_path: Path) -> None:
    """A sustained multi-tick fault must outrank a one-tick rare blip whose single-point z-score is higher."""
    sys_dir = tmp_path / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1700003000", "component": "app01", "reason": "high CPU usage"}],
    )
    rows = []
    # 120 baseline ticks outside the window (1700002800..1700004600) plus 10 ticks inside it.
    for tick in range(120):
        ts = str(1699900000 + tick * 60)
        rows.append({"timestamp": ts, "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "10.0"})
        rows.append({"timestamp": ts, "cmdb_id": "app01", "kpi_name": "disk_blip", "value": "0.0"})
        rows.append({"timestamp": ts, "cmdb_id": "noisy01", "kpi_name": "rare_blip", "value": "0.0"})
    for tick in range(10):
        ts = str(1700002900 + tick * 60)
        cpu = "95.0" if 2 <= tick <= 7 else "10.0"
        blip = "0.01" if tick == 5 else "0.0"
        rows.append({"timestamp": ts, "cmdb_id": "app01", "kpi_name": "cpu_util", "value": cpu})
        rows.append({"timestamp": ts, "cmdb_id": "app01", "kpi_name": "disk_blip", "value": blip})
        rows.append({"timestamp": ts, "cmdb_id": "noisy01", "kpi_name": "rare_blip", "value": blip})
    _write_csv(
        sys_dir / "telemetry" / "2023_11_14" / "metric" / "m.csv",
        ["timestamp", "cmdb_id", "kpi_name", "value"],
        rows,
    )
    (inc,) = openrca_slice.build_slice(sys_dir, window_seconds=1800)
    app_metrics = inc.answer("read_metrics", "app01").splitlines()
    assert "cpu_util" in app_metrics[0]
    assert inc.overview[0].startswith("app01 ")


def test_per_day_stats_isolate_cross_day_baseline_drift(tmp_path: Path) -> None:
    """High variance on a later telemetry day must not mask an anomaly on an earlier day."""
    sys_dir = tmp_path / "Telecom"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1586535000", "component": "docker_003", "reason": "CPU fault"}],
    )
    day1 = []
    for tick in range(100):
        ts = str(1586500000 + tick * 60)
        day1.append({"timestamp": ts, "cmdb_id": "docker_003", "name": "cpu_used", "itemid": "1", "value": "2.0"})
    for tick in range(10):
        ts = str(1586534500 + tick * 60)
        val = "100.0" if 2 <= tick <= 7 else "2.0"
        day1.append({"timestamp": ts, "cmdb_id": "docker_003", "name": "cpu_used", "itemid": "1", "value": val})
    _write_csv(
        sys_dir / "telemetry" / "2020_04_11" / "metric" / "m.csv",
        ["timestamp", "cmdb_id", "name", "itemid", "value"],
        day1,
    )
    day2 = [
        {
            "timestamp": str(1590500000 + tick * 60),
            "cmdb_id": "docker_003",
            "name": "cpu_used",
            "itemid": "1",
            "value": "95.0" if tick % 2 else "5.0",
        }
        for tick in range(400)
    ]
    _write_csv(
        sys_dir / "telemetry" / "2020_05_27" / "metric" / "m.csv",
        ["timestamp", "cmdb_id", "name", "itemid", "value"],
        day2,
    )
    (inc,) = openrca_slice.build_slice(sys_dir, window_seconds=1800)
    assert inc.overview == ("docker_003 1 of 1",)


def test_multi_itemid_metrics_are_evaluated_independently_and_deduplicated(tmp_path: Path) -> None:
    """Multiple itemids sharing one KPI name must not combine into one inflated series or duplicate lines."""
    sys_dir = tmp_path / "Telecom"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1586535000", "component": "docker_003", "reason": "CPU fault"}],
    )
    rows = []
    for tick in range(400):
        ts = str(1586480000 + tick * 60)
        rows.append({"timestamp": ts, "cmdb_id": "docker_003", "name": "cpu_used", "itemid": "c1", "value": "2.0"})
        for disk in range(4):
            rows.append(
                {
                    "timestamp": ts,
                    "cmdb_id": "os_022",
                    "name": "disk_io_util",
                    "itemid": f"d{disk}",
                    "value": "10.0" if tick % 4 else "12.0",
                }
            )
    for tick in range(10):
        ts = str(1586534500 + tick * 60)
        cpu = "100.0" if 2 <= tick <= 7 else "2.0"
        rows.append({"timestamp": ts, "cmdb_id": "docker_003", "name": "cpu_used", "itemid": "c1", "value": cpu})
        for disk in range(4):
            val = "40.0" if 4 <= tick <= 5 else "10.0"
            rows.append(
                {"timestamp": ts, "cmdb_id": "os_022", "name": "disk_io_util", "itemid": f"d{disk}", "value": val}
            )
    _write_csv(
        sys_dir / "telemetry" / "2020_04_11" / "metric" / "m.csv",
        ["timestamp", "cmdb_id", "name", "itemid", "value"],
        rows,
    )
    (inc,) = openrca_slice.build_slice(sys_dir, window_seconds=1800)
    assert inc.overview[0].startswith("docker_003 ")
    os_lines = inc.answer("read_metrics", "os_022").splitlines()
    assert sum("disk_io_util" in line for line in os_lines) == 1


def test_non_finite_metric_values_do_not_poison_stats(tmp_path: Path) -> None:
    """NaN and Inf cells in telemetry CSVs are skipped instead of poisoning day-wide mean and std."""
    sys_dir = tmp_path / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [{"timestamp": "1700003000", "component": "app01", "reason": "high CPU usage"}],
    )
    rows = [
        {"timestamp": str(1699900000 + tick * 60), "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "10.0"}
        for tick in range(40)
    ]
    rows += [
        {"timestamp": "1699905000", "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "NaN"},
        {"timestamp": "1699905060", "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "inf"},
        {"timestamp": "1700002900", "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "10.0"},
        {"timestamp": "1700002960", "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "95.0"},
        {"timestamp": "1700003020", "cmdb_id": "app01", "kpi_name": "cpu_util", "value": "96.0"},
    ]
    _write_csv(
        sys_dir / "telemetry" / "2023_11_14" / "metric" / "m.csv",
        ["timestamp", "cmdb_id", "kpi_name", "value"],
        rows,
    )
    (inc,) = openrca_slice.build_slice(sys_dir, window_seconds=1800)
    assert inc.overview == ("app01 1 of 1",)
    assert "cpu_util 10 -> 96" in inc.answer("read_metrics", "app01")


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
