"""OpenRCA training traces: scripted steps over the overview's services, the record's own answer, and nothing for an
incident whose root the overview does not name."""

import json
from pathlib import Path

import pytest

from scripts.grounded_pager import investigation_sft_data, openrca_slice, openrca_traces
from tests.cpu.grounded_pager.test_openrca_slice import _write_csv


def _rows(tmp_path: Path) -> list[dict]:
    """``db`` (the root) and ``web`` move sharply, ``cache`` does not; a second record's root is ``cache``."""
    sys_dir = tmp_path / "Bank"
    _write_csv(
        sys_dir / "record.csv",
        ["timestamp", "component", "reason"],
        [
            {"timestamp": "1700001700", "component": "db", "reason": "high CPU usage"},
            {"timestamp": "1700001750", "component": "cache", "reason": "network latency"},
        ],
    )
    metrics = []
    for service, sharp in (("db", 1), ("web", 3), ("cache", 0)):
        for kpi in range(4):
            high = "100" if kpi < sharp else "45"
            for ts, value in (("1699990000", "0"), ("1699990100", "100"), ("1700001000", "40"), ("1700001500", high)):
                metrics.append({"timestamp": ts, "cmdb_id": service, "kpi_name": f"kpi{kpi}", "value": value})
    _write_csv(
        sys_dir / "telemetry" / "2023_11_14" / "metric" / "m.csv",
        ["timestamp", "cmdb_id", "kpi_name", "value"],
        metrics,
    )
    return [incident.to_row() for incident in openrca_slice.build_slice(sys_dir, window_seconds=900)]


def test_a_trace_reads_the_overview_services_in_order_and_ends_with_the_records_answer(tmp_path):
    db_row, _ = _rows(tmp_path)
    trace = openrca_traces.build_trace(db_row)
    calls = [
        (call["function"]["name"], json.loads(call["function"]["arguments"])["service"])
        for message in trace["messages"]
        for call in message.get("tool_calls") or ()
    ]
    assert calls == [("read_metrics", "web"), ("read_metrics", "db")]
    assert trace["messages"][0]["content"] == db_row["system_prompt"]
    final = trace["messages"][-1]["content"]
    assert final.startswith("ROOT_CAUSE: \\boxed{db|high_cpu_usage}\nEVIDENCE: ")
    cited = final.split("EVIDENCE: ")[1].split("\n")[0].split(", ")
    shown = "\n".join(message["content"] for message in trace["messages"] if message["role"] == "tool")
    own = {line["line_id"] for line in db_row["lines"] if line["service"] == "db"}
    assert cited and set(cited) <= own and all(line_id in shown for line_id in cited)
    assert trace["teacher"] == openrca_traces.TRACE_LABEL and trace["answer"] == db_row["answer"]


def test_an_incident_whose_root_the_overview_does_not_name_gives_no_trace(tmp_path):
    _, cache_row = _rows(tmp_path)
    assert cache_row["root_service"] == "cache" and "cache" not in " ".join(cache_row["overview"])
    assert openrca_traces.build_trace(cache_row) is None


def test_traces_enter_the_sft_mix_with_their_own_provenance(tmp_path):
    trace = openrca_traces.build_trace(_rows(tmp_path)[0])
    pairs, counts = investigation_sft_data.build_mixed_pairs([trace], [], None, 0.0, 100_000, 0)
    ((row, meta),) = pairs
    assert row == trace and counts["task_rows_written"] == 1
    assert meta["source"] == investigation_sft_data.OPENRCA_SOURCE
    assert meta["origin"] == openrca_slice.OPENRCA_REPO
    assert meta["teacher"] == openrca_traces.TRACE_LABEL and meta["license"] == openrca_slice.OPENRCA_LICENSE


def test_cause_aligned_lines_prefers_matching_kpi_domain():
    lines = [
        {"line_id": "L001", "text": "L001 mg02 jvm_operating_system_7779_jvm_jvm_cpuload 0.1 -> 25.3"},
        {"line_id": "L002", "text": "L002 mg02 oslinux_cpu_cpu_cpuusertime 25 -> 50"},
        {"line_id": "L003", "text": "L003 mg02 jvm_memory_7779_jvm_memory_heapmemoryusage 25 -> 88"},
        {"line_id": "L004", "text": "L004 mg02 oslinux_memory_nocachememperc 10 -> 92"},
    ]
    chosen = openrca_traces._cause_aligned_lines(lines, "jvm_out_of_memory_oom_heap")
    assert [line["line_id"] for line in chosen[:2]] == ["L003", "L004"]


def test_cause_aligned_lines_separates_disk_space_from_disk_io():
    lines = [
        {"line_id": "L001", "text": "L001 ig02 oslinux_localdisk_sdb_dskread 0 -> 12000"},
        {"line_id": "L002", "text": "L002 ig02 oslinux_filesystem_tomcat_fsusedspace 7000 -> 42000"},
    ]
    space_chosen = openrca_traces._cause_aligned_lines(lines, "high_disk_space_usage")
    io_chosen = openrca_traces._cause_aligned_lines(lines, "high_disk_i_o_read_usage")
    assert space_chosen[0]["line_id"] == "L002"
    assert io_chosen[0]["line_id"] == "L001"


def test_cause_aligned_lines_db_connection_not_captured_by_disk_io():
    lines = [
        {"line_id": "L001", "text": "L001 db_007 disk_io_util 5 -> 45"},
        {"line_id": "L002", "text": "L002 db_007 session_pct 0.02 -> 0.92"},
        {"line_id": "L003", "text": "L003 db_007 login_per_sec 1.1 -> 17.2"},
    ]
    chosen = openrca_traces._cause_aligned_lines(lines, "db_connection_limit")
    assert [line["line_id"] for line in chosen[:2]] == ["L002", "L003"]


def test_cause_aligned_lines_matches_kpi_not_service_name_or_short_substrings():
    db_lines = [
        {"line_id": "L001", "text": "L001 mysql02 oslinux_filesystem_fscapacity 10 -> 50"},
        {"line_id": "L002", "text": "L002 mysql02 mysql_3306_threadsrunning 1 -> 17"},
    ]
    assert openrca_traces._cause_aligned_lines(db_lines, "db_connection_limit")[0]["line_id"] == "L002"

    net_lines = [
        {"line_id": "L001", "text": "L001 web01 error_count 0 -> 10"},
        {"line_id": "L002", "text": "L002 web01 usr_time 5 -> 20"},
        {"line_id": "L003", "text": "L003 web01 tcp_retrans 0 -> 120"},
    ]
    assert openrca_traces._cause_aligned_lines(net_lines, "network_latency")[0]["line_id"] == "L003"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
