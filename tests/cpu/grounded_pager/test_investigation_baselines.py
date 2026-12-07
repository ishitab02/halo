"""Pure-Python tests for scripted investigation baselines, unseen-ID grading and topology budget stats."""

import json

import pytest

from scripts.grounded_pager import generate, investigation, investigation_baselines, scoring, task

pytestmark = pytest.mark.cpu

GATE_START = task.SPLITS["gate"].first_seed
HELDOUT_START = task.SPLITS["heldout"].first_seed


class _StrictSession:
    """Minimal surface exposing only ``opening()`` and ``ask()``, blocking access to underlying objects."""

    def __init__(self, inner: investigation_baselines.ToolSession):
        self._inner = inner

    @property
    def calls_used(self) -> int:
        return self._inner.calls_used

    @property
    def calls_left(self) -> int | None:
        return self._inner.calls_left

    @property
    def seen_ids(self) -> set[str]:
        return self._inner.seen_ids

    def has_budget(self) -> bool:
        return self._inner.has_budget()

    def opening(self) -> str:
        return self._inner.opening()

    def ask(self, query: str, service: str) -> str:
        return self._inner.ask(query, service)


class _StubInvestigation:
    """Deterministic stub responding strictly through ``opening()`` and ``answer()`` for edge-case tests."""

    def __init__(self, opening_text: str, replies: dict[tuple[str, str], str]):
        self._opening = opening_text
        self._replies = replies

    def opening(self) -> str:
        return self._opening

    def answer(self, query: str, service: str) -> str:
        return self._replies[(query, service)]


def _gate_incidents(n: int = 12) -> list[generate.Incident]:
    return [generate.build_incident("gate", GATE_START + offset) for offset in range(n)]


def _heldout_incidents(n: int = 12) -> list[generate.Incident]:
    return [generate.build_incident("heldout", HELDOUT_START + offset) for offset in range(n)]


def test_baseline_registry_lists_seven_strategies_and_budgets():
    expected = (
        "deepest_failing",
        "logs_in_order",
        "alerting_only",
        "metrics_only",
        "random_most_common",
        "earliest_anomaly",
        "read_everything",
    )
    assert tuple(investigation_baselines.BASELINES) == expected
    for name in expected[:-1]:
        assert investigation_baselines.BASELINES[name].call_budget == 8
    assert investigation_baselines.BASELINES["read_everything"].call_budget is None


def test_tool_session_enforces_budget_and_tracks_seen_ids():
    incident = generate.build_incident("gate", GATE_START)
    session = investigation_baselines.ToolSession(investigation.open_investigation(incident), call_budget=2)
    assert not session.seen_ids and session.calls_left == 2
    first = session.ask("read_logs", incident.item["root_service"])
    second = session.ask("read_metrics", incident.item["root_service"])
    expected_ids = set(task.LINE_ID_PATTERN.findall(first + "\n" + second))
    assert session.seen_ids == expected_ids
    assert session.calls_used == 2 and session.calls_left == 0 and not session.has_budget()
    with pytest.raises(RuntimeError, match="budget"):
        session.ask("read_events", incident.item["root_service"])


def test_tool_session_rejects_invalid_budget():
    incident = generate.build_incident("gate", GATE_START)
    view = investigation.open_investigation(incident)
    for bad_budget in (0, -3, True):
        with pytest.raises(ValueError, match="call_budget"):
            investigation_baselines.ToolSession(view, call_budget=bad_budget)  # type: ignore[arg-type]


def test_grade_reply_revokes_grounded_credit_for_unseen_line_ids():
    incident = generate.build_incident("gate", GATE_START)
    gold = incident.item["gold_evidence"]
    reply = (
        f"ROOT_CAUSE: \\boxed{{{incident.item['answer']}}}\n"
        f"EVIDENCE: {', '.join(gold[:2])}\n"
        "WHY: Root telemetry lines confirm the fault."
    )
    unseen_scores = investigation_baselines.grade_reply(incident.item, reply, set())
    assert unseen_scores["exact_acc"] == 1.0
    assert unseen_scores["cited_unseen"] == 1.0
    assert unseen_scores["grounded_correct"] == 0.0

    partial_scores = investigation_baselines.grade_reply(incident.item, reply, {gold[0]})
    if len(gold) > 1:
        assert partial_scores["cited_unseen"] == 1.0
        assert partial_scores["grounded_correct"] == 0.0

    seen_scores = investigation_baselines.grade_reply(incident.item, reply, set(gold))
    assert seen_scores["cited_unseen"] == 0.0
    assert seen_scores["grounded_correct"] == 1.0


def test_every_baseline_uses_only_opening_and_answer_and_stays_deterministic():
    incident = generate.build_incident("gate", GATE_START)
    for name, spec in investigation_baselines.BASELINES.items():
        first_inner = investigation_baselines.ToolSession(
            investigation.open_investigation(incident), call_budget=spec.call_budget
        )
        second_inner = investigation_baselines.ToolSession(
            investigation.open_investigation(incident), call_budget=spec.call_budget
        )
        first_reply = spec.run(_StrictSession(first_inner), 7)  # type: ignore[arg-type]
        second_reply = spec.run(_StrictSession(second_inner), 7)  # type: ignore[arg-type]
        assert first_reply == second_reply, name
        assert first_inner.calls == second_inner.calls, name
        assert scoring.parse_completion(first_reply).answer is not None, name


def test_budgeted_baselines_respect_cap_and_never_cite_unseen_ids():
    incidents = _gate_incidents(10)
    for name, spec in investigation_baselines.BASELINES.items():
        if spec.call_budget is None:
            continue
        for incident in incidents:
            outcome = investigation_baselines.run_baseline(name, incident, seed=0)
            scores = outcome["scores"]
            assert scores["tool_calls"] <= 8.0, (name, outcome["id"])
            assert scores["cited_unseen"] == 0.0, (name, outcome["id"])


def test_alerting_only_queries_only_alert_service_and_scores_zero_exact():
    for incident in _gate_incidents(10):
        outcome = investigation_baselines.run_baseline("alerting_only", incident)
        assert outcome["calls"]
        assert all(service == incident.alert_victim for _, service in outcome["calls"])
        assert outcome["scores"]["exact_acc"] == 0.0
        assert outcome["scores"]["service_acc"] == 0.0
        assert outcome["scores"]["format_ok"] == 1.0


def test_logs_in_order_and_metrics_only_follow_alphabetical_service_prefix():
    incident = generate.build_incident("gate", GATE_START + 1)
    services = investigation.open_investigation(incident).services
    expected_prefix = list(services[:8])

    logs_out = investigation_baselines.run_baseline("logs_in_order", incident)
    assert logs_out["calls"] == [("read_logs", service) for service in expected_prefix]

    metrics_out = investigation_baselines.run_baseline("metrics_only", incident)
    assert metrics_out["calls"] == [("read_metrics", service) for service in expected_prefix]


def test_random_most_common_handles_empty_service_without_inventing_line_ids():
    opening = (
        'INCIDENT: alert "alpha http_5xx > 5%" fired at 2026-05-01T10:15:00Z\n'
        "WINDOW: 2026-05-01T10:00:00Z to 2026-05-01T10:30:00Z\n"
        "SERVICES: alpha"
    )
    stub = _StubInvestigation(
        opening,
        {
            ("read_logs", "alpha"): "no logs recorded for alpha in the window",
            ("read_metrics", "alpha"): "no metrics recorded for alpha in the window",
            ("read_events", "alpha"): "no events recorded for alpha in the window",
        },
    )
    session = investigation_baselines.ToolSession(stub, call_budget=8)  # type: ignore[arg-type]
    reply = investigation_baselines.random_most_common(session, seed=0)
    assert session.calls_used == 3
    assert not session.seen_ids
    parsed = scoring.parse_completion(reply)
    assert parsed.answer == f"alpha|{investigation_baselines.DEFAULT_MOST_COMMON_FAULT}"
    assert parsed.cited == ()


def test_random_most_common_changes_choice_with_seed():
    incident = generate.build_incident("gate", GATE_START + 1)
    choices = {
        scoring.parse_completion(
            investigation_baselines.run_baseline("random_most_common", incident, seed=s)["reply"]
        ).answer
        for s in range(25)
    }
    assert len(choices) > 1


def test_deepest_failing_follows_dependencies_to_leaf_failure():
    opening = (
        'INCIDENT: alert "edge_a p99_latency > 2s" fired at 2026-05-01T10:15:00Z\n'
        "WINDOW: 2026-05-01T10:00:00Z to 2026-05-01T10:30:00Z\n"
        "SERVICES: db_primary, edge_a, mid_api, healthy_svc"
    )
    stub = _StubInvestigation(
        opening,
        {
            ("read_logs", "edge_a"): "L005 2026-05-01T10:12:00Z edge_a [ERROR] 500 from mid_api",
            ("list_dependencies", "edge_a"): "edge_a calls: healthy_svc, mid_api\nedge_a is called by: nothing",
            ("read_logs", "mid_api"): "L004 2026-05-01T10:11:00Z mid_api [ERROR] 500 from db_primary",
            ("list_dependencies", "mid_api"): "mid_api calls: db_primary\nmid_api is called by: edge_a",
            ("read_logs", "db_primary"): (
                "L003 2026-05-01T10:10:00Z db_primary [WARN] "
                "wal append failed on /data (errno 28, device out of space)"
            ),
            ("list_dependencies", "db_primary"): "db_primary calls: nothing\ndb_primary is called by: mid_api",
            ("read_metrics", "db_primary"): "L002 db_primary disk_used 90 -> 100 %",
            ("read_events", "db_primary"): "no events recorded for db_primary in the window",
        },
    )
    session = investigation_baselines.ToolSession(stub, call_budget=8)  # type: ignore[arg-type]
    reply = investigation_baselines.deepest_failing(session)
    parsed = scoring.parse_completion(reply)
    assert parsed.answer == "db_primary|disk_full"
    assert set(parsed.cited) == {"L002", "L003"}
    assert ("read_logs", "healthy_svc") not in [(q, s) for q, s, _ in session.calls]


def test_earliest_anomaly_prefers_earliest_pre_alert_timestamp():
    opening = (
        'INCIDENT: alert "edge_a p99_latency > 2s" fired at 2026-05-01T10:15:00Z\n'
        "WINDOW: 2026-05-01T10:00:00Z to 2026-05-01T10:30:00Z\n"
        "SERVICES: edge_a, svc_early, svc_late"
    )
    stub = _StubInvestigation(
        opening,
        {
            ("read_logs", "edge_a"): "L010 2026-05-01T10:14:00Z edge_a [ERROR] 500 from svc_early",
            ("read_logs", "svc_early"): "L008 2026-05-01T10:11:00Z svc_early [WARN] no space left on device",
            ("read_logs", "svc_late"): "L012 2026-05-01T10:18:00Z svc_late [ERROR] panic: handler aborted",
            ("read_events", "edge_a"): "no events recorded for edge_a in the window",
            ("read_events", "svc_early"): "no events recorded for svc_early in the window",
            ("read_events", "svc_late"): "no events recorded for svc_late in the window",
        },
    )
    session = investigation_baselines.ToolSession(stub, call_budget=8)  # type: ignore[arg-type]
    reply = investigation_baselines.earliest_anomaly(session)
    parsed = scoring.parse_completion(reply)
    assert parsed.answer == "svc_early|disk_full"
    assert parsed.cited == ("L008",)


def test_read_everything_upper_bound_solves_gate_and_heldout_with_full_grounding():
    incidents = _gate_incidents(15) + _heldout_incidents(15)
    summary = investigation_baselines.evaluate_baseline("read_everything", incidents)
    assert summary["call_budget"] is None
    assert summary["exact_acc"] == 1.0
    assert summary["grounded_correct"] == 1.0
    assert summary["format_ok"] == 1.0
    assert summary["cited_unseen"] == 0.0
    expected_mean_calls = sum(
        4 * len(investigation.open_investigation(incident).services) for incident in incidents
    ) / len(incidents)
    assert summary["tool_calls"] == pytest.approx(expected_mean_calls, abs=1e-4)


def test_topology_stats_computes_service_counts_query_space_and_exceeding_share():
    incidents = _gate_incidents(20)
    stats = investigation_baselines.topology_stats(incidents, call_budget=8)
    counts = [len(investigation.open_investigation(incident).services) for incident in incidents]
    assert stats["n_incidents"] == 20
    assert stats["queries_per_service"] == 4
    assert stats["min_n_services"] == min(counts)
    assert stats["max_n_services"] == max(counts)
    assert stats["median_query_space"] == pytest.approx(4 * stats["median_n_services"])
    expected_exceed = round(100.0 * sum(count > 8 for count in counts) / len(counts), 2)
    assert stats["pct_services_exceeding_budget"] == expected_exceed
    assert stats["pct_query_space_exceeding_budget"] == 100.0

    with pytest.raises(ValueError, match="no incidents"):
        investigation_baselines.topology_stats([])


def test_cli_json_emits_expected_structure(capsys):
    investigation_baselines.main(["--split", "gate", "--n", "6", "--json"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["split"] == "gate" and payload["n"] == 6
    assert set(payload["baselines"]) == set(investigation_baselines.BASELINES)
    assert "median_n_services" in payload["topology"]
    assert "pct_query_space_exceeding_budget" in payload["topology"]


def test_cli_table_prints_topology_and_all_baselines(capsys):
    investigation_baselines.main(["--split", "gate", "--n", "4"])
    output = capsys.readouterr().out
    assert "split=gate n=4" in output
    assert "median=" in output
    for name in investigation_baselines.BASELINES:
        assert name in output


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
