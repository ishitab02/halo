"""The scripted investigator: it queries only services it has been shown, solves most shared-dependency incidents,
and keeps only investigations the scorer confirms."""

import json
import re

import pytest

from scripts.grounded_pager import generate, investigation_demonstrator, scoring, task

SPLIT = "train_shared"
FIRST = task.SPLITS[SPLIT].first_seed
N = 60


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    kept, attempted = investigation_demonstrator.demonstrate(SPLIT, FIRST, N)
    assert attempted == N
    return kept


def _queried(row: dict) -> list[tuple[str, str]]:
    return [
        (call["function"]["name"], json.loads(call["function"]["arguments"])["service"])
        for message in row["messages"]
        for call in message.get("tool_calls") or ()
    ]


def test_most_shared_dependency_incidents_are_solved(rows):
    assert len(rows) >= N // 2
    assert {row["fault_family"] for row in rows} == set(task.SHARED_DEPENDENCY_FAULTS)


def test_kept_rows_are_grounded_correct_and_stamped(rows):
    for row in rows:
        incident = generate.build_incident(SPLIT, row["seed"])
        scores = scoring.score_item(incident.item, row["messages"][-1]["content"])
        assert scores["grounded_correct"] == 1.0 and scores["evidence_precision"] == 1.0
        assert row["teacher"] == investigation_demonstrator.DEMONSTRATOR_LABEL and row["split"] == SPLIT
        assert row["answer"] == incident.item["answer"]


def test_every_queried_service_was_shown_before_the_query(rows):
    """A trace is learnable only if each step follows from text already on screen: the alert, or an earlier reply."""
    for row in rows:
        alert = re.match(r'INCIDENT: alert "([a-z0-9_]+) ', row["messages"][1]["content"]).group(1)
        shown = alert
        for message in row["messages"][2:]:
            for call in message.get("tool_calls") or ():
                service = json.loads(call["function"]["arguments"])["service"]
                assert re.search(rf"(?<![a-z0-9_]){service}(?![a-z0-9_])", shown), (row["id"], service)
            if message["role"] == "tool":
                shown += "\n" + message["content"]


def test_the_root_is_reached_through_the_shared_store_and_its_callers(rows):
    for row in rows:
        incident = generate.build_incident(SPLIT, row["seed"])
        queried = _queried(row)
        services = [service for _, service in queried]
        assert services.index(incident.hub) < services.index(incident.item["root_service"])
        assert len(queried) <= 8


def test_demonstrations_are_deterministic(rows):
    again, _ = investigation_demonstrator.demonstrate(SPLIT, FIRST, N)
    assert again == rows


def test_an_unsolved_investigation_is_not_kept():
    kept, attempted = investigation_demonstrator.demonstrate(SPLIT, FIRST, 300)
    assert 0 < len(kept) < attempted


def test_silent_root_log_incidents_are_solved_via_metrics():
    first = task.SPLITS["train_metrics"].first_seed
    kept, attempted = investigation_demonstrator.demonstrate("train_metrics", first, 60)
    assert attempted == 60 and len(kept) >= 20
    assert len({row["fault_family"] for row in kept}) >= 6
    for row in kept:
        incident = generate.build_incident("train_metrics", row["seed"])
        scores = scoring.score_item(incident.item, row["messages"][-1]["content"])
        assert scores["grounded_correct"] == 1.0 and scores["evidence_precision"] == 1.0
        queried = _queried(row)
        assert ("read_metrics", incident.item["root_service"]) in queried
        assert len(queried) <= 8


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
