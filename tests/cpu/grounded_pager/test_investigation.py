"""The investigation view shows the alert alone, and its queries together reveal every numbered line of the bundle
once, under the service that owns it, with the bundle's own line IDs."""

import pytest

from scripts.grounded_pager import generate, investigation, task
from scripts.grounded_pager.render import EVENTS, LOGS, METRICS

SPLITS = ("train", "gate", "heldout")
SEEDS = 25


def _incidents(split: str) -> list[generate.Incident]:
    first = task.SPLITS[split].first_seed
    return [generate.build_incident(split, seed) for seed in range(first, first + SEEDS)]


@pytest.mark.parametrize("split", SPLITS)
def test_opening_shows_the_alert_and_names_only(split):
    for incident in _incidents(split):
        view = investigation.open_investigation(incident)
        opening = view.opening()
        assert opening.splitlines()[:2] == incident.bundle.text.splitlines()[:2]
        assert opening.splitlines()[2] == "SERVICES: " + ", ".join(sorted(incident.topology.services))
        assert not task.LINE_ID_PATTERN.search(opening)
        assert "->" not in opening and incident.item["fault_family"] not in opening


@pytest.mark.parametrize("split", SPLITS)
def test_queries_reveal_each_bundle_line_once_under_its_service(split):
    sections = {query.name: query.section for query in investigation.QUERIES}
    for incident in _incidents(split):
        view = investigation.open_investigation(incident)
        shown = []
        for name, section in sections.items():
            if section == investigation.NEIGHBOURS:
                continue
            for service in view.services:
                for row in view.answer(name, service).splitlines():
                    if task.LINE_ID_PATTERN.match(row):
                        shown.append((section, service, row))
        expected = [(line.section, line.record.service, line.text) for line in incident.bundle.lines]
        assert sorted(shown) == sorted(expected)
        assert {section for section, _, _ in shown} <= {EVENTS, METRICS, LOGS}


def test_gold_evidence_is_reachable_through_the_root_service():
    for incident in _incidents("gate"):
        view = investigation.open_investigation(incident)
        root = incident.item["root_service"]
        replies = "\n".join(view.answer(query.name, root) for query in investigation.QUERIES)
        assert set(incident.item["gold_evidence"]) <= set(task.LINE_ID_PATTERN.findall(replies))


def test_dependencies_follow_the_topology_edges():
    for incident in _incidents("gate"):
        view = investigation.open_investigation(incident)
        for caller, callee in incident.topology.edges:
            calls, called_by = view.answer("list_dependencies", caller).splitlines()
            assert callee in calls.split(": ", 1)[1].split(", ")
            assert caller in view.answer("list_dependencies", callee).splitlines()[1].split(": ", 1)[1].split(", ")
            assert called_by.startswith(f"{caller} is called by: ")


def test_a_service_with_nothing_recorded_says_so_without_a_line_id():
    seen = False
    for incident in _incidents("gate"):
        view = investigation.open_investigation(incident)
        with_events = {line.record.service for line in incident.bundle.lines if line.section == EVENTS}
        for service in set(view.services) - with_events:
            reply = view.answer("read_events", service)
            assert reply == f"no events recorded for {service} in the window"
            seen = True
    assert seen


def test_an_unknown_service_gets_the_service_list_and_an_unknown_query_raises():
    view = investigation.open_investigation(_incidents("gate")[0])
    reply = view.answer("read_logs", "no_such_service")
    assert reply.startswith("no service named 'no_such_service'") and all(name in reply for name in view.services)
    with pytest.raises(ValueError, match="unknown query"):
        view.answer("read_everything", view.services[0])


def test_investigation_prompt_keeps_the_reply_rules_of_the_bundle_prompt():
    rules = task.SYSTEM_PROMPT.split("\n", 2)[2]
    assert rules.startswith("ROOT_CAUSE:") and task.INVESTIGATION_PROMPT.endswith(rules)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
