"""Labels and gold evidence. The answer is the injected root and fault. Gold lines are exactly the root's diagnostic
lines, trigger events and metric; victim lines and red herrings are never gold. The blame chain from the alerted
service ends at the root."""

import functools
import re
from collections import Counter

import pytest

from scripts.grounded_pager import generate, render, task
from scripts.grounded_pager.faults import (
    COLLATERAL_WARNINGS,
    FAMILIES,
    HUB_HEAVY_CLIENT,
    HUB_PRESSURE,
    UNNAMED_VICTIM_ERRORS,
    UNNAMED_VICTIM_WARNINGS,
    VICTIM_ERRORS,
    VICTIM_WARNINGS,
    Wording,
)
from scripts.grounded_pager.topology import PROXY, QUEUE, STORE

SAMPLE = 500


@functools.cache
def _incidents(split: str) -> tuple[generate.Incident, ...]:
    spec = task.SPLITS[split]
    count = min(SAMPLE, spec.size or SAMPLE)
    return tuple(generate.build_incident(split, spec.first_seed + offset) for offset in range(count))


@functools.cache
def _pattern(phrasing: str) -> re.Pattern:
    return re.compile(re.sub(r"\\\{\w+\\\}", ".+?", re.escape(phrasing)))


def _matches(text: str, phrasings: tuple[str, ...]) -> bool:
    return any(_pattern(phrasing).fullmatch(text) for phrasing in phrasings)


def _both(wording: Wording) -> tuple[str, ...]:
    return wording.a + wording.b


def _lines(incident: generate.Incident, section: str) -> list[render.NumberedLine]:
    return [line for line in incident.bundle.lines if line.section == section]


def _reaches(incident: generate.Incident, start: str, goal: str) -> bool:
    seen, frontier = {start}, [start]
    while frontier:
        frontier = [callee for name in frontier for callee in incident.topology.callees(name) if callee not in seen]
        seen.update(frontier)
    return goal in seen


def test_registry_is_the_task_vocabulary():
    assert tuple(FAMILIES) == task.FAULTS
    assert all(family.fault == fault for fault, family in FAMILIES.items())


def test_each_family_has_distinct_phrasings():
    diagnostics = [phrasing for family in FAMILIES.values() for phrasing in _both(family.diagnostics)]
    symptoms = [phrasing for family in FAMILIES.values() for phrasing in _both(family.victim_symptoms)]
    for fault, family in FAMILIES.items():
        for pool in ("b",) if fault in task.HELDOUT_FAULTS else ("a", "b"):
            assert len(family.diagnostics.of(pool)) >= 4 and len(family.victim_symptoms.of(pool)) >= 3
    assert len(set(diagnostics)) == len(diagnostics) and len(set(symptoms)) == len(symptoms)
    neutral = [
        phrasing
        for wording in (VICTIM_ERRORS, VICTIM_WARNINGS, UNNAMED_VICTIM_ERRORS, UNNAMED_VICTIM_WARNINGS)
        for phrasing in _both(wording)
    ] + list(_both(COLLATERAL_WARNINGS))
    assert len(set(neutral)) == len(neutral)
    assert not set(diagnostics) & set(symptoms + neutral)
    assert all("{dep}" in phrasing for phrasing in _both(VICTIM_ERRORS) + _both(VICTIM_WARNINGS))
    unnamed = _both(UNNAMED_VICTIM_ERRORS) + _both(UNNAMED_VICTIM_WARNINGS)
    assert not any("{" in phrasing.replace("{ms}", "").replace("{k}", "") for phrasing in unnamed)
    assert len({family.metric_name for family in FAMILIES.values()}) == len(FAMILIES)


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_answer_is_the_injected_root_and_fault(split):
    for incident in _incidents(split):
        item = incident.item
        assert item["answer"] == f"{item['root_service']}|{item['fault_family']}"
        assert item["fault_family"] in task.SPLITS[split].faults
        assert item["root_service"] in incident.topology.services
        map_rows = "\n".join(incident.topology.map_lines())
        assert re.search(rf"(?<![a-z0-9_]){item['root_service']}(?![a-z0-9_])", map_rows)
        assert map_rows in incident.bundle.text


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_gold_is_exactly_the_root_evidence(split):
    for incident in _incidents(split):
        root, family = incident.item["root_service"], FAMILIES[incident.item["fault_family"]]
        by_id = {line.line_id: line for line in incident.bundle.lines}
        gold_ids = incident.item["gold_evidence"]
        assert gold_ids and len(set(gold_ids)) == len(gold_ids) and set(gold_ids) <= set(by_id)
        assert gold_ids == [line.line_id for line in incident.bundle.lines if line.record.gold]
        for line_id in gold_ids:
            assert by_id[line_id].record.service == root
            assert re.search(rf"(?<![a-z0-9]){root}(?![a-z0-9])", by_id[line_id].text)

        logs = [line.record for line in _lines(incident, render.LOGS)]
        gold_logs = [log for log in logs if log.gold]
        if task.SPLITS[split].silent_root_logs:
            assert not gold_logs
            assert not any(log.service == root for log in logs)
        else:
            assert gold_logs
            assert gold_logs == [log for log in logs if log.service == root and log.t >= incident.t0]
            assert all(log.role == render.ROOT and log.level != render.INFO for log in gold_logs)

        events = [line.record for line in _lines(incident, render.EVENTS)]
        assert [event for event in events if event.gold] == [event for event in events if event.service == root]
        assert all(event.t >= incident.t0 for event in events if event.gold)

        metrics = [line.record for line in _lines(incident, render.METRICS)]
        gold_metrics = [metric for metric in metrics if metric.gold]
        assert gold_metrics == [metric for metric in metrics if metric.service == root]
        assert [metric.name for metric in gold_metrics] == [family.metric_name]
        assert gold_metrics[0].before != gold_metrics[0].after


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_gold_lines_read_as_their_family_and_only_a_late_fault_does_too(split):
    late_faults = 0
    pool = task.SPLITS[split].name_pool
    other_pool = {"a": "b", "b": "a"}[pool]
    for incident in _incidents(split):
        family = FAMILIES[incident.item["fault_family"]]
        own = family.diagnostics.of(pool)
        logs = [line.record for line in _lines(incident, render.LOGS)]
        victims = {log.service for log in logs if log.role == render.VICTIM}
        late = [
            log
            for log in logs
            if not log.gold and any(_matches(log.text, _both(f.diagnostics)) for f in FAMILIES.values())
        ]
        assert all(_matches(log.text, own) for log in logs if log.gold)
        foreign = [
            f.diagnostics._asdict()[other_pool] + f.victim_symptoms._asdict()[other_pool] for f in FAMILIES.values()
        ]
        assert not any(_matches(log.text, phrasings) for log in logs for phrasings in foreign)
        assert bool(late) == (generate.LATE_FAULT in incident.item["red_herrings"])
        late_faults += bool(late)
        for log in late:
            assert log.role == render.HERRING and log.t > incident.alert_at, log.text
            assert log.service != incident.item["root_service"] and log.service not in victims
            assert not _matches(log.text, own), log.text
        assert len({log.service for log in late}) <= 1
    assert 0.25 <= late_faults / len(_incidents(split)) <= 0.65


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_victims_and_red_herrings_are_never_gold(split):
    for incident in _incidents(split):
        root = incident.item["root_service"]
        logs = [line.record for line in _lines(incident, render.LOGS)]
        victims = {log.service for log in logs if log.role == render.VICTIM}
        assert victims and root not in victims
        for log in logs:
            if log.role != render.ROOT:
                assert not log.gold
            if log.role != render.ROOT and log.service == root:
                assert log.role == render.BACKGROUND and log.t < incident.t0
            if log.role == render.VICTIM:
                assert log.t > incident.t0 and log.level != render.INFO
            if log.level == render.ERROR and log.t < incident.t0:
                assert log.role == render.HERRING
        assert not any(line.record.gold for line in incident.bundle.lines if line.record.service in victims)


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_alert_names_a_victim_downstream_of_which_the_fault_sits(split):
    for incident in _incidents(split):
        root = incident.item["root_service"]
        named = re.match(r'INCIDENT: alert "([a-z0-9_]+) ', incident.bundle.text).group(1)
        assert named == incident.alert_victim != root
        logs = [line.record for line in _lines(incident, render.LOGS)]
        assert any(log.role == render.VICTIM and log.service == named for log in logs)
        if QUEUE in FAMILIES[incident.item["fault_family"]].requires:
            (queue,) = incident.topology.of_kind(QUEUE)
            assert _reaches(incident, named, queue) and queue in incident.topology.callees(root)
        elif incident.hub is not None:
            assert _reaches(incident, named, incident.hub) and incident.hub in incident.topology.callees(root)
        else:
            assert _reaches(incident, named, root)


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_blame_chain_from_the_alert_ends_at_the_root(split):
    """Each victim's first line names the dependency it sees failing, or reads as the family's direct symptom."""
    for incident in _incidents(split):
        root, family = incident.item["root_service"], FAMILIES[incident.item["fault_family"]]
        direct = dict(reversed(generate.first_victims(family, incident.topology, root, incident.hub)))
        first_lines: dict[str, str] = {}
        for log in (line.record for line in _lines(incident, render.LOGS)):
            if log.role == render.VICTIM:
                first_lines.setdefault(log.service, log.text)
        current, walked = incident.alert_victim, []
        while current not in direct:
            walked.append(current)
            assert len(walked) <= len(incident.topology.services), incident.item["id"]
            blamed = [
                callee
                for callee in incident.topology.callees(current)
                if re.search(rf"(?<![a-z0-9_]){callee}(?![a-z0-9_])", first_lines[current])
            ]
            assert len(blamed) == 1 and blamed[0] in first_lines, (incident.item["id"], current)
            (current,) = blamed
        text = first_lines[current]
        names_dependency = re.search(rf"(?<![a-z0-9_]){direct[current]}(?![a-z0-9_])", text)
        symptoms = family.victim_symptoms.of(task.SPLITS[split].name_pool)
        assert names_dependency or _matches(text, symptoms), (incident.item["id"], text)


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_multi_hop_victims_are_common(split):
    def relayed(incident):
        root, family = incident.item["root_service"], FAMILIES[incident.item["fault_family"]]
        direct = dict(family.first_victims(incident.topology, root))
        logs = [line.record for line in _lines(incident, render.LOGS)]
        return any(log.role == render.VICTIM and log.service not in direct for log in logs)

    assert sum(relayed(incident) for incident in _incidents(split)) / len(_incidents(split)) >= 0.6


@pytest.mark.parametrize("split", ("train", "gate"))
def test_root_position_is_not_a_shortcut(split):
    incidents = _incidents(split)
    kinds = Counter(incident.topology.kinds[incident.item["root_service"]] for incident in incidents)
    assert len(kinds) >= 5
    assert max(kinds.values()) / len(incidents) <= 0.5
    with_dependencies = sum(bool(i.topology.callees(i.item["root_service"])) for i in incidents) / len(incidents)
    assert 0.3 <= with_dependencies <= 0.8


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_victim_lines_do_not_always_name_the_family(split):
    def names_family(incident):
        symptoms = _both(FAMILIES[incident.item["fault_family"]].victim_symptoms)
        return any(
            line.record.role == render.VICTIM and _matches(line.record.text, symptoms)
            for line in _lines(incident, render.LOGS)
        )

    share = sum(names_family(incident) for incident in _incidents(split)) / len(_incidents(split))
    assert 0.25 <= share <= 0.65


@pytest.mark.parametrize("split", ("train_shared", "val_shared"))
def test_shared_dependency_incidents_leave_no_log_trail_to_the_root(split):
    """The alert's chain of named dependencies ends at the shared store, which another caller, the root, saturates."""
    named_by_hub = 0
    for incident in _incidents(split):
        root, hub = incident.item["root_service"], incident.hub
        assert incident.item["fault_family"] in task.SHARED_DEPENDENCY_FAULTS
        assert incident.topology.kinds[hub] in (STORE, PROXY)
        assert root in incident.topology.callers(hub) and len(incident.topology.callers(hub)) > 1
        logs = [line.record for line in _lines(incident, render.LOGS)]
        first_lines: dict[str, str] = {}
        for log in logs:
            if log.role == render.VICTIM:
                first_lines.setdefault(log.service, log.text)
        current, hops = incident.alert_victim, 0
        while current != hub:
            hops += 1
            assert hops <= generate.SHARED_ALERT_MAX_HOP and current != root, incident.item["id"]
            (current,) = [
                callee
                for callee in incident.topology.callees(current)
                if re.search(rf"(?<![a-z0-9_]){callee}(?![a-z0-9_])", first_lines[current])
            ]
        hub_logs = [log for log in logs if log.service == hub and log.t >= incident.t0]
        assert len(hub_logs) >= 2 and all(
            _matches(log.text, _both(HUB_PRESSURE) + _both(HUB_HEAVY_CLIENT)) for log in hub_logs
        )
        named_by_hub += any(_matches(log.text, _both(HUB_HEAVY_CLIENT)) for log in hub_logs)
        (hub_metric,) = [line.record for line in _lines(incident, render.METRICS) if line.record.service == hub]
        assert int(hub_metric.before) < int(hub_metric.after)
    assert 0.3 <= named_by_hub / len(_incidents(split)) <= 0.5


def test_plain_splits_have_no_shared_dependency():
    assert all(incident.hub is None for split in ("train", "test", "heldout") for incident in _incidents(split))


@pytest.mark.parametrize("split", ("train_metrics", "val_metrics"))
def test_silent_root_log_splits_prove_root_via_metrics(split):
    for incident in _incidents(split):
        root = incident.item["root_service"]
        assert not any(line.record.service == root for line in _lines(incident, render.LOGS))
        assert any(line.record.gold and line.record.service == root for line in _lines(incident, render.METRICS))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
