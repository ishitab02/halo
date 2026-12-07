"""The bundle and item format: section order, line IDs, sizes, the item schema, one log layout per service, and
the share of items in which each shortcut fails."""

import functools
import re
from collections import Counter

import pytest

from scripts.grounded_pager import generate, render, task
from scripts.grounded_pager.faults import BadDeploy

SAMPLE = 500
SHORTCUT_SAMPLE = 300
SHORTCUT_BOUNDS = {"most_named": 0.25, "most_blamed": 0.30, "most_alarms": 0.30, "first_alarm": 0.30}
STAMP = r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z"
ITEM_KEYS = [
    "id",
    "split",
    "seed",
    "generator_version",
    "fault_family",
    "root_service",
    "answer",
    "gold_evidence",
    "topology_hash",
    "n_services",
    "n_lines",
    "red_herrings",
    "prompt",
]
SECTION_PATTERNS = {
    render.EVENTS: re.compile(rf"L\d{{3}} {STAMP} \S.*"),
    render.METRICS: re.compile(r"L\d{3} [a-z0-9_]+ [a-z0-9_]+ -?\d+ -> -?\d+ \S+"),
    render.LOGS: re.compile(rf"L\d{{3}} {STAMP} [a-z0-9_]+ \S.*"),
}
LAYOUT_PATTERNS = {
    "json": re.compile(r'\{"level":"(info|warn|error)","msg":".*"\}'),
    "logfmt": re.compile(r'level=(info|warn|error) msg=".*"'),
    "syslog": re.compile(r"node-\d app\[\d+\]: (INFO|WARN|ERROR) .+"),
    "k8s_event": re.compile(r"(Normal Info|Warning Degraded|Warning Failed) pod/[0-9a-f]{3}-\d: .+"),
    "plain": re.compile(r"\[(INFO|WARN|ERROR)\] .+"),
}


@functools.cache
def _incidents(split: str) -> tuple[generate.Incident, ...]:
    spec = task.SPLITS[split]
    count = min(SAMPLE, spec.size or SAMPLE)
    return tuple(generate.build_incident(split, spec.first_seed + offset) for offset in range(count))


def _share(split: str, holds) -> float:
    incidents = _incidents(split)
    return sum(bool(holds(incident)) for incident in incidents) / len(incidents)


def _logs(incident: generate.Incident) -> list[render.LogRecord]:
    return [line.record for line in incident.bundle.lines if line.section == render.LOGS]


def _leaders(counts: Counter) -> set[str]:
    return {name for name, count in counts.items() if count == max(counts.values())}


def _shortcut_guesses(incident: generate.Incident) -> dict[str, set[str]]:
    """The services each line-counting shortcut would answer, every tied leader included."""
    names = {name: re.compile(rf"(?<![a-z0-9_]){name}(?![a-z0-9_])") for name in incident.topology.services}
    logs = _logs(incident)
    alarms = [log for log in logs if log.level != render.INFO]

    def named_by_others(lines: list[render.LogRecord]) -> Counter:
        return Counter(
            name
            for log in lines
            for name, pattern in names.items()
            if name != log.service and pattern.search(log.text)
        )

    return {
        "most_named": _leaders(named_by_others(logs)),
        "most_blamed": _leaders(named_by_others(alarms)),
        "most_alarms": _leaders(Counter(log.service for log in alarms)),
        "first_alarm": {alarms[0].service},
    }


def _error_counts(incident: generate.Incident) -> Counter:
    return Counter(log.service for log in _logs(incident) if log.level == render.ERROR)


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_item_schema(split):
    for incident in _incidents(split):
        item = incident.item
        assert list(item) == ITEM_KEYS
        assert item["id"] == f"gp-{split}-{item['seed']}"
        assert item["generator_version"] == task.GENERATOR_VERSION
        assert task.ANSWER_PATTERN.fullmatch(item["answer"])
        assert re.fullmatch(r"sha256:[0-9a-f]{64}", item["topology_hash"])
        assert item["topology_hash"] == incident.topology.digest()
        assert 22 <= item["n_services"] == len(incident.topology.services) <= 26
        assert item["prompt"] == task.build_prompt(incident.bundle.text)
        assert item["prompt"][0] == {"role": "system", "content": task.SYSTEM_PROMPT}
        assert all(task.LINE_ID_PATTERN.fullmatch(line_id) for line_id in item["gold_evidence"])
        assert len(set(item["red_herrings"])) == len(item["red_herrings"])


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_bundle_sections_and_line_ids(split):
    for incident in _incidents(split):
        text = incident.bundle.text
        rows = text.split("\n")
        assert re.fullmatch(rf'INCIDENT: alert "[a-z0-9_]+ [^"]+" fired at {STAMP}', rows[0])
        assert re.fullmatch(rf"WINDOW: {STAMP} to {STAMP}", rows[1])
        assert rows[2] == "SERVICE MAP:"
        heads = ["EVENTS:", "METRICS (5 min before -> last 5 min):", "LOGS:"]
        positions = [rows.index(head) for head in heads]
        assert positions == sorted(positions) and positions[0] > 3
        assert rows[3 : positions[0]] == incident.topology.map_lines()
        assert all(re.fullmatch(r"[a-z0-9_]+ -> [a-z0-9_]+(, [a-z0-9_]+)*", row) for row in rows[3 : positions[0]])
        assert set(re.findall(r"[a-z0-9_]+", " ".join(rows[3 : positions[0]]))) == set(incident.topology.services)

        numbered = [row for row in rows if re.match(r"L\d{3} ", row)]
        assert numbered == [line.text for line in incident.bundle.lines]
        assert len(numbered) + positions[0] + len(heads) == len(rows)
        assert [row[:4] for row in numbered] == [f"L{index:03d}" for index in range(1, len(numbered) + 1)]
        sections = [line.section for line in incident.bundle.lines]
        assert sections == sorted(sections, key=[render.EVENTS, render.METRICS, render.LOGS].index)
        assert set(sections) == {render.EVENTS, render.METRICS, render.LOGS}
        for line in incident.bundle.lines:
            assert SECTION_PATTERNS[line.section].fullmatch(line.text), line.text


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_sizes_are_within_budget(split):
    for incident in _incidents(split):
        assert 60 <= incident.item["n_lines"] == len(incident.bundle.lines) <= 140
        assert len(incident.bundle.text) <= task.MAX_PROMPT_CHARS


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_timestamps_are_ordered_inside_the_window(split):
    for incident in _incidents(split):
        rows = incident.bundle.text.split("\n")
        start, end = re.fullmatch(rf"WINDOW: ({STAMP}) to ({STAMP})", rows[1]).groups()
        fired = rows[0].rsplit(" ", 1)[1]
        assert start < fired < end
        for section in (render.EVENTS, render.LOGS):
            stamps = [line.text.split(" ")[1] for line in incident.bundle.lines if line.section == section]
            assert stamps == sorted(stamps)
            assert start <= stamps[0] and stamps[-1] <= end


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_each_service_keeps_one_log_layout(split):
    seen_layouts = set()
    for incident in _incidents(split):
        layouts: dict[str, set[str]] = {}
        for line in incident.bundle.lines:
            if line.section != render.LOGS:
                continue
            _, _, service, payload = line.text.split(" ", 3)
            assert service == line.record.service
            matching = [name for name, pattern in LAYOUT_PATTERNS.items() if pattern.fullmatch(payload)]
            assert len(matching) == 1, payload
            layouts.setdefault(service, set()).add(matching[0])
        assert all(len(names) == 1 for names in layouts.values())
        seen_layouts |= {name for names in layouts.values() for name in names}
    assert seen_layouts == set(render.LOG_LAYOUTS)


def test_oversize_bundle_is_refused():
    bundle = _incidents("gate")[0].bundle
    with pytest.raises(ValueError, match="LINE_RANGE"):
        render.verify_bundle_size(render.Bundle(bundle.text, bundle.lines[:59]))
    with pytest.raises(ValueError, match="MAX_PROMPT_CHARS"):
        render.verify_bundle_size(render.Bundle(bundle.text + "x" * task.MAX_PROMPT_CHARS, bundle.lines))


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_earliest_error_is_often_a_red_herring(split):
    def herring_first(incident):
        errors = [log for log in _logs(incident) if log.level == render.ERROR]
        return errors[0].role == render.HERRING

    assert _share(split, herring_first) >= 0.30


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_root_often_has_no_error_line(split):
    share = _share(split, lambda incident: _error_counts(incident)[incident.item["root_service"]] == 0)
    assert 0.30 <= share <= 0.60


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_a_victim_usually_logs_more_errors_than_the_root(split):
    def victim_louder(incident):
        counts = _error_counts(incident)
        root = counts.pop(incident.item["root_service"], 0)
        victims = {log.service for log in _logs(incident) if log.role == render.VICTIM}
        return max(counts[name] for name in victims) > root

    share = _share(split, victim_louder)
    assert 0.70 <= share <= 0.95, "the root is the loudest service in a minority of items, not in none"


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
@pytest.mark.parametrize("shortcut", tuple(SHORTCUT_BOUNDS))
def test_line_counting_shortcuts_rarely_find_the_root(split, shortcut):
    incidents = _incidents(split)[:SHORTCUT_SAMPLE]
    hits = sum(incident.item["root_service"] in _shortcut_guesses(incident)[shortcut] for incident in incidents)
    assert hits / len(incidents) <= SHORTCUT_BOUNDS[shortcut]


def test_shortcut_guesses_read_names_and_levels():
    incident = _incidents("gate")[0]
    guesses = _shortcut_guesses(incident)
    alarms = [log for log in _logs(incident) if log.level != render.INFO]
    assert guesses["first_alarm"] == {min(alarms, key=lambda log: log.t).service}
    assert all(found and found <= set(incident.topology.services) for found in guesses.values())
    assert _leaders(Counter({"a": 2, "b": 2, "c": 1})) == {"a", "b"}


@pytest.mark.parametrize("split", ("train", "gate"))
def test_unrelated_deploy_precedes_the_fault_in_about_a_third(split):
    rollout = tuple(phrasing.split("{")[0] for phrasing in BadDeploy.rollouts.of(task.SPLITS[split].name_pool))

    def deployed(incident):
        if "unrelated_deploy" not in incident.item["red_herrings"]:
            return False
        events = [line.record for line in incident.bundle.lines if line.section == render.EVENTS]
        other = [e for e in events if e.text.startswith(rollout) and not e.gold and e.t < incident.alert_at]
        assert len(other) == 1 and other[0].t < incident.t0 and other[0].service != incident.item["root_service"]
        return True

    assert 0.28 <= _share(split, deployed) <= 0.42


def test_every_red_herring_kind_occurs():
    seen = {tag for incident in _incidents("train") for tag in incident.item["red_herrings"]}
    assert seen == {tag for tag, _, _ in generate.HERRINGS} | {generate.LATE_FAULT}


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
