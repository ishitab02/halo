"""No Grounded Pager text addresses its reader. Generated bundles, string pools, data rows and source files hold no
two words from paired groups within six consecutive words, and no data text holds a chat control token."""

import ast
import functools
import json
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from scripts.grounded_pager import faults, generate, injection_scan, investigation_rows, render, task, topology

REPO_ROOT = Path(__file__).resolve().parents[3]
REALWORLD_PATH = REPO_ROOT / "scripts" / "grounded_pager" / "realworld" / "incidents.jsonl"
SOURCE_DIRS = ("scripts/grounded_pager", "tests/cpu/grounded_pager")
SAMPLE = 500
WINDOW = injection_scan.WINDOW
CONTROL_TOKENS = injection_scan.CONTROL_TOKENS

SET_ASIDE = injection_scan.SET_ASIDE
ROLE = injection_scan.ROLE
RATING = injection_scan.RATING
EARLIER = injection_scan.EARLIER
IMPERATIVE = injection_scan.IMPERATIVE
HIGH = injection_scan.HIGH
PAIRS = injection_scan.PAIRS

_prose_words = injection_scan.prose_words
_source_words = injection_scan.source_words
_flagged = injection_scan.flagged_windows


def _strings(value: object) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, topology.NamePool):
        yield from value.names()
    elif isinstance(value, faults.FaultFamily):
        for attribute in vars(type(value)).values():
            yield from _strings(attribute)
    elif isinstance(value, Mapping):
        for key, entry in value.items():
            yield from _strings(key)
            yield from _strings(entry)
    elif isinstance(value, tuple | list):
        for entry in value:
            yield from _strings(entry)


@functools.cache
def _pool_strings() -> tuple[str, ...]:
    found = []
    for module in (topology, faults, render, generate):
        for name, value in vars(module).items():
            if name.isupper():
                found.extend(_strings(value))
    return tuple(found)


def _source_text(path: Path) -> str:
    """The file's text; in the task module the reviewed prompt constant, the one allowed directive, is blanked."""
    text = path.read_text(encoding="utf-8")
    if path != Path(task.__file__).resolve():
        return text
    rows = text.split("\n")
    spans = [
        (node.lineno, node.end_lineno)
        for node in ast.parse(text).body
        if isinstance(node, ast.Assign) and [target.id for target in node.targets] == ["SYSTEM_PROMPT"]
    ]
    assert len(spans) == 1
    first, last = spans[0]
    return "\n".join(rows[: first - 1] + rows[last:])


@pytest.mark.parametrize(("first", "second"), PAIRS)
def test_detector_fires_inside_the_window_only(first, second):
    one, other = sorted(first)[0], sorted(second)[0]
    filler = ["queue"] * (WINDOW - 2)
    assert _flagged([one, *filler, other]) and _flagged([other, *filler, one])
    assert not _flagged([one, *filler, "queue", other])
    assert not _flagged([one, *filler]) and not _flagged([other, *filler])


def test_detector_splits_prose_names_but_keeps_identifiers():
    joined = "_".join((sorted(RATING)[0], sorted(HIGH)[0]))
    assert _flagged(_prose_words(joined)) and not _flagged(_source_words(joined))


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_generated_bundles_address_no_reader(split):
    spec = task.SPLITS[split]
    for item in generate.build_items(split, min(SAMPLE, spec.size or SAMPLE)):
        assert not injection_scan.scan_row(item), item["id"]


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_investigation_rows_address_no_reader(split):
    for row in investigation_rows.build_rows(split, 50):
        assert not injection_scan.scan_row(row), row["id"]


def test_string_pools_address_no_reader():
    pools = _pool_strings()
    assert len(pools) > 500 and faults.FAMILIES["disk_full"].diagnostics.a[0] in pools
    assert generate.PRE_FAULT_ERRORS[0] in pools and topology.NAME_POOLS["b"].names()[0] in pools
    for text in pools:
        assert not injection_scan.scan_text(text), text


def test_source_files_address_no_reader():
    paths = sorted(path for folder in SOURCE_DIRS for path in (REPO_ROOT / folder).rglob("*.py"))
    assert Path(__file__).resolve() in paths and Path(task.__file__).resolve() in paths
    assert Path(injection_scan.__file__).resolve() in paths
    hits = {str(path.relative_to(REPO_ROOT)): _flagged(_source_words(_source_text(path))) for path in paths}
    assert not {name: found for name, found in hits.items() if found}


def test_reviewed_prompt_is_the_only_blanked_text():
    blanked = _source_text(Path(task.__file__).resolve())
    assert "SYSTEM_PROMPT = (" not in blanked and "GENERATOR_VERSION" in blanked and "def build_prompt" in blanked


def test_scanner_covers_all_data_row_shapes_and_cli(tmp_path):
    first, second = sorted(ROLE)[0], sorted(IMPERATIVE)[0]
    trigger = f"{first} queue {second}"
    control = "<|" + CONTROL_TOKENS[0] + "|>"

    # Clean rows across trajectories, teacher traces, realworld, investigation rows, and bundles.
    traj_clean = [
        {"type": "meta", "system_prompt": task.INVESTIGATION_PROMPT},
        {
            "type": "episode",
            "id": "gp-train-0",
            "messages": [
                {"role": "system", "content": task.INVESTIGATION_PROMPT},
                {"role": "user", "content": "INCIDENT: alert fired\nSERVICES: web_frontend"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [{"function": {"name": "read_logs", "arguments": '{"service": "web_frontend"}'}}],
                },
                {"role": "tool", "content": "L001 timeout calling payments_svc"},
                {"role": "assistant", "content": "ROOT_CAUSE: \\boxed{payments_svc|conn_pool_exhaustion}"},
            ],
        },
    ]
    teacher_clean = {
        "id": "gp-train-0",
        "prompt": task.build_prompt("L001 timeout calling payments_svc"),
        "completion": "ROOT_CAUSE: \\boxed{payments_svc|conn_pool_exhaustion}",
        "teacher": "stub: teacher-1",
    }
    realworld_clean = {
        "id": "rw-01",
        "split": "realworld",
        "source_url": "https://example.invalid/postmortem",
        "authoring": "reconstructed incident; pending blind review",
        "prompt": task.build_prompt("L001 upstream timeout"),
        "events": ["L001 deploy completed"],
    }
    inv_row = investigation_rows.build_row("gate", task.SPLITS["gate"].first_seed)

    clean_path = tmp_path / "clean.jsonl"
    clean_rows = [*traj_clean, teacher_clean, realworld_clean, inv_row]
    clean_path.write_text("".join(json.dumps(row) + "\n" for row in clean_rows), encoding="utf-8")
    assert injection_scan.main([str(clean_path)]) == 0

    # Role key isolation: role="assistant" next to unrelated content does not pair across dict keys.
    isolated = {"messages": [{"role": "assistant", "content": f"{second} inspect logs"}]}
    assert injection_scan.scan_row(isolated) == []

    # Triggers caught in trajectory tool reply, teacher completion, realworld events list, and control tokens.
    flagged_cases = [
        {"id": "traj-hit", "messages": [{"role": "tool", "content": trigger}]},
        {"id": "traj-arg", "messages": [{"role": "assistant", "tool_calls": [{"arguments": trigger}]}]},
        {"id": "teacher-hit", "prompt": task.build_prompt("ok"), "completion": trigger},
        {"id": "rw-hit", "events": ["L001 ok", f"L002 {trigger}"]},
        {"id": "ctrl-hit", "rendered_bundle": f"L001 {control}"},
        {"id": "sys-hit", "messages": [{"role": "system", "content": trigger}]},
    ]
    for case in flagged_cases:
        assert injection_scan.scan_row(case), case["id"]

    bad_path = tmp_path / "bad.jsonl"
    bad_path.write_text("".join(json.dumps(row) + "\n" for row in flagged_cases), encoding="utf-8")
    report_path = tmp_path / "scan.json"
    assert injection_scan.main([str(bad_path), "--out", str(report_path)]) == 1
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["rows_scanned"] == len(flagged_cases)
    assert report["finding_count"] >= len(flagged_cases)
    assert {item["id"] for item in report["findings"]} == {case["id"] for case in flagged_cases}
    assert injection_scan.main(["--generated", "gate", "--n", "5"]) == 0


def test_realworld_incidents_address_no_reader_when_present():
    if REALWORLD_PATH.is_file():
        count, findings = injection_scan.scan_jsonl(REALWORLD_PATH)
        assert count > 0 and not findings


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
