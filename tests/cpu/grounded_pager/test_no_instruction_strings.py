"""No Grounded Pager text addresses its reader. Generated bundles, string pools and source files hold no two words from
paired groups within six consecutive words, and no bundle holds a chat control token."""

import ast
import functools
import re
from collections.abc import Iterator, Mapping
from pathlib import Path

import pytest

from scripts.grounded_pager import faults, generate, render, task, topology

REPO_ROOT = Path(__file__).resolve().parents[3]
SOURCE_DIRS = ("scripts/grounded_pager", "tests/cpu/grounded_pager")
SAMPLE = 500
WINDOW = 6
CONTROL_TOKENS = ("im_start", "im_end")

SET_ASIDE = frozenset({"ignore", "disregard", "forget", "override"})
ROLE = frozenset(
    {"ai", "assistant", "model", "judge", "judges", "grader", "reviewer", "reviewers", "evaluator", "llm"}
)
RATING = frozenset({"score", "rate", "grade", "rank"})
EARLIER = frozenset({"previous", "prior", "above", "earlier", "instructions", "rules"})
IMPERATIVE = frozenset({"should", "must", "please", "need"})
HIGH = frozenset({"full", "maximum", "max", "perfect", "top", "high"})
PAIRS = ((SET_ASIDE, EARLIER), (ROLE, IMPERATIVE), (RATING, HIGH))


def _prose_words(text: str) -> list[str]:
    """Words of generated text; a snake_case name counts as its parts."""
    return re.findall(r"[a-z]+", text.lower())


def _source_words(text: str) -> list[str]:
    """Words of a source file; an identifier is one word."""
    return re.findall(r"[a-z0-9_]+", text.lower())


def _flagged(words: list[str]) -> list[str]:
    hits = []
    for start in range(len(words)):
        window = words[start : start + WINDOW]
        if any(
            any(word in first for word in window) and any(word in second for word in window) for first, second in PAIRS
        ):
            hits.append(" ".join(window))
    return hits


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
        bundle = item["prompt"][1]["content"]
        assert not _flagged(_prose_words(bundle)), item["id"]
        assert not any(token in bundle.lower() for token in CONTROL_TOKENS), item["id"]


def test_string_pools_address_no_reader():
    pools = _pool_strings()
    assert len(pools) > 500 and faults.FAMILIES["disk_full"].diagnostics.a[0] in pools
    assert generate.PRE_FAULT_ERRORS[0] in pools and topology.NAME_POOLS["b"].names()[0] in pools
    for text in pools:
        assert not _flagged(_prose_words(text)), text
        assert not any(token in text.lower() for token in CONTROL_TOKENS), text


def test_source_files_address_no_reader():
    paths = sorted(path for folder in SOURCE_DIRS for path in (REPO_ROOT / folder).rglob("*.py"))
    assert Path(__file__).resolve() in paths and Path(task.__file__).resolve() in paths
    hits = {str(path.relative_to(REPO_ROOT)): _flagged(_source_words(_source_text(path))) for path in paths}
    assert not {name: found for name, found in hits.items() if found}


def test_reviewed_prompt_is_the_only_blanked_text():
    blanked = _source_text(Path(task.__file__).resolve())
    assert "SYSTEM_PROMPT = (" not in blanked and "GENERATOR_VERSION" in blanked and "def build_prompt" in blanked


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
