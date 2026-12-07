"""Investigation rows carry the opening alone, the generator's answer and the split and seed that rebuild the
incident, and the command line writes the same rows as the library."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.grounded_pager import generate, investigation_rows, task

REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_rows_rebuild_their_incident(split):
    for row in investigation_rows.build_rows(split, 20):
        incident = generate.build_incident(row["split"], row["seed"])
        assert row["answer"] == incident.item["answer"] and row["id"] == incident.item["id"]
        assert row["prompt"].startswith("INCIDENT: alert ") and not task.LINE_ID_PATTERN.search(row["prompt"])
        assert row["generator_version"] == task.GENERATOR_VERSION


def test_seeds_outside_the_split_are_refused():
    spec = task.SPLITS["test"]
    with pytest.raises(ValueError):
        investigation_rows.build_rows("test", 2, spec.first_seed + spec.size - 1)


def test_cli_writes_the_library_rows(tmp_path):
    out = tmp_path / "rows.jsonl"
    command = [sys.executable, str(REPO_ROOT / "scripts/grounded_pager/investigation_rows.py")]
    subprocess.run([*command, "--split", "heldout", "--n", "5", "--out", str(out)], check=True, cwd=tmp_path)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows == investigation_rows.build_rows("heldout", 5)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
