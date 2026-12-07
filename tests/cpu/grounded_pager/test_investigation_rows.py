"""Investigation rows carry the opening alone, full provenance, bundle SHA-256, and optional rendered_bundle and
teacher, and the command line writes the same rows as the library."""

import hashlib
import json
import re
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.grounded_pager import generate, investigation_rows, task

REPO_ROOT = Path(__file__).resolve().parents[3]
PROVENANCE_KEYS = {
    "id",
    "split",
    "seed",
    "generator_version",
    "fault_family",
    "topology_hash",
    "n_services",
    "n_lines",
    "red_herrings",
}


@pytest.mark.parametrize("split", ("train", "gate", "heldout"))
def test_rows_rebuild_their_incident(split):
    for row in investigation_rows.build_rows(split, 20):
        incident = generate.build_incident(row["split"], row["seed"])
        item = incident.item
        for key in PROVENANCE_KEYS:
            assert row[key] == item[key]
        assert row["answer"] == item["answer"]
        assert row["prompt"].startswith("INCIDENT: alert ") and not task.LINE_ID_PATTERN.search(row["prompt"])
        assert "->" not in row["prompt"]
        assert row["rendered_bundle"] == incident.bundle.text
        assert re.fullmatch(r"[0-9a-f]{64}", row["bundle_sha256"])
        assert row["bundle_sha256"] == hashlib.sha256(incident.bundle.text.encode("utf-8")).hexdigest()
        assert "teacher" not in row


def test_optional_bundle_omission_and_teacher_stamp():
    full = investigation_rows.build_row("gate", task.SPLITS["gate"].first_seed)
    compact = investigation_rows.build_row(
        "gate", task.SPLITS["gate"].first_seed, teacher="nebius: Qwen/Qwen3-235B", include_bundle=False
    )
    assert "rendered_bundle" not in compact
    assert compact["bundle_sha256"] == full["bundle_sha256"]
    assert compact["teacher"] == "nebius: Qwen/Qwen3-235B"
    assert {k: compact[k] for k in PROVENANCE_KEYS} == {k: full[k] for k in PROVENANCE_KEYS}
    with pytest.raises(ValueError, match="teacher"):
        investigation_rows.build_row("gate", task.SPLITS["gate"].first_seed, teacher="  ")


def test_seeds_outside_the_split_are_refused():
    spec = task.SPLITS["test"]
    with pytest.raises(ValueError):
        investigation_rows.build_rows("test", 2, spec.first_seed + spec.size - 1)
    with pytest.raises(ValueError):
        investigation_rows.build_rows("unknown", 1)


def test_cli_writes_the_library_rows(tmp_path):
    out = tmp_path / "nested" / "rows.jsonl"
    command = [sys.executable, str(REPO_ROOT / "scripts/grounded_pager/investigation_rows.py")]
    subprocess.run([*command, "--split", "heldout", "--n", "5", "--out", str(out)], check=True, cwd=tmp_path)
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert rows == investigation_rows.build_rows("heldout", 5)

    compact_out = tmp_path / "compact.jsonl"
    subprocess.run(
        [
            *command,
            "--split",
            "gate",
            "--n",
            "3",
            "--item_seed",
            str(task.SPLITS["gate"].first_seed + 10),
            "--teacher",
            "stub: t1",
            "--no_rendered_bundle",
            "--out",
            str(compact_out),
        ],
        check=True,
        cwd=tmp_path,
    )
    compact_rows = [json.loads(line) for line in compact_out.read_text(encoding="utf-8").splitlines()]
    assert compact_rows == investigation_rows.build_rows(
        "gate", 3, task.SPLITS["gate"].first_seed + 10, teacher="stub: t1", include_bundle=False
    )


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
