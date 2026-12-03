"""The generator is a pure function of (split, seed). The same seed gives identical rows in this process and in a fresh
one with another hash seed; different seeds give different rows."""

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from scripts.grounded_pager import generate, task

REPO_ROOT = Path(__file__).resolve().parents[3]


def _jsonl(items: list[dict]) -> str:
    return "".join(json.dumps(item) + "\n" for item in items)


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_same_seed_gives_identical_rows(split):
    assert _jsonl(generate.build_items(split, 40)) == _jsonl(generate.build_items(split, 40))


def test_different_seeds_give_different_rows():
    items = generate.build_items("gate", 300)
    assert len({item["id"] for item in items}) == 300
    assert len({item["prompt"][1]["content"] for item in items}) == 300


def test_an_item_does_not_depend_on_its_batch():
    first = task.SPLITS["fresh"].first_seed
    batch = generate.build_items("fresh", 5, first_seed=first + 100)
    assert [item["seed"] for item in batch] == list(range(first + 100, first + 105))
    assert batch[3] == generate.build_item("fresh", first + 103)


@pytest.mark.parametrize("hash_seed", ("0", "4242"))
def test_cli_rows_match_across_processes(tmp_path, hash_seed):
    out = tmp_path / "rows.jsonl"
    command = [sys.executable, str(REPO_ROOT / "scripts/grounded_pager/generate.py")]
    command += ["--split", "heldout", "--n", "30", "--item_seed", "1500020", "--out", str(out)]
    subprocess.run(command, check=True, cwd=tmp_path, env={**os.environ, "PYTHONHASHSEED": hash_seed})
    assert out.read_text(encoding="utf-8") == _jsonl(generate.build_items("heldout", 30, first_seed=1_500_020))


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
