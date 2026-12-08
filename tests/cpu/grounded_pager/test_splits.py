"""Splits are disjoint by construction: seed ranges, service-name pools and the held-out fault families."""

import functools
import itertools
import re

import pytest

from scripts.grounded_pager import generate, task
from scripts.grounded_pager.topology import NAME_POOLS, QUEUE_NAMES, RESOLVER_NAMES

SAMPLE = 500
SHARED_INFRA = frozenset(RESOLVER_NAMES + QUEUE_NAMES)


@functools.cache
def _incidents(split: str) -> tuple[generate.Incident, ...]:
    spec = task.SPLITS[split]
    count = min(SAMPLE, spec.size or SAMPLE)
    return tuple(generate.build_incident(split, spec.first_seed + offset) for offset in range(count))


def test_seed_ranges_do_not_overlap():
    bounded = {name: spec for name, spec in task.SPLITS.items() if spec.size is not None}
    for (first_name, first), (second_name, second) in itertools.combinations(bounded.items(), 2):
        overlap = range(
            max(first.first_seed, second.first_seed),
            min(first.first_seed + first.size, second.first_seed + second.size),
        )
        assert len(overlap) == 0, f"{first_name} and {second_name} share seeds"
    last_bounded = max(spec.first_seed + spec.size for spec in bounded.values())
    for name, spec in task.SPLITS.items():
        if spec.size is None:
            assert spec.first_seed >= last_bounded, f"open-ended split {name} starts inside a bounded one"


def test_name_pools_are_large_valid_and_disjoint():
    pool_a, pool_b = (NAME_POOLS[key].names() for key in ("a", "b"))
    for names in (pool_a, pool_b):
        assert len(set(names)) == len(names) >= 120
        assert all(re.fullmatch(r"[a-z0-9_]+", name) for name in names + tuple(SHARED_INFRA))
    assert not set(pool_a) & set(pool_b)
    assert not SHARED_INFRA & (set(pool_a) | set(pool_b))


def test_only_training_splits_draw_from_pool_a():
    assert {name for name, spec in task.SPLITS.items() if spec.name_pool == "a"} == {
        "train",
        "train_shared",
        "train_metrics",
    }


@pytest.mark.parametrize("split", tuple(task.SPLITS))
def test_items_use_only_their_pool_and_families(split):
    spec = task.SPLITS[split]
    allowed = set(NAME_POOLS[spec.name_pool].names()) | SHARED_INFRA
    seen_faults = set()
    for incident in _incidents(split):
        assert set(incident.topology.services) <= allowed
        assert incident.item["split"] == split
        seen_faults.add(incident.item["fault_family"])
    assert seen_faults == set(spec.faults)


def test_train_and_eval_share_no_pool_service_name():
    training = ("train", "train_shared", "train_metrics")
    train = {name for split in training for incident in _incidents(split) for name in incident.topology.services}
    train -= SHARED_INFRA
    for split in task.SPLITS:
        if split not in training:
            other = {name for incident in _incidents(split) for name in incident.topology.services}
            assert not train & other, split


def test_heldout_families_never_reach_training_splits():
    assert not set(task.HELDOUT_FAULTS) & set(task.TRAIN_FAULTS)
    for split in ("train", "val", "gate", "test", "fresh"):
        assert not {incident.item["fault_family"] for incident in _incidents(split)} & set(task.HELDOUT_FAULTS)


@pytest.mark.parametrize(
    ("split", "first_seed", "count"),
    [("train", 99_999, 2), ("train", -1, 1), ("test", 1_000_299, 2), ("gate", 949_999, 1), ("fresh", 1_999_999, 1)],
)
def test_seeds_outside_the_split_are_refused(split, first_seed, count):
    with pytest.raises(ValueError, match="outside split"):
        generate.build_items(split, count, first_seed=first_seed)


def test_unknown_split_is_refused():
    with pytest.raises(ValueError, match="unknown split"):
        generate.build_item("realworld", 0)


def test_last_seed_of_a_bounded_split_builds():
    assert generate.build_items("test", 1, first_seed=1_000_299)[0]["id"] == "gp-test-1000299"


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
