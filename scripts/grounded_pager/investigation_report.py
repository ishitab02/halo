"""Summary and paired comparison of investigation eval trajectories: outcome metrics, valid tool-call rate, tool
calls per correct answer, 3-seed aggregation, and paired base-vs-trained confidence intervals. Run: ``python
scripts/grounded_pager/investigation_report.py trajectories.jsonl`` or ``--base ... --trained ...``."""

import argparse
import functools
import json
import math
import random
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate, task  # noqa: E402
from scripts.grounded_pager.investigation import (  # noqa: E402
    CALLS_KEY,
    OUTCOME_METRICS,
    QUERIES,
    SCORES_KEY,
    SERVICE_PARAMETER,
)

VALID_TOOLS = frozenset(query.name for query in QUERIES)
SUMMARY_REPORT_METRICS = (
    "completed",
    "truncated",
    "used_tools",
    "tool_calls",
    "queried_root",
    "empty_turns_rate",
    "length_capped_rate",
    "valid_tool_call_rate",
    "tool_calls_per_correct_answer",
    "tool_calls_per_grounded_correct",
    "ungrounded_share",
    *OUTCOME_METRICS,
)
PAIRED_METRICS = (
    *OUTCOME_METRICS,
    "completed",
    "truncated",
    "used_tools",
    "tool_calls",
    "queried_root",
    "empty_turns_rate",
    "length_capped_rate",
    "valid_tool_call_rate",
)
DEFAULT_CONFIDENCE = 0.95
DEFAULT_BOOTSTRAP_SAMPLES = 2000
DEFAULT_CI_SEED = 0

_REALWORLD_PATH = Path(__file__).resolve().parent / "realworld" / "incidents.jsonl"
_TOOL_CALL_TAG = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_SERVICE_MAP_HEADER = "SERVICE MAP:"
_METRICS_HEADER_PREFIX = "METRICS"
_LOGS_HEADER = "LOGS:"
_METRIC_LINE = re.compile(r"^L\d{3}\s+(\S+)\s+")
_LOG_LINE = re.compile(r"^L\d{3}\s+\S+\s+(\S+)\s+")


def _split_and_seed(item_id: str) -> tuple[str, int] | None:
    """Parse ``gp-<split>-<seed>`` when ``split`` is a generator split in ``task.SPLITS``; else ``None``."""
    parts = item_id.split("-")
    if len(parts) != 3 or parts[0] != "gp" or parts[1] not in task.SPLITS:
        return None
    try:
        return parts[1], int(parts[2])
    except ValueError:
        return None


@functools.lru_cache(maxsize=2048)
def _build_incident_cached(split: str, seed: int) -> generate.Incident:
    return generate.build_incident(split, seed)


@functools.lru_cache(maxsize=4)
def _realworld_index_cached(path_str: str, mtime_ns: int) -> dict[str, tuple[str, str, frozenset[str]]]:
    del mtime_ns
    index: dict[str, tuple[str, str, frozenset[str]]] = {}
    for line in Path(path_str).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        item = json.loads(line)
        root_service, fault_family = item["answer"].split("|", 1)
        services: set[str] = {root_service}
        if isinstance(item.get("topology"), dict):
            topo = item["topology"]
            for svc in topo.get("services") or topo.get("kinds") or ():
                services.add(str(svc))
            for pair in topo.get("edges") or ():
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    services.update((str(pair[0]), str(pair[1])))
        prompt = item.get("prompt")
        if isinstance(prompt, list):
            user_text = next((msg.get("content", "") for msg in prompt if msg.get("role") == "user"), "")
            section = ""
            for raw in user_text.splitlines():
                if raw == _SERVICE_MAP_HEADER:
                    section = _SERVICE_MAP_HEADER
                elif raw.startswith("EVENTS:"):
                    section = "EVENTS"
                elif raw.startswith(_METRICS_HEADER_PREFIX) and raw.endswith(":"):
                    section = _METRICS_HEADER_PREFIX
                elif raw == _LOGS_HEADER:
                    section = _LOGS_HEADER
                elif section == _SERVICE_MAP_HEADER and " -> " in raw:
                    caller, callees = raw.split(" -> ", 1)
                    services.add(caller.strip())
                    services.update(part.strip() for part in callees.split(",") if part.strip())
                elif section == _METRICS_HEADER_PREFIX and (m := _METRIC_LINE.match(raw)):
                    services.add(m.group(1).rstrip(":"))
                elif section == _LOGS_HEADER and (m := _LOG_LINE.match(raw)):
                    services.add(m.group(1).rstrip(":"))
        index[str(item["id"])] = (fault_family, root_service, frozenset(svc for svc in services if svc))
    return index


def _incident_metadata(episode: dict) -> tuple[str, str, frozenset[str]]:
    """Resolve ``(fault_family, root_service, topology_services)`` for one episode."""
    info = episode.get("info") or {}
    if all(key in info for key in ("fault_family", "root_service", "topology_services")):
        return (
            str(info["fault_family"]),
            str(info["root_service"]),
            frozenset(str(svc) for svc in info["topology_services"]),
        )
    item_id = str(episode["id"])
    parsed = _split_and_seed(item_id)
    if parsed is not None:
        split, seed = parsed
        incident = _build_incident_cached(split, seed)
        return incident.item["fault_family"], incident.item["root_service"], frozenset(incident.topology.services)
    if _REALWORLD_PATH.is_file():
        index = _realworld_index_cached(str(_REALWORLD_PATH), _REALWORLD_PATH.stat().st_mtime_ns)
        if item_id in index:
            return index[item_id]
    raise ValueError(f"cannot resolve topology and label for episode {item_id!r}")


def _parse_call_dict(call: dict) -> tuple[str, dict | None]:
    fn = call.get("function") if isinstance(call.get("function"), dict) else {}
    name = fn.get("name") or call.get("name") or ""
    raw_args = fn.get("arguments") if "arguments" in fn else call.get("arguments")
    if isinstance(raw_args, dict):
        return str(name), raw_args
    if isinstance(raw_args, str):
        try:
            loaded = json.loads(raw_args)
        except json.JSONDecodeError:
            return str(name), None
        return str(name), loaded if isinstance(loaded, dict) else None
    return str(name), None


def _inspect_tool_calls(messages: list[dict], valid_services: frozenset[str]) -> tuple[list[str], int, int]:
    """Return ``(called_services, attempts, valid_calls)`` over all assistant turns."""
    services: list[str] = []
    attempts = 0
    valid = 0
    for message in messages:
        tool_calls = message.get("tool_calls") or []
        for call in tool_calls:
            attempts += 1
            name, parsed_args = _parse_call_dict(call)
            if isinstance(parsed_args, dict) and isinstance(parsed_args.get(SERVICE_PARAMETER), str):
                services.append(parsed_args[SERVICE_PARAMETER])
            clean_args = (
                isinstance(parsed_args, dict)
                and set(parsed_args) == {SERVICE_PARAMETER}
                and isinstance(parsed_args[SERVICE_PARAMETER], str)
            )
            if clean_args and name in VALID_TOOLS and parsed_args[SERVICE_PARAMETER] in valid_services:
                valid += 1

        cut_calls = message.get("cut_tool_calls") or []
        attempts += len(cut_calls)

        if message.get("role") == "assistant" and not cut_calls:
            content = message.get("content") or ""
            closed = _TOOL_CALL_TAG.findall(content)
            attempts += len(closed)
            remainder = _TOOL_CALL_TAG.sub("", content)
            if "<tool_call>" in remainder:
                attempts += remainder.count("<tool_call>")
    return services, attempts, valid


def episode_facts(episode: dict) -> dict[str, Any]:
    """The per-episode facts the summary averages: an unanswered episode yields zero on outcomes."""
    info = episode["info"]
    fault_family, root_service, valid_services = _incident_metadata(episode)
    scores = info.get(SCORES_KEY) or dict.fromkeys(OUTCOME_METRICS, 0.0)
    services, attempts, valid_calls = _inspect_tool_calls(episode.get("messages") or [], valid_services)
    eval_stats = info.get("eval_stats") or {}
    empty_turns = eval_stats.get("empty_turns") or info.get("empty_turns") or 0
    length_capped = bool(
        eval_stats.get("length_capped") or eval_stats.get("length_cutoff_turns") or info.get("length_cutoff_turns")
    )
    ungrounded = float(float(scores["exact_acc"]) >= 1.0 and float(scores["grounded_correct"]) < 1.0)
    return {
        "id": str(episode["id"]),
        "fault_family": fault_family,
        "completed": float(bool(info.get("completed"))),
        "truncated": float(bool(episode.get("truncated"))),
        "tool_calls": float(info.get(CALLS_KEY, 0)),
        "used_tools": float(info.get(CALLS_KEY, 0) > 0),
        "queried_root": float(root_service in services),
        "empty_turns_rate": float(bool(empty_turns)),
        "length_capped_rate": float(length_capped),
        "ungrounded_correct": ungrounded,
        "tool_call_attempts": float(attempts),
        "valid_tool_calls": float(valid_calls),
        **{name: float(scores[name]) for name in OUTCOME_METRICS},
    }


def _means(rows: list[dict[str, Any]], keys: tuple[str, ...]) -> dict[str, float]:
    return {key: round(statistics.fmean(row[key] for row in rows), 4) for key in keys}


def _valid_rate(rows: list[dict[str, Any]]) -> float | None:
    attempts = sum(row["tool_call_attempts"] for row in rows)
    if not attempts:
        return None
    return round(sum(row["valid_tool_calls"] for row in rows) / attempts, 4)


def _calls_per_solve(rows: list[dict[str, Any]], metric: str) -> float | None:
    solved = [row["tool_calls"] for row in rows if row[metric] >= 1.0]
    return round(statistics.fmean(solved), 4) if solved else None


def _validate_and_split_episodes(episodes: list[dict]) -> tuple[list[dict], list[str]]:
    if not episodes:
        raise ValueError("the trajectories file holds no episode")
    crashed = [str(episode["id"]) for episode in episodes if "info" not in episode]
    if crashed:
        raise ValueError(f"{len(crashed)} episodes raised in the environment ({', '.join(crashed[:5])}); see eval.log")
    lost = [str(episode["id"]) for episode in episodes if "info" in episode and episode.get("generation_error")]
    played = [episode for episode in episodes if "info" in episode and not episode.get("generation_error")]
    if not played:
        raise ValueError(f"no episode was played: all {len(lost)} were lost by the driver")
    return played, lost


def summarize(episodes: list[dict]) -> dict[str, Any]:
    """Summarize played episodes: outcomes, tool validity rate, calls per solve, and fault-family breakdown."""
    played, lost = _validate_and_split_episodes(episodes)
    facts = [episode_facts(episode) for episode in played]
    keys = (
        "completed",
        "truncated",
        "used_tools",
        "tool_calls",
        "queried_root",
        "empty_turns_rate",
        "length_capped_rate",
        *OUTCOME_METRICS,
    )
    by_family: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for row in facts:
        by_family[row["fault_family"]].append(row)
    exact_sum = sum(row["exact_acc"] for row in facts)
    ungrounded_sum = sum(row["ungrounded_correct"] for row in facts)
    return {
        "n": len(facts),
        "lost": lost,
        **_means(facts, keys),
        "total_tool_call_attempts": int(sum(row["tool_call_attempts"] for row in facts)),
        "total_valid_tool_calls": int(sum(row["valid_tool_calls"] for row in facts)),
        "valid_tool_call_rate": _valid_rate(facts),
        "tool_calls_per_correct_answer": _calls_per_solve(facts, "exact_acc"),
        "tool_calls_per_grounded_correct": _calls_per_solve(facts, "grounded_correct"),
        "ungrounded_share": round(ungrounded_sum / exact_sum, 4) if exact_sum else None,
        "by_fault_family": {
            family: {
                "n": len(rows),
                **_means(rows, ("exact_acc", "grounded_correct", "tool_calls")),
                "valid_tool_call_rate": _valid_rate(rows),
                "tool_calls_per_correct_answer": _calls_per_solve(rows, "exact_acc"),
            }
            for family, rows in sorted(by_family.items())
        },
    }


def aggregate_summaries(per_seed: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Mean and sample standard deviation across seed summaries for every metric in ``SUMMARY_REPORT_METRICS``."""
    if not per_seed:
        raise ValueError("aggregate_summaries requires at least one seed summary")
    mean: dict[str, float | None] = {}
    std: dict[str, float | None] = {}
    for metric in SUMMARY_REPORT_METRICS:
        values = [summary[metric] for summary in per_seed.values() if summary.get(metric) is not None]
        mean[metric] = round(statistics.fmean(values), 4) if values else None
        std[metric] = round(statistics.stdev(values), 4) if len(values) > 1 else None
    return {
        "n_seeds": len(per_seed),
        "mean": mean,
        "std": std,
        "per_seed": per_seed,
    }


def read_trajectory_file(path: Path) -> tuple[dict[str, Any], list[dict]]:
    """Return ``(meta_dict, episode_dicts)`` from a trajectory JSONL file."""
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    meta = next((line for line in lines if line.get("type") == "meta"), {})
    episodes = [line for line in lines if line.get("type") == "episode"]
    return meta, episodes


def read_episodes(path: Path) -> list[dict]:
    return read_trajectory_file(path)[1]


def _seed_key(meta: dict[str, Any], episodes: list[dict], fallback_index: int) -> str:
    if meta.get("seed") is not None:
        return str(meta["seed"])
    seeds = {ep.get("sampling_seed") for ep in episodes if ep.get("sampling_seed") is not None}
    if len(seeds) == 1:
        return str(next(iter(seeds)))
    return str(fallback_index)


def summarize_files(paths: list[Path]) -> dict[str, Any]:
    """Aggregate one or more per-seed trajectory files."""
    per_seed: dict[str, dict[str, Any]] = {}
    for index, path in enumerate(paths):
        meta, episodes = read_trajectory_file(path)
        label = _seed_key(meta, episodes, index)
        if label in per_seed:
            label = f"{label}#{index}"
        per_seed[label] = summarize(episodes)
    return {"files": [str(path) for path in paths], **aggregate_summaries(per_seed)}


def _item_level_facts(
    runs: list[list[dict]], seed_labels: list[str] | None = None
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Aggregate per-episode facts into item-level means across seeds, plus per-seed summaries."""
    per_seed: dict[str, dict[str, Any]] = {}
    by_id: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for idx, episodes in enumerate(runs):
        played, _ = _validate_and_split_episodes(episodes)
        seed_label = seed_labels[idx] if seed_labels is not None else _seed_key({}, played, idx)
        if seed_label in per_seed:
            seed_label = f"{seed_label}#{idx}"
        per_seed[seed_label] = summarize(episodes)
        for ep in played:
            fact = episode_facts(ep)
            by_id[fact["id"]].append(fact)

    item_means: dict[str, dict[str, Any]] = {}
    scalar_keys = (
        *OUTCOME_METRICS,
        "completed",
        "truncated",
        "used_tools",
        "tool_calls",
        "queried_root",
        "empty_turns_rate",
        "length_capped_rate",
    )
    for item_id, rows in by_id.items():
        attempts = sum(row["tool_call_attempts"] for row in rows)
        valid = sum(row["valid_tool_calls"] for row in rows)
        item_means[item_id] = {
            "fault_family": rows[0]["fault_family"],
            "valid_tool_call_rate": (valid / attempts) if attempts else None,
            **{key: statistics.fmean(row[key] for row in rows) for key in scalar_keys},
        }
    return item_means, per_seed


def _paired_bootstrap_ci(
    deltas: list[float],
    *,
    confidence: float,
    n_bootstrap: int,
    ci_seed: int,
    sampled_indices: list[list[int]] | None = None,
) -> tuple[float | None, float | None]:
    n = len(deltas)
    if n < 2:
        return None, None
    if min(deltas) == max(deltas):
        val = round(deltas[0], 4)
        return val, val
    if sampled_indices is None:
        rng = random.Random(ci_seed)
        means = sorted(sum(rng.choices(deltas, k=n)) / n for _ in range(n_bootstrap))
    else:
        means = sorted(sum(deltas[idx] for idx in draw) / n for draw in sampled_indices)
    alpha = 1.0 - confidence
    low_idx = max(0, int((alpha / 2.0) * n_bootstrap))
    high_idx = min(n_bootstrap - 1, int((1.0 - alpha / 2.0) * n_bootstrap))
    return round(means[low_idx], 4), round(means[high_idx], 4)


def _paired_metric_stats(
    pairs: list[tuple[float, float]],
    *,
    confidence: float,
    n_bootstrap: int,
    ci_seed: int,
    sampled_indices: list[list[int]] | None = None,
) -> dict[str, Any]:
    if not pairs:
        return {
            "n": 0,
            "base_mean": None,
            "trained_mean": None,
            "diff": None,
            "se": None,
            "ci_low": None,
            "ci_high": None,
            "significant": False,
        }
    base_mean = statistics.fmean(base for base, _ in pairs)
    trained_mean = statistics.fmean(trained for _, trained in pairs)
    deltas = [trained - base for base, trained in pairs]
    diff = trained_mean - base_mean
    se = round(statistics.stdev(deltas) / math.sqrt(len(deltas)), 4) if len(deltas) > 1 else None
    ci_low, ci_high = _paired_bootstrap_ci(
        deltas, confidence=confidence, n_bootstrap=n_bootstrap, ci_seed=ci_seed, sampled_indices=sampled_indices
    )
    significant = bool(ci_low is not None and ci_high is not None and (ci_low > 0.0 or ci_high < 0.0))
    return {
        "n": len(pairs),
        "base_mean": round(base_mean, 4),
        "trained_mean": round(trained_mean, 4),
        "diff": round(diff, 4),
        "se": se,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "significant": significant,
    }


def compare_paired(
    base_runs: list[list[dict]],
    trained_runs: list[list[dict]],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    ci_seed: int = DEFAULT_CI_SEED,
    base_seed_labels: list[str] | None = None,
    trained_seed_labels: list[str] | None = None,
) -> dict[str, Any]:
    """Compare ``base_runs`` and ``trained_runs`` on matched item IDs with item-level paired bootstrap CIs."""
    if not 0.0 < confidence < 1.0:
        raise ValueError(f"confidence must lie in (0, 1), got {confidence!r}")
    if n_bootstrap < 100:
        raise ValueError(f"n_bootstrap must be >= 100, got {n_bootstrap!r}")
    base_items, base_per_seed = _item_level_facts(base_runs, seed_labels=base_seed_labels)
    trained_items, trained_per_seed = _item_level_facts(trained_runs, seed_labels=trained_seed_labels)

    paired_ids = sorted(base_items.keys() & trained_items.keys())
    if not paired_ids:
        raise ValueError("no common item ids between base and trained episodes")

    rng = random.Random(ci_seed)
    n_paired = len(paired_ids)
    sampled_indices = [rng.choices(range(n_paired), k=n_paired) for _ in range(n_bootstrap)] if n_paired >= 2 else None

    paired_diff: dict[str, Any] = {}
    for metric in PAIRED_METRICS:
        if metric == "valid_tool_call_rate":
            pairs = [
                (base_items[item_id][metric], trained_items[item_id][metric])
                for item_id in paired_ids
                if base_items[item_id][metric] is not None and trained_items[item_id][metric] is not None
            ]
            paired_diff[metric] = _paired_metric_stats(
                pairs,
                confidence=confidence,
                n_bootstrap=n_bootstrap,
                ci_seed=ci_seed,
                sampled_indices=None,
            )
        else:
            pairs = [(base_items[item_id][metric], trained_items[item_id][metric]) for item_id in paired_ids]
            paired_diff[metric] = _paired_metric_stats(
                pairs,
                confidence=confidence,
                n_bootstrap=n_bootstrap,
                ci_seed=ci_seed,
                sampled_indices=sampled_indices,
            )

    by_family_ids: dict[str, list[str]] = defaultdict(list)
    for item_id in paired_ids:
        by_family_ids[base_items[item_id]["fault_family"]].append(item_id)
    by_family_diff = {
        family: {
            metric: _paired_metric_stats(
                [(base_items[item_id][metric], trained_items[item_id][metric]) for item_id in ids],
                confidence=confidence,
                n_bootstrap=n_bootstrap,
                ci_seed=ci_seed,
            )
            for metric in ("exact_acc", "grounded_correct")
        }
        for family, ids in sorted(by_family_ids.items())
    }

    return {
        "n_paired": n_paired,
        "unpaired_base": sorted(base_items.keys() - trained_items.keys()),
        "unpaired_trained": sorted(trained_items.keys() - base_items.keys()),
        "confidence": confidence,
        "ci_method": "paired_bootstrap",
        "n_bootstrap": n_bootstrap,
        "ci_seed": ci_seed,
        "base": aggregate_summaries(base_per_seed),
        "trained": aggregate_summaries(trained_per_seed),
        "paired_diff": paired_diff,
        "by_fault_family_diff": by_family_diff,
    }


def compare_files(
    base_paths: list[Path],
    trained_paths: list[Path],
    *,
    confidence: float = DEFAULT_CONFIDENCE,
    n_bootstrap: int = DEFAULT_BOOTSTRAP_SAMPLES,
    ci_seed: int = DEFAULT_CI_SEED,
) -> dict[str, Any]:
    """Run :func:`compare_paired` on lists of per-seed trajectory JSONL files."""
    base_loaded = [read_trajectory_file(path) for path in base_paths]
    trained_loaded = [read_trajectory_file(path) for path in trained_paths]
    base_runs = [episodes for _, episodes in base_loaded]
    trained_runs = [episodes for _, episodes in trained_loaded]
    base_labels = [_seed_key(meta, episodes, idx) for idx, (meta, episodes) in enumerate(base_loaded)]
    trained_labels = [_seed_key(meta, episodes, idx) for idx, (meta, episodes) in enumerate(trained_loaded)]
    report = compare_paired(
        base_runs,
        trained_runs,
        confidence=confidence,
        n_bootstrap=n_bootstrap,
        ci_seed=ci_seed,
        base_seed_labels=base_labels,
        trained_seed_labels=trained_labels,
    )
    return {
        "base_files": [str(path) for path in base_paths],
        "trained_files": [str(path) for path in trained_paths],
        **report,
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "trajectories",
        nargs="*",
        type=Path,
        help="One trajectory JSONL file (single summary) or multiple per-seed files (seed aggregation).",
    )
    parser.add_argument("--base", nargs="+", type=Path, help="Base model trajectory JSONL file(s) for paired diff.")
    parser.add_argument(
        "--trained", nargs="+", type=Path, help="Trained model trajectory JSONL file(s) for paired diff."
    )
    parser.add_argument("--confidence", type=float, default=DEFAULT_CONFIDENCE)
    parser.add_argument("--bootstrap_samples", type=int, default=DEFAULT_BOOTSTRAP_SAMPLES)
    parser.add_argument("--ci_seed", type=int, default=DEFAULT_CI_SEED)
    args = parser.parse_args(argv)
    if (args.base is None) != (args.trained is None):
        parser.error("--base and --trained are passed together")
    if args.base is not None and args.trajectories:
        parser.error("pass either positional trajectories or --base/--trained, not both")
    if args.base is None and not args.trajectories:
        parser.error("pass trajectories or --base and --trained")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    if args.base is not None:
        report = compare_files(
            args.base,
            args.trained,
            confidence=args.confidence,
            n_bootstrap=args.bootstrap_samples,
            ci_seed=args.ci_seed,
        )
    elif len(args.trajectories) == 1:
        report = summarize(read_episodes(args.trajectories[0]))
    else:
        report = summarize_files(args.trajectories)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
