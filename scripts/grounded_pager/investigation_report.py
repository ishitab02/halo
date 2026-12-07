"""Summary of an investigation eval from the trajectories file of Halo's ``eval_env.py``: the scorer's metrics, how
episodes ended, how the tools were used, and the split by fault family. Run: ``python
scripts/grounded_pager/investigation_report.py trajectories.jsonl``."""

import argparse
import json
import statistics
import sys
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate  # noqa: E402
from scripts.grounded_pager.investigation import CALLS_KEY, OUTCOME_METRICS, SCORES_KEY  # noqa: E402


def _split_and_seed(item_id: str) -> tuple[str, int]:
    """Row ids read ``gp-<split>-<seed>``; a split name may hold no dash."""
    _, split, seed = item_id.split("-")
    return split, int(seed)


def _called_services(messages: list[dict]) -> list[str]:
    services = []
    for message in messages:
        for call in message.get("tool_calls") or []:
            arguments = call.get("function", {}).get("arguments") or call.get("arguments") or {}
            if isinstance(arguments, str):
                try:
                    arguments = json.loads(arguments)
                except json.JSONDecodeError:
                    continue
            if isinstance(arguments, dict) and isinstance(arguments.get("service"), str):
                services.append(arguments["service"])
    return services


def episode_facts(episode: dict) -> dict:
    """The per-episode facts the summary averages: a model that never answered scores zero."""
    info = episode["info"]
    split, seed = _split_and_seed(str(episode["id"]))
    incident = generate.build_incident(split, seed)
    scores = info.get(SCORES_KEY) or dict.fromkeys(OUTCOME_METRICS, 0.0)
    services = _called_services(episode.get("messages") or [])
    return {
        "fault_family": incident.item["fault_family"],
        "completed": float(bool(info.get("completed"))),
        "truncated": float(bool(episode.get("truncated"))),
        "tool_calls": float(info.get(CALLS_KEY, 0)),
        "used_tools": float(info.get(CALLS_KEY, 0) > 0),
        "queried_root": float(incident.item["root_service"] in services),
        **{name: float(scores[name]) for name in OUTCOME_METRICS},
    }


def _means(rows: list[dict], keys: tuple[str, ...]) -> dict[str, float]:
    return {key: round(statistics.fmean(row[key] for row in rows), 4) for key in keys}


def summarize(episodes: list[dict]) -> dict:
    """Means over the episodes the model played; an episode the driver lost (``generation_error``) is listed apart, as
    Halo's own summary does. Raises when an episode never ran (no ``info``: Halo's eval caught an exception from the
    environment), since that is a fault in the environment, not a score."""
    if not episodes:
        raise ValueError("the trajectories file holds no episode")
    crashed = [str(episode["id"]) for episode in episodes if "info" not in episode]
    if crashed:
        raise ValueError(f"{len(crashed)} episodes raised in the environment ({', '.join(crashed[:5])}); see eval.log")
    lost = [str(episode["id"]) for episode in episodes if "info" in episode and episode.get("generation_error")]
    played = [episode for episode in episodes if "info" in episode and not episode.get("generation_error")]
    if not played:
        raise ValueError(f"no episode was played: all {len(lost)} were lost by the driver")
    facts = [episode_facts(episode) for episode in played]
    keys = ("completed", "truncated", "used_tools", "tool_calls", "queried_root", *OUTCOME_METRICS)
    by_family = defaultdict(list)
    for row in facts:
        by_family[row["fault_family"]].append(row)
    return {
        "n": len(facts),
        "lost": lost,
        **_means(facts, keys),
        "by_fault_family": {
            family: {"n": len(rows), **_means(rows, ("exact_acc", "grounded_correct", "tool_calls"))}
            for family, rows in sorted(by_family.items())
        },
    }


def read_episodes(path: Path) -> list[dict]:
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return [line for line in lines if line.get("type") == "episode"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trajectories", type=Path)
    args = parser.parse_args()
    print(json.dumps(summarize(read_episodes(args.trajectories)), indent=2))


if __name__ == "__main__":
    main()
