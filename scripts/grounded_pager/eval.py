"""The Grounded Pager eval: builds each split's items, samples one completion per item and seed, scores them and writes
per-seed rows and a summary outside the repository."""

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Protocol

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import generate, scoring, task  # noqa: E402

REALWORLD_SPLIT = "realworld"
REALWORLD_PATH = Path(__file__).resolve().parent / "realworld" / "incidents.jsonl"
DEFAULT_ITEM_COUNTS = {
    "test": 300,
    "heldout": 200,
    "gate": 300,
    "val": 200,
    "val_shared": 200,
    "val_metrics": 200,
}
EVAL_SPLITS = (*DEFAULT_ITEM_COUNTS, REALWORLD_SPLIT)
DEFAULT_SPLITS = ("test", "heldout", REALWORLD_SPLIT)
FRESH_SPLITS = {"test": "fresh", "heldout": "fresh_heldout"}
REQUEST_TIMEOUT_SECONDS = 600


@dataclass(frozen=True)
class Sampling:
    temperature: float
    top_p: float
    top_k: int
    max_new_tokens: int


SAMPLING = Sampling(temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=384)


class Backend(Protocol):
    def generate(self, prompts: list[list[dict]], seed: int) -> list[str]: ...


class ChatCompletionsBackend:
    """Samples from an OpenAI-compatible ``/v1/chat/completions`` server, ``concurrency`` requests at a time."""

    def __init__(self, base_url: str, model_name: str, sampling: Sampling, concurrency: int, api_key: str | None):
        root = base_url.rstrip("/")
        self.url = f"{root}/chat/completions" if root.endswith("/v1") else f"{root}/v1/chat/completions"
        self.model_name = model_name
        self.sampling = sampling
        self.concurrency = concurrency
        self.headers = {"Content-Type": "application/json"}
        if api_key is not None:
            self.headers["Authorization"] = f"Bearer {api_key}"

    def generate(self, prompts: list[list[dict]], seed: int) -> list[str]:
        with ThreadPoolExecutor(max_workers=self.concurrency) as pool:
            return list(pool.map(lambda prompt: self._complete(prompt, seed), prompts))

    def _complete(self, prompt: list[dict], seed: int) -> str:
        body = {
            "model": self.model_name,
            "messages": prompt,
            "temperature": self.sampling.temperature,
            "top_p": self.sampling.top_p,
            "top_k": self.sampling.top_k,
            "max_tokens": self.sampling.max_new_tokens,
            "seed": seed,
        }
        request = urllib.request.Request(self.url, data=json.dumps(body).encode(), headers=self.headers)
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as response:
            content = json.load(response)["choices"][0]["message"]["content"]
        # A reasoning model that spends its whole budget thinking returns no content: an empty reply, scored as one.
        return content or ""


def build_transformers_backend(model_name: str, batch_size: int) -> Backend:
    # torch and transformers are absent where the CPU tests run.
    from scripts.grounded_pager.transformers_backend import TransformersBackend  # noqa: PLC0415

    return TransformersBackend(model_name, batch_size, **asdict(SAMPLING))


def model_slug(model_name: str) -> str:
    slug = re.sub(r"[^A-Za-z0-9._-]+", "--", model_name).strip("-.")
    if not slug:
        raise ValueError(f"model_slug: {model_name!r} leaves no directory name")
    return slug


def require_outside_repo(out_dir: Path) -> Path:
    """The resolved output directory; raises when it lies inside the checkout."""
    resolved = out_dir.resolve()
    if resolved.is_relative_to(REPO_ROOT):
        raise ValueError(
            f"--out resolves to {resolved}, inside the repository at {REPO_ROOT}; pass a directory outside"
        )
    return resolved


def get_git_commit() -> str | None:
    """The checkout's HEAD commit, or None when git or the repository metadata is unavailable."""
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True, check=False
        )
    except FileNotFoundError:
        return None
    return result.stdout.strip() if result.returncode == 0 else None


def load_realworld_items() -> list[dict]:
    if not REALWORLD_PATH.is_file():
        raise FileNotFoundError(
            f"the {REALWORLD_SPLIT!r} split reads {REALWORLD_PATH}, which does not exist; "
            f"drop {REALWORLD_SPLIT!r} from --splits or add the file"
        )
    items = [json.loads(line) for line in REALWORLD_PATH.read_text().splitlines() if line.strip()]
    if not items:
        raise ValueError(f"{REALWORLD_PATH} holds no items")
    for item in items:
        if item["split"] != REALWORLD_SPLIT:
            raise ValueError(f"{REALWORLD_PATH}: item {item['id']!r} has split {item['split']!r}")
        if item["prompt"][0] != {"role": "system", "content": task.SYSTEM_PROMPT}:
            raise ValueError(f"{REALWORLD_PATH}: item {item['id']!r} does not open with task.SYSTEM_PROMPT")
        if not task.ANSWER_PATTERN.fullmatch(item["answer"]) or item["answer"].split("|")[1] not in task.FAULTS:
            raise ValueError(f"{REALWORLD_PATH}: item {item['id']!r} has answer {item['answer']!r}")
        gold = set(item["gold_evidence"])
        if not gold or not gold <= scoring.bundle_line_ids(item):
            raise ValueError(f"{REALWORLD_PATH}: item {item['id']!r} has gold evidence missing from its bundle")
    return items


def build_split_items(split: str, n: int, item_seed_offset: int) -> tuple[list[dict], dict]:
    """One split's items and where they came from. A non-zero offset draws ``test`` and ``heldout`` from the fresh
    specs, whose seeds lie past every training seed."""
    if split == REALWORLD_SPLIT:
        items = load_realworld_items()
        return items, {"source": "realworld/incidents.jsonl", "n": len(items)}
    if item_seed_offset < 0:
        raise ValueError(f"--item_seed_offset is {item_seed_offset}; it cannot be negative")
    if item_seed_offset and split not in FRESH_SPLITS:
        raise ValueError(f"--item_seed_offset applies to {sorted(FRESH_SPLITS)} only, not to {split!r}")
    generator_split = FRESH_SPLITS[split] if item_seed_offset else split
    spec = task.SPLITS[generator_split]
    if spec.size is not None and item_seed_offset + n > spec.size:
        raise ValueError(
            f"--n_{split} is {n} at offset {item_seed_offset}, but split {generator_split!r} holds {spec.size} seeds"
        )
    first_seed = spec.first_seed + item_seed_offset
    items = generate.build_items(generator_split, n, first_seed=first_seed)
    return items, {"source": "generator", "generator_split": generator_split, "first_seed": first_seed, "n": n}


def _over_seeds(per_seed: dict[str, dict]) -> tuple[dict, dict]:
    """Mean and sample standard deviation per metric over seeds. The mean is None with no seed, the deviation with
    fewer than two."""
    mean, std = {}, {}
    for metric in scoring.SUMMARY_METRICS:
        values = [summary[metric] for summary in per_seed.values() if summary[metric] is not None]
        mean[metric] = statistics.fmean(values) if values else None
        std[metric] = statistics.stdev(values) if len(values) > 1 else None
    return mean, std


def evaluate(
    backend: Backend,
    model_name: str,
    splits: list[str],
    seeds: list[int],
    out_dir: Path,
    items_by_split: dict[str, list[dict]],
    item_sources: dict[str, dict] | None = None,
) -> dict:
    """Sample, score and write every split under ``out_dir/<model slug>`` and return the summary. Raises if ``out_dir``
    is inside the repository or a backend returns the wrong number of completions."""
    if len(set(seeds)) != len(seeds) or not seeds:
        raise ValueError(f"seeds {seeds} are empty or repeat a value")
    model_dir = require_outside_repo(out_dir) / model_slug(model_name)
    model_dir.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    split_summaries = {}
    for split in splits:
        items = items_by_split[split]
        prompts = [item["prompt"] for item in items]
        per_seed = {}
        for seed in seeds:
            completions = backend.generate(prompts, seed)
            if len(completions) != len(items):
                raise ValueError(f"split {split!r}: {len(completions)} completions for {len(items)} items")
            rows = [
                {"id": item["id"], "split": split, "sampling_seed": seed, "completion": completion}
                | scoring.score_item(item, completion)
                for item, completion in zip(items, completions, strict=True)
            ]
            with (model_dir / f"{split}-seed{seed}.jsonl").open("w") as handle:
                handle.writelines(json.dumps(row) + "\n" for row in rows)
            per_seed[str(seed)] = scoring.summarize(rows)
        mean, std = _over_seeds(per_seed)
        split_summaries[split] = {"n_items": len(items), "mean": mean, "std": std, "per_seed": per_seed}
    summary = {
        "model": model_name,
        "seeds": seeds,
        "sampling": asdict(SAMPLING),
        "generator_version": task.GENERATOR_VERSION,
        "git_commit": get_git_commit(),
        "item_sources": item_sources,
        "wall_clock_seconds": round(time.monotonic() - started, 3),
        "splits": split_summaries,
    }
    (model_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def format_table(summary: dict) -> str:
    def cell(value: float | None) -> str:
        return f"{'n/a':>8}" if value is None else f"{value:8.4f}"

    lines = [f"{summary['model']}  seeds={summary['seeds']}"]
    for split, result in summary["splits"].items():
        lines.append(f"\n{split} ({result['n_items']} items)")
        lines.append(f"  {'metric':<20}{'mean':>8}{'std':>8}")
        for metric in scoring.SUMMARY_METRICS:
            lines.append(f"  {metric:<20}{cell(result['mean'][metric])}{cell(result['std'][metric])}")
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Sample and evaluate one checkpoint on the Grounded Pager splits. Sampling is fixed: "
            + ", ".join(f"{name}={value}" for name, value in asdict(SAMPLING).items())
            + "."
        )
    )
    parser.add_argument("--model", required=True, help="Hub id or local path; with --base_url, the served name.")
    parser.add_argument("--splits", nargs="+", choices=EVAL_SPLITS, default=list(DEFAULT_SPLITS))
    parser.add_argument("--seeds", nargs="+", type=int, default=[0, 1, 2], help="Sampling seeds, one pass each.")
    parser.add_argument(
        "--item_seed_offset",
        "--item_seed",
        type=int,
        default=0,
        help=(
            "0 evaluates the fixed test and heldout items. A positive value draws new ones instead: test items "
            f"come from generator split {FRESH_SPLITS['test']!r} and heldout items from "
            f"{FRESH_SPLITS['heldout']!r} (same fault families and name pool, seeds past every training seed), "
            "starting at that split's first seed plus the offset. Refused for gate and val; realworld is a fixed set."
        ),
    )
    for split, count in DEFAULT_ITEM_COUNTS.items():
        parser.add_argument(f"--n_{split}", type=int, default=count, help=f"Items in the {split} split.")
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Prompts per generate call; with --base_url, concurrent requests. Changing it changes the draws.",
    )
    parser.add_argument("--base_url", help="An OpenAI-compatible server to sample from in place of transformers.")
    parser.add_argument(
        "--api_key_env", help="Name of an environment variable holding that server's bearer token; --base_url only."
    )
    parser.add_argument("--out", type=Path, required=True, help="Output directory, outside the repository.")
    args = parser.parse_args(argv)
    if args.api_key_env and not args.base_url:
        parser.error("--api_key_env is used only with --base_url")
    for split in DEFAULT_ITEM_COUNTS:
        if getattr(args, f"n_{split}") < 1:
            parser.error(f"--n_{split} must be at least 1")
    return args


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    require_outside_repo(args.out)
    items_by_split, item_sources = {}, {}
    for split in args.splits:
        n = getattr(args, f"n_{split}", None)
        items_by_split[split], item_sources[split] = build_split_items(split, n, args.item_seed_offset)
    if args.base_url:
        api_key = None
        if args.api_key_env:
            if args.api_key_env not in os.environ:
                raise SystemExit(f"--api_key_env names {args.api_key_env}, which is not set in the environment")
            api_key = os.environ[args.api_key_env]
        backend: Backend = ChatCompletionsBackend(args.base_url, args.model, SAMPLING, args.batch_size, api_key)
    else:
        backend = build_transformers_backend(args.model, args.batch_size)
    summary = evaluate(backend, args.model, args.splits, args.seeds, args.out, items_by_split, item_sources)
    print(format_table(summary))


if __name__ == "__main__":
    main()
