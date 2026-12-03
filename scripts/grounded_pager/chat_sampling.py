"""Sampling from an OpenAI-compatible chat server for the data builders: retries with backoff, a resumable cache on
disk, and the CLI flags both samplers share."""

import argparse
import http.client
import json
import os
import threading
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from scripts.grounded_pager import eval as pager_eval
from scripts.grounded_pager import task

MAX_ATTEMPTS = 6
BACKOFF_SECONDS = 2.0
BACKOFF_CEILING_SECONDS = 60.0
RETRYABLE_STATUS = frozenset({408, 409, 429})
PROGRESS_EVERY = 500

_TRANSPORT_ERRORS = (urllib.error.URLError, TimeoutError, ConnectionError, http.client.HTTPException)


def add_sampling_arguments(
    parser: argparse.ArgumentParser, *, samples: int, temperature: float, concurrency: int
) -> None:
    parser.add_argument("--base_url", required=True, help="An OpenAI-compatible server, with or without /v1.")
    parser.add_argument("--model", required=True, help="The served name.")
    parser.add_argument("--api_key_env", help="Name of the environment variable holding the server's bearer token.")
    parser.add_argument("--samples", type=int, default=samples, help="Completions drawn per item.")
    parser.add_argument("--temperature", type=float, default=temperature)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--top_k", type=int, default=-1, help="-1 keeps every token (the vLLM convention).")
    parser.add_argument("--max_tokens", type=int, default=pager_eval.SAMPLING.max_new_tokens)
    parser.add_argument("--concurrency", type=int, default=concurrency, help="Requests in flight at once.")
    parser.add_argument("--sampling_seed", type=int, default=0, help="Sample k is requested with this seed plus k.")


def build_backend(args: argparse.Namespace) -> pager_eval.ChatCompletionsBackend:
    """Build the backend from the sampling flags. Raises if ``--api_key_env`` names an unset variable."""
    api_key = None
    if args.api_key_env is not None:
        api_key = os.environ.get(args.api_key_env)
        if not api_key:
            raise ValueError(f"environment variable {args.api_key_env} is unset or empty; export the server's key")
    sampling = pager_eval.Sampling(
        temperature=args.temperature, top_p=args.top_p, top_k=args.top_k, max_new_tokens=args.max_tokens
    )
    return pager_eval.ChatCompletionsBackend(args.base_url, args.model, sampling, concurrency=1, api_key=api_key)


def _is_retryable(error: Exception) -> bool:
    if isinstance(error, urllib.error.HTTPError):
        return error.code in RETRYABLE_STATUS or error.code >= 500
    return True


def _retry_delay(error: Exception, attempt: int) -> float:
    delay = min(BACKOFF_SECONDS * 2**attempt, BACKOFF_CEILING_SECONDS)
    if isinstance(error, urllib.error.HTTPError):
        retry_after = error.headers.get("Retry-After", "")
        if retry_after.isdigit() and float(retry_after) > delay:
            return float(retry_after)
    return delay


def complete_with_retries(backend: pager_eval.Backend, prompt: list[dict], seed: int) -> str:
    """One completion. Retries 408, 409, 429, 5xx and network errors up to ``MAX_ATTEMPTS`` times, then raises."""
    attempt = 0
    while True:
        try:
            return backend.generate([prompt], seed)[0]
        except _TRANSPORT_ERRORS as error:
            attempt += 1
            if not _is_retryable(error) or attempt == MAX_ATTEMPTS:
                raise
            time.sleep(_retry_delay(error, attempt - 1))


class CompletionCache:
    """Completions keyed by (item seed, sample index), appended to ``path`` as they arrive. Each line records its
    ``setup``; a file written under a different setup is refused."""

    def __init__(self, path: Path | None, setup: dict):
        self.path = path
        self.setup = setup
        self.completions: dict[tuple[int, int], str] = {}
        self._lock = threading.Lock()
        if path is None:
            return
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.is_file():
            return
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            record = json.loads(line)
            found = {key: record[key] for key in setup}
            if found != setup:
                raise ValueError(
                    f"{path} line {number} was sampled with {found}, this run uses {setup}; "
                    "pass a different --cache directory or the original flags"
                )
            self.completions[record["seed"], record["sample"]] = record["completion"]

    def add(self, seed: int, sample: int, completion: str) -> None:
        with self._lock:
            self.completions[seed, sample] = completion
            if self.path is not None:
                record = {"seed": seed, "sample": sample, "completion": completion, **self.setup}
                with self.path.open("a", encoding="utf-8") as handle:
                    handle.write(json.dumps(record) + "\n")


def open_cache(args: argparse.Namespace, split: str) -> CompletionCache:
    """The cache for this run's setup: ``<--cache>/<served name>.jsonl``, or in memory without ``--cache``."""
    setup = {
        "model": args.model,
        "split": split,
        "generator_version": task.GENERATOR_VERSION,
        "temperature": args.temperature,
        "top_p": args.top_p,
        "top_k": args.top_k,
        "max_tokens": args.max_tokens,
        "sampling_seed": args.sampling_seed,
    }
    path = None if args.cache is None else args.cache / f"{pager_eval.model_slug(args.model)}.jsonl"
    return CompletionCache(path, setup)


def draw_completions(
    backend: pager_eval.Backend,
    items: list[dict],
    samples: int,
    concurrency: int,
    sampling_seed: int,
    cache: CompletionCache,
) -> dict[int, list[str]]:
    """``samples`` completions per item, keyed by item seed. Cached draws are reused. The first request that fails for
    good cancels the rest and raises; finished draws stay cached."""
    if samples < 1 or concurrency < 1:
        raise ValueError(f"--samples is {samples} and --concurrency is {concurrency}; both start at 1")

    def draw(item: dict, sample: int) -> None:
        cache.add(item["seed"], sample, complete_with_retries(backend, item["prompt"], sampling_seed + sample))

    jobs = [
        (item, sample)
        for item in items
        for sample in range(samples)
        if (item["seed"], sample) not in cache.completions
    ]
    print(f"{len(items) * samples - len(jobs)} draws cached, {len(jobs)} to request")
    with ThreadPoolExecutor(max_workers=concurrency) as pool:
        futures = [pool.submit(draw, item, sample) for item, sample in jobs]
        try:
            for done, future in enumerate(as_completed(futures), 1):
                future.result()
                if done % PROGRESS_EVERY == 0:
                    print(f"{done}/{len(jobs)} requests done")
        except BaseException:
            pool.shutdown(wait=False, cancel_futures=True)
            raise
    return {item["seed"]: [cache.completions[item["seed"], sample] for sample in range(samples)] for item in items}


def draw_for_args(args: argparse.Namespace, items: list[dict], split: str) -> dict[int, list[str]]:
    return draw_completions(
        build_backend(args), items, args.samples, args.concurrency, args.sampling_seed, open_cache(args, split)
    )
