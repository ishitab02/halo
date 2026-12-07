"""Modal jobs for the Grounded Pager investigation: the environment's tests in the Halo image, base model serving from
Halo's vLLM image, and Halo's environment eval against that server. Run from the checkout root, for example
``modal run scripts/grounded_pager/modal_investigation.py::base_eval --split gate --n 100 --tag gate-base``."""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

TRAIN_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"
MODEL = "Qwen/Qwen3-4B-Instruct-2507"
IMAGE_TREE = "/workspace"
VOLUME_ROOT = "/mnt/halo"
RUNS_ROOT = f"{VOLUME_ROOT}/gp-investigation"
VLLM_PORT = 8000
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CHECKOUT_DIRS = ("scripts/grounded_pager", "tests/cpu/grounded_pager")

app = modal.App("grounded-pager-investigation")
volume = modal.Volume.from_name("grounded-pager-runs", create_if_missing=True, version=2)

train_image = (
    modal.Image.from_registry(TRAIN_IMAGE)
    .entrypoint([])
    .env({"PYTHONPATH": IMAGE_TREE, "HF_HOME": f"{VOLUME_ROOT}/hf", "TMPDIR": "/tmp"})
)
if modal.is_local():
    for folder in CHECKOUT_DIRS:
        train_image = train_image.add_local_dir(str(REPO_ROOT / folder), remote_path=f"{IMAGE_TREE}/{folder}")

vllm_image = (
    modal.Image.from_registry(VLLM_IMAGE, add_python="3.12")
    .entrypoint([])
    .run_commands(f"python3 -m pip install --no-cache-dir 'modal=={modal.__version__}'")
    .env({"HF_HOME": f"{VOLUME_ROOT}/hf", "VLLM_SERVER_DEV_MODE": "0"})
)


@app.function(image=train_image, cpu=8, memory=32768, timeout=1800)
def env_tests() -> str:
    """Run the Grounded Pager CPU tests inside the Halo image and return pytest's tail; raises when a test fails."""
    command = ["python", "-m", "pytest", "tests/cpu/grounded_pager", "-q", "-rs", "-p", "no:cacheprovider"]
    done = subprocess.run(command, cwd=IMAGE_TREE, capture_output=True, text=True)
    tail = (done.stdout + done.stderr)[-6000:]
    if done.returncode != 0:
        raise RuntimeError(tail)
    return tail


@app.function(image=vllm_image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=4 * 3600, scaledown_window=300)
@modal.concurrent(max_inputs=256)
@modal.web_server(port=VLLM_PORT, startup_timeout=1200)
def serve():
    """Base model on Halo's vLLM image with the flags an environment run needs: hermes tool calls, sampled token ids
    and processed log-probs."""
    command = ["vllm", "serve", MODEL, "--host", "0.0.0.0", "--port", str(VLLM_PORT), "--dtype", "auto"]
    command += ["--enable-auto-tool-choice", "--tool-call-parser", "hermes", "--enable-prefix-caching"]
    command += ["--return-tokens-as-token-ids", "--logprobs-mode", "processed_logprobs"]
    command += ["--gpu-memory-utilization", "0.85", "--max-model-len", "32768"]
    subprocess.Popen(command)


def _wait_healthy(base_url: str, deadline_s: int) -> None:
    started = time.monotonic()
    while time.monotonic() - started < deadline_s:
        try:
            with urllib.request.urlopen(f"{base_url}/health", timeout=30) as response:
                if response.status == 200:
                    return
        except OSError:
            pass
        time.sleep(10)
    raise TimeoutError(f"{base_url}/health did not answer 200 within {deadline_s} s")


@app.function(image=train_image, cpu=8, memory=32768, volumes={VOLUME_ROOT: volume}, timeout=3 * 3600)
def run_eval(split: str, n: int, tag: str, call_budget: int, max_turns: int, base_url: str) -> str:
    """Build the rows, run Halo's environment eval through the investigation environment, and return the summary
    of the saved trajectories; the rows and trajectories stay on the volume under ``tag``."""
    out_dir = Path(RUNS_ROOT) / tag
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = out_dir / "rows.jsonl"
    subprocess.run(
        [
            "python",
            "scripts/grounded_pager/investigation_rows.py",
            "--split",
            split,
            "--n",
            str(n),
            "--out",
            str(rows),
        ],
        cwd=IMAGE_TREE,
        check=True,
    )
    _wait_healthy(base_url, 1500)
    trajectories = out_dir / "trajectories.jsonl"
    command = ["python", "scripts/grounded_pager/investigation_eval.py", "--env_type", "grounded_pager_investigation"]
    command += ["--dataset", str(rows), "--context_fields", "split", "seed", "--num_examples", "0"]
    command += ["--base_url", f"{base_url}/v1", "--model", MODEL, "--max_turns", str(max_turns)]
    command += ["--env_kwargs", json.dumps({"call_budget": call_budget})]
    command += ["--temperature", "0.7", "--top_p", "0.8", "--max_tokens", "1024", "--max_workers", "32"]
    command += ["--save_trajectories", str(trajectories), "--output_path", str(out_dir / "results.json")]
    done = subprocess.run(command, cwd=IMAGE_TREE, capture_output=True, text=True)
    (out_dir / "eval.log").write_text(done.stdout + done.stderr, encoding="utf-8")
    volume.commit()
    if done.returncode != 0:
        raise RuntimeError((done.stdout + done.stderr)[-6000:])
    summary = subprocess.run(
        ["python", "scripts/grounded_pager/investigation_report.py", str(trajectories)],
        cwd=IMAGE_TREE,
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    (out_dir / "summary.json").write_text(summary, encoding="utf-8")
    volume.commit()
    return summary


@app.function(image=train_image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=3 * 3600)
def run_local_eval(
    model: str,
    splits: list[str],
    seeds: list[int],
    tag: str,
    call_budget: int = 8,
    max_turns: int = 12,
    extra_args: list[str] | None = None,
) -> str:
    """Run the standalone keyless transformers investigation eval (item 12) in Halo's image."""
    for subdir in ("hf", "tmp", "gp-investigation"):
        (Path(VOLUME_ROOT) / subdir).mkdir(parents=True, exist_ok=True)
    out_dir = Path(RUNS_ROOT) / tag
    command = [
        "python",
        "scripts/grounded_pager/investigation_eval_local.py",
        "--model",
        model,
        "--splits",
        *splits,
        "--seeds",
        *(str(seed) for seed in seeds),
        "--call_budget",
        str(call_budget),
        "--max_turns",
        str(max_turns),
        "--out",
        str(out_dir),
        *(extra_args or []),
    ]
    subprocess.run(command, cwd=IMAGE_TREE, check=True)
    volume.commit()
    summaries = sorted(out_dir.glob("*/summary.json"))
    if len(summaries) != 1:
        raise RuntimeError(f"expected one summary.json under {out_dir}, found {len(summaries)}")
    return summaries[0].read_text(encoding="utf-8")


@app.local_entrypoint()
def local_eval(
    model: str = MODEL,
    splits: str = "gate",
    seeds: str = "0 1 2",
    tag: str = "local-base",
    call_budget: int = 8,
    max_turns: int = 12,
    extra: str = "",
):
    """Run standalone transformers investigation eval on Modal (1xH100)."""
    print(
        run_local_eval.remote(
            model=model,
            splits=splits.split(),
            seeds=[int(seed) for seed in seeds.split()],
            tag=tag,
            call_budget=call_budget,
            max_turns=max_turns,
            extra_args=extra.split() if extra else [],
        )
    )


@app.local_entrypoint()
def tests():
    print(env_tests.remote())


@app.local_entrypoint()
def base_eval(splits: str = "gate:100,heldout:50", tag: str = "base", call_budget: int = 8, max_turns: int = 12):
    """One server for every ``split:n`` pair, evaluated in parallel; results land under ``<split>-<tag>``."""
    url = serve.get_web_url()
    pairs = [(split, int(n)) for split, n in (pair.split(":") for pair in splits.split(","))]
    calls = [(split, run_eval.spawn(split, n, f"{split}-{tag}", call_budget, max_turns, url)) for split, n in pairs]
    for split, call in calls:
        print(f"== {split}\n{call.get()}")
