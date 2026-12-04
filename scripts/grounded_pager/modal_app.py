"""Modal jobs for Grounded Pager. Runs the eval on one GPU in the public Halo image, with this checkout's
``scripts/grounded_pager`` copied in. Run from the checkout root: ``modal run scripts/grounded_pager/modal_app.py
--model Qwen/Qwen3-4B-Instruct-2507 --splits gate --seeds 0``."""

import json
import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
IMAGE_TREE = "/workspace"
VOLUME_ROOT = "/mnt/halo"
EVAL_ROOT = f"{VOLUME_ROOT}/gp-eval"
PACKAGE_DIR = Path(__file__).resolve().parent

app = modal.App("grounded-pager")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": IMAGE_TREE,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
        }
    )
    .add_local_dir(str(PACKAGE_DIR), remote_path=f"{IMAGE_TREE}/scripts/grounded_pager")
)

volume = modal.Volume.from_name("grounded-pager-runs", create_if_missing=True, version=2)


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=3 * 3600)
def run_eval(model: str, splits: list[str], seeds: list[int], tag: str, extra_args: list[str]) -> str:
    """Run the eval command and return its ``summary.json`` text; per-item rows stay on the volume under ``tag``."""
    for subdir in ("hf", "tmp", "gp-eval"):
        (Path(VOLUME_ROOT) / subdir).mkdir(parents=True, exist_ok=True)
    out_dir = Path(EVAL_ROOT) / tag
    command = [
        "python",
        "scripts/grounded_pager/eval.py",
        "--model",
        model,
        "--splits",
        *splits,
        "--seeds",
        *(str(seed) for seed in seeds),
        "--out",
        str(out_dir),
        *extra_args,
    ]
    subprocess.run(command, cwd=IMAGE_TREE, check=True)
    volume.commit()
    summaries = sorted(out_dir.glob("*/summary.json"))
    if len(summaries) != 1:
        raise RuntimeError(f"expected one summary.json under {out_dir}, found {len(summaries)}")
    return summaries[0].read_text()


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, timeout=3600)
def run_general_check(model: str, tag: str) -> str:
    """Run the general-ability check and return its report; the per-prompt rows stay on the volume under ``tag``."""
    out_dir = Path(VOLUME_ROOT) / "gp-general" / tag
    command = ["python", "scripts/grounded_pager/general_check.py", "--model", model, "--out", str(out_dir)]
    subprocess.run(command, cwd=IMAGE_TREE, check=True)
    volume.commit()
    (report,) = out_dir.glob("*/general_check.json")
    return report.read_text()


@app.local_entrypoint()
def general_check(model: str, tag: str):
    report = json.loads(run_general_check.remote(model=model, tag=tag))
    print(json.dumps({key: report[key] for key in ("model", "n", "accuracy", "areas")}, indent=2))


@app.local_entrypoint()
def main(model: str, splits: str = "test heldout realworld", seeds: str = "0 1 2", tag: str = "", extra: str = ""):
    """``splits``, ``seeds`` and ``extra`` are space-separated; ``extra`` is passed through to the eval command."""
    summary = run_eval.remote(
        model=model,
        splits=splits.split(),
        seeds=[int(seed) for seed in seeds.split()],
        tag=tag or model.replace("/", "--"),
        extra_args=extra.split(),
    )
    print(summary)
