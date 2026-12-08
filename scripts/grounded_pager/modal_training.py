"""Modal job for Halo training runs on Grounded Pager: ``halo launch`` on one GPU in the public Halo image with this
checkout's configs copied in. Run from the checkout root: ``modal run scripts/grounded_pager/modal_training.py::main --method
sft --config examples/sft/qwen3/qwen3-4b-grounded-pager-sft-lora.yaml --run-name sft-lora``."""

import subprocess
from pathlib import Path

import modal

HALO_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
IMAGE_TREE = "/workspace"
VOLUME_ROOT = "/mnt/halo"
DATA_DIR = "grounded-pager-data"
CHECKPOINT_ROOT = f"{VOLUME_ROOT}/checkpoints"
REPO_ROOT = Path(__file__).resolve().parent.parent.parent
CONFIGS = (
    "examples/sft/qwen3/qwen3-4b-grounded-pager-sft-lora.yaml",
    "examples/sft/qwen3/qwen3-4b-investigating-pager-sft-lora.yaml",
    "examples/grpo/offline/qwen3/qwen3-4b-grounded-pager-offline.yaml",
    "examples/grpo/online/whitecircle/qwen3-4b-grounded-pager-whitecircle.yaml",
)
POLICY_FILE = "examples/grpo/online/whitecircle/grounded-pager-policies.json"

app = modal.App("grounded-pager-training")

image = (
    modal.Image.from_registry(HALO_IMAGE)
    .entrypoint([])
    .env(
        {
            "PYTHONPATH": IMAGE_TREE,
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": f"{VOLUME_ROOT}/hf",
            "HF_DATASETS_CACHE": f"{VOLUME_ROOT}/hf/datasets",
            "TMPDIR": f"{VOLUME_ROOT}/tmp",
            "HALO_DATA_ROOT": VOLUME_ROOT,
        }
    )
)
if modal.is_local():
    for config in (*CONFIGS, POLICY_FILE):
        image = image.add_local_file(str(REPO_ROOT / config), remote_path=f"{IMAGE_TREE}/{config}")

volume = modal.Volume.from_name("grounded-pager-runs", create_if_missing=True, version=2)
HUB_SECRET = modal.Secret.from_name("halo-pt")


@app.function(
    image=image,
    gpu="H100",
    volumes={VOLUME_ROOT: volume},
    secrets=[HUB_SECRET],
    timeout=8 * 3600,
)
def train(method: str, config: str, run_name: str, overrides: list[str]) -> str:
    """Run ``halo launch <method> <config>`` and return the checkpoint directory on the volume. The configs read
    their rows from ``grounded-pager-data/``, which is the volume's folder of that name."""
    data = Path(VOLUME_ROOT) / DATA_DIR
    if not data.is_dir():
        raise FileNotFoundError(f"{data} is missing; upload the rows with `modal volume put {volume.name}`")
    link = Path(IMAGE_TREE) / DATA_DIR
    if not link.exists():
        link.symlink_to(data)
    for subdir in ("hf/datasets", "tmp"):
        (Path(VOLUME_ROOT) / subdir).mkdir(parents=True, exist_ok=True)
    output_dir = f"{CHECKPOINT_ROOT}/{run_name}"
    command = ["halo", "launch", method, config, f"--output_dir={output_dir}", "--report_to=none", *overrides]
    subprocess.run(command, cwd=IMAGE_TREE, check=True)
    volume.commit()
    return output_dir


@app.function(image=image, gpu="H100", volumes={VOLUME_ROOT: volume}, secrets=[HUB_SECRET], timeout=3600)
def merge(run_name: str) -> str:
    """Merge the newest LoRA adapter saved under the run into its base model; returns the merged directory."""
    run_dir = Path(CHECKPOINT_ROOT) / run_name
    adapters = sorted(run_dir.rglob("adapter_model.safetensors"), key=lambda path: path.stat().st_mtime)
    if not adapters:
        raise FileNotFoundError(f"no adapter_model.safetensors under {run_dir}")
    output_dir = f"{CHECKPOINT_ROOT}/{run_name}-merged"
    command = ["python", "scripts/after_training/merge_peft_adapters.py"]
    command += ["--adapter_dir", str(adapters[-1].parent), "--output_dir", output_dir]
    subprocess.run(command, cwd=IMAGE_TREE, check=True)
    volume.commit()
    return output_dir


@app.function(image=image, secrets=[HUB_SECRET], timeout=900)
def sync_policies(environment_id: str, apply: bool) -> None:
    """Run Halo's White Circle policy tool on the policy file; without ``apply`` it only prints its plan."""
    command = ["python", "scripts/before_training/create_whitecircle_policies.py"]
    command += ["--environment-id", environment_id, "--policies", POLICY_FILE, "--region", "us"]
    subprocess.run(command if apply else [*command, "--dry-run"], cwd=IMAGE_TREE, check=True)


@app.function(image=image, volumes={VOLUME_ROOT: volume}, secrets=[HUB_SECRET], timeout=3600)
def score(config: str, rows: str, output: str) -> str:
    """Write the rewards of offline-GRPO rows from the config's reward terms; both paths are relative to the
    volume. One White Circle request per completion per whitecircle term."""
    command = ["python", "scripts/before_training/score_offline_grpo.py", config]
    command += ["--input", f"{VOLUME_ROOT}/{rows}", "--output", f"{VOLUME_ROOT}/{output}", "--answer_field", "answer"]
    done = subprocess.run(command, cwd=IMAGE_TREE, check=True, capture_output=True, text=True)
    volume.commit()
    return done.stdout[-4000:]


@app.local_entrypoint()
def score_rows(config: str, rows: str, output: str):
    print(score.remote(config=config, rows=rows, output=output))


@app.local_entrypoint()
def whitecircle_policies(environment_id: str, apply: bool = False):
    sync_policies.remote(environment_id=environment_id, apply=apply)


@app.local_entrypoint()
def merge_adapter(run_name: str):
    print(merge.remote(run_name=run_name))


@app.local_entrypoint()
def main(method: str, config: str, run_name: str, overrides: str = ""):
    """``overrides`` is a space-separated list of ``--key=value`` config overrides."""
    print(train.remote(method=method, config=config, run_name=run_name, overrides=overrides.split()))
