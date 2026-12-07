"""Halo's environmental GRPO script with the investigation environment registered on every rank. Launch it as the stock
script: ``torchrun --nproc_per_node=1 scripts/grounded_pager/investigation_train.py <config.yaml>``."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from halo.entrypoints.script import with_distributed_teardown  # noqa: E402
from scripts.grounded_pager import investigation_env  # noqa: E402
from scripts.training.grpo.environmental import main  # noqa: E402

if __name__ == "__main__":
    investigation_env.register()
    with_distributed_teardown(main)()
