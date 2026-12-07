"""Halo's environment eval with the investigation environment registered: every flag is ``eval_env.py``'s. Run in the
Halo image against a served model: ``python scripts/grounded_pager/investigation_eval.py --env_type
grounded_pager_investigation --dataset gate.jsonl --context_fields split seed --base_url <url>/v1 --model <name>``."""

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.environments.inference.eval_env import main  # noqa: E402
from scripts.grounded_pager import investigation_env  # noqa: E402

if __name__ == "__main__":
    investigation_env.register()
    main()
