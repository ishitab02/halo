"""The scripted demonstrator as a baseline on the eval splits, scored by the model eval's own items, scorer and
summary. An exception inside the demonstrator ends that episode with a reply that names no root cause, which scores
0, and the count is printed. Takes the eval's flags, for example
``python scripts/grounded_pager/investigation_demonstrator_baseline.py --splits test heldout realworld --n_heldout 500
--out DIR``."""

import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import investigation_demonstrator, investigation_eval_local  # noqa: E402

BASELINE_MODEL = "script: investigation_demonstrator"
NO_ANSWER = "No root cause identified."


def build_backend(failures: Counter) -> investigation_eval_local.MockAgentBackend:
    """A backend replaying the demonstrator; each exception it raises is counted in ``failures`` by type."""

    def respond(conversation: list[dict], tools: list[dict], seed: int, turn: int) -> str:
        try:
            return investigation_demonstrator.respond(conversation, tools, seed, turn)
        except Exception as error:  # noqa: BLE001 - the script failing on an incident is the measurement
            failures[type(error).__name__] += 1
            return NO_ANSWER

    return investigation_eval_local.MockAgentBackend("scripted", respond)


def main(argv: list[str] | None = None) -> None:
    failures: Counter = Counter()
    investigation_eval_local.main(
        ["--model", BASELINE_MODEL, *(argv or sys.argv[1:])], backend=build_backend(failures)
    )
    print(f"demonstrator exceptions, scored as no answer: {sum(failures.values())} {dict(failures)}")


if __name__ == "__main__":
    main()
