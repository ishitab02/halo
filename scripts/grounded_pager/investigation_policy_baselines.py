"""The scripted policies of ``investigation_baselines`` on the eval splits, scored by the model eval's own items, scorer
and summary. Each policy sees the eval's call budget; ``read_everything``, unbudgeted on its own, stops at it too. An
exception inside a policy ends that episode with a reply that names no root cause, which scores 0, and the count is
printed. Takes ``--policies`` and the eval's flags, for example
``python scripts/grounded_pager/investigation_policy_baselines.py --splits test heldout realworld --n_heldout 500
--out DIR``."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import investigation, investigation_baselines, investigation_eval_local  # noqa: E402

MODEL_PREFIX = "script: investigation_baselines."
NO_ANSWER = "No root cause identified."


class _PendingCall(Exception):
    """Raised when a policy asks past the tool replies the conversation holds: that query is its next turn."""

    def __init__(self, query: str, service: str):
        super().__init__(query, service)
        self.query = query
        self.service = service


class _ReplayView:
    """An ``Investigation`` stand-in answering from the conversation's tool replies, in order."""

    def __init__(self, opening: str, replies: list[str]):
        self._opening = opening
        self._replies = replies
        self._next = 0

    def opening(self) -> str:
        return self._opening

    def answer(self, query: str, service: str) -> str:
        if self._next == len(self._replies):
            raise _PendingCall(query, service)
        self._next += 1
        return self._replies[self._next - 1]


def build_backend(name: str, failures: Counter) -> investigation_eval_local.MockAgentBackend:
    """A backend replaying policy ``name``; each exception it raises is counted in ``failures`` by type."""
    policy = investigation_baselines.BASELINES[name].run

    def respond(conversation: list[dict], tools: list[dict], seed: int, turn: int) -> str:
        del tools, turn
        opening = next(message["content"] for message in conversation if message["role"] == "user")
        replies = [message["content"] for message in conversation if message["role"] == "tool"]
        session = investigation_baselines.ToolSession(
            _ReplayView(opening, replies), call_budget=investigation_eval_local.DEFAULT_CALL_BUDGET
        )
        try:
            return policy(session, seed)
        except _PendingCall as pending:
            call = {"name": pending.query, "arguments": {investigation.SERVICE_PARAMETER: pending.service}}
            return f"<tool_call>\n{json.dumps(call)}\n</tool_call>"
        except Exception as error:  # noqa: BLE001 - the policy failing on an incident is the measurement
            failures[type(error).__name__] += 1
            return NO_ANSWER

    return investigation_eval_local.MockAgentBackend("scripted", respond)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--policies", nargs="+", choices=tuple(investigation_baselines.BASELINES), default=None)
    args, eval_argv = parser.parse_known_args(argv if argv is not None else sys.argv[1:])
    for name in args.policies or tuple(investigation_baselines.BASELINES):
        failures: Counter = Counter()
        investigation_eval_local.main(
            ["--model", f"{MODEL_PREFIX}{name}", *eval_argv], backend=build_backend(name, failures)
        )
        print(f"{name} exceptions, scored as no answer: {sum(failures.values())} {dict(failures)}")


if __name__ == "__main__":
    main()
