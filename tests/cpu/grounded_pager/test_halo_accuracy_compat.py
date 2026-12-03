"""Grounded Pager answers against Halo's strict ``accuracy`` reward: the reply format earns the reward for the gold
label, near misses earn what the reward gives them, and both sides read the same box."""

import pytest

pytest.importorskip("torch", reason="Halo's reward graders import only inside the Halo image")

from halo.rewards.graders.matching import extract_last_boxed  # noqa: E402
from halo.rewards.graders.verifiable import accuracy_reward  # noqa: E402
from scripts.grounded_pager import scoring, task  # noqa: E402

ANSWER = "pg_ledger_proxy|conn_pool_exhaustion"
ITEM = {
    "answer": ANSWER,
    "gold_evidence": ["L001"],
    "prompt": task.build_prompt("LOGS:\nL001 pg_ledger_proxy timeout acquiring connection from pool (active=40/40)"),
}


def reply(root_cause: str) -> str:
    return f"ROOT_CAUSE: {root_cause}\nEVIDENCE: L001\nWHY: The pool is at its limit."


def test_gold_answer_earns_the_reward():
    assert task.ANSWER_PATTERN.fullmatch(ANSWER)
    text = reply(f"\\boxed{{{ANSWER}}}")
    assert accuracy_reward([text], [ANSWER]) == [1.0]
    assert accuracy_reward([[{"role": "assistant", "content": text}]], [ANSWER]) == [1.0]
    assert scoring.score_item(ITEM, text)["exact_acc"] == 1.0


@pytest.mark.parametrize(
    ("root_cause", "halo_reward", "eval_exact"),
    [
        ("\\boxed{pg_ledger_proxy|disk_full}", 0.0, 0.0),
        ("\\boxed{checkout_api|conn_pool_exhaustion}", 0.0, 0.0),
        ("\\boxed{pg_ledger_proxy | conn_pool_exhaustion}", 0.0, 0.0),
        ("\\boxed{pg_ledger_proxy}", 0.0, 0.0),
        ("\\boxed{}", 0.0, 0.0),
        ("pg_ledger_proxy|conn_pool_exhaustion", 0.0, 0.0),
        ("\\boxed{{pg_ledger_proxy|conn_pool_exhaustion}}", 0.0, 0.0),
        ("\\boxed{ pg_ledger_proxy|conn_pool_exhaustion }", 1.0, 1.0),
        ("\\boxed{checkout_api|bad_deploy} then \\boxed{pg_ledger_proxy|conn_pool_exhaustion}", 1.0, 1.0),
        ("\\boxed{pg_ledger_proxy|conn_pool_exhaustion} then \\boxed{checkout_api|bad_deploy}", 0.0, 0.0),
        # The training reward is case-sensitive; the eval lowercases the box.
        ("\\boxed{PG_Ledger_Proxy|conn_pool_exhaustion}", 0.0, 1.0),
    ],
)
def test_near_misses(root_cause, halo_reward, eval_exact):
    text = reply(root_cause)
    assert accuracy_reward([text], [ANSWER]) == [halo_reward]
    assert scoring.score_item(ITEM, text)["exact_acc"] == eval_exact


@pytest.mark.parametrize(
    "text",
    [
        "\\boxed{a{b}c}",
        "\\boxed{outer \\boxed{inner}}",
        "\\boxed{first} then \\boxed{ }",
        "{\\boxed{x|y}}",
        "\\\\boxed{x|y}",
        "\\boxed{unclosed",
        "\\boxed{x|y}}} \\boxed{",
        "no box",
    ],
)
def test_box_extraction_agrees_with_halo(text):
    assert scoring.extract_last_boxed(text) == extract_last_boxed(text)


def test_labels_survive_the_reward_normalization():
    for fault in task.FAULTS:
        label = task.format_answer("svc_a1", fault)
        assert not set(label) & set(",$#")
        assert accuracy_reward([f"\\boxed{{{label}}}"], [label]) == [1.0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
