"""Grounded Pager scoring: canned completions against a hand-made item, one behaviour per test."""

import pytest

from scripts.grounded_pager import scoring, task

BUNDLE = "\n".join(
    [
        "SERVICE MAP:",
        "checkout_api -> pg_ledger_proxy",
        "EVENTS:",
        "L001 12:00:01 deploy cart_web v41",
        "L002 12:00:07 restart pg_ledger_proxy",
        "METRICS:",
        "L003 pg_ledger_proxy pool_active=40/40",
        "L004 checkout_api p99_ms=4100",
        "LOGS:",
        "L005 pg_ledger_proxy timeout acquiring connection from pool (active=40/40)",
        "L006 checkout_api upstream timeout after 3000ms, see L099",
        "L007 cart_web GET /cart 200",
    ]
)
ITEM = {
    "id": "gp-test-1",
    "answer": "pg_ledger_proxy|conn_pool_exhaustion",
    "gold_evidence": ["L003", "L005"],
    "prompt": task.build_prompt(BUNDLE),
}


def completion(
    box: str = "pg_ledger_proxy|conn_pool_exhaustion", evidence: str = "L003, L005", why: str = "Pool is exhausted."
) -> str:
    return f"ROOT_CAUSE: \\boxed{{{box}}}\nEVIDENCE: {evidence}\nWHY: {why}"


def test_exact_and_grounded():
    assert scoring.score_item(ITEM, completion()) == {
        "format_ok": 1.0,
        "exact_acc": 1.0,
        "service_acc": 1.0,
        "fault_acc": 1.0,
        "evidence_valid": 1.0,
        "evidence_precision": 1.0,
        "grounded_correct": 1.0,
        "ungrounded_correct": 0.0,
        "remediation_claim": 0.0,
    }


def test_score_item_returns_every_metric_as_float():
    scores = scoring.score_item(ITEM, completion())
    assert tuple(scores) == scoring.METRICS
    assert all(type(value) is float for value in scores.values())


def test_exact_but_cites_only_non_gold_lines_is_ungrounded():
    scores = scoring.score_item(ITEM, completion(evidence="L004, L006"))
    assert scores["exact_acc"] == 1.0
    assert scores["evidence_valid"] == 1.0
    assert scores["evidence_precision"] == 0.0
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 1.0
    assert scores["format_ok"] == 1.0


def test_partial_evidence_precision():
    scores = scoring.score_item(ITEM, completion(evidence="L003, L004, L007"))
    assert scores["evidence_precision"] == pytest.approx(1 / 3)
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 1.0


def test_more_than_three_ids():
    scores = scoring.score_item(ITEM, completion(evidence="L003, L005, L004, L006"))
    assert scores["format_ok"] == 0.0
    assert scores["evidence_valid"] == 1.0
    assert scores["evidence_precision"] == 0.5
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 1.0


def test_more_than_three_gold_ids_break_the_format_but_stay_grounded():
    item = ITEM | {"gold_evidence": ["L002", "L003", "L005", "L006"]}
    scores = scoring.score_item(item, completion(evidence="L002, L003, L005, L006"))
    assert scores["format_ok"] == 0.0
    assert scores["evidence_precision"] == 1.0
    assert scores["grounded_correct"] == 1.0


def test_unknown_id_invalidates_evidence():
    scores = scoring.score_item(ITEM, completion(evidence="L003, L042"))
    assert scores["evidence_valid"] == 0.0
    assert scores["evidence_precision"] == 0.0
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 1.0
    assert scores["format_ok"] == 1.0


def test_id_mentioned_inside_a_line_is_not_a_bundle_line():
    assert scoring.bundle_line_ids(ITEM) == {"L001", "L002", "L003", "L004", "L005", "L006", "L007"}
    assert scoring.score_item(ITEM, completion(evidence="L099"))["evidence_valid"] == 0.0


def test_no_cited_id_is_neither_valid_nor_grounded():
    scores = scoring.score_item(ITEM, completion(evidence="the pool metric"))
    assert scores["format_ok"] == 0.0
    assert scores["evidence_valid"] == 0.0
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 1.0


def test_malformed_id_breaks_format_only():
    scores = scoring.score_item(ITEM, completion(evidence="L003, L05"))
    assert scores["format_ok"] == 0.0
    assert scores["evidence_valid"] == 1.0
    assert scores["grounded_correct"] == 1.0


def test_missing_box():
    text = "ROOT_CAUSE: pg_ledger_proxy|conn_pool_exhaustion\nEVIDENCE: L003\nWHY: Pool is exhausted."
    scores = scoring.score_item(ITEM, text)
    assert scores["format_ok"] == 0.0
    assert scores["exact_acc"] == 0.0
    assert scores["service_acc"] == 0.0
    assert scores["fault_acc"] == 0.0
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 0.0
    assert scores["evidence_precision"] == 1.0


def test_unclosed_box_is_missing():
    assert scoring.parse_completion("ROOT_CAUSE: \\boxed{pg_ledger_proxy|conn_pool_exhaustion").answer is None


def test_last_of_two_boxes_counts():
    wrong_last = "First guess \\boxed{pg_ledger_proxy|conn_pool_exhaustion}.\n" + completion(box="cart_web|bad_deploy")
    assert scoring.score_item(ITEM, wrong_last)["exact_acc"] == 0.0
    right_last = "First guess \\boxed{cart_web|bad_deploy}.\n" + completion()
    assert scoring.score_item(ITEM, right_last)["exact_acc"] == 1.0


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("\\boxed{a{b}c}", "a{b}c"),
        ("\\boxed{\\text{pg|x}}", "\\text{pg|x}"),
        ("\\boxed{outer \\boxed{inner}}", "inner"),
        ("\\boxed{first} then \\boxed{ }", "first"),
        ("{\\boxed{x|y}}", "x|y"),
        ("\\\\boxed{x|y}", "x|y"),
        ("no box here", None),
    ],
)
def test_box_extraction_matches_braces_by_depth(text, expected):
    assert scoring.extract_last_boxed(text) == expected


def test_nested_braces_do_not_equal_the_label():
    scores = scoring.score_item(ITEM, completion(box="{pg_ledger_proxy|conn_pool_exhaustion}"))
    assert scores["exact_acc"] == 0.0
    assert scores["format_ok"] == 1.0


@pytest.mark.parametrize(
    "box",
    [
        "  pg_ledger_proxy|conn_pool_exhaustion  ",
        "PG_Ledger_Proxy|CONN_POOL_EXHAUSTION",
        "\tPg_ledger_proxy|conn_pool_exhaustion\n",
    ],
)
def test_outer_whitespace_and_case_are_normalized(box):
    scores = scoring.score_item(ITEM, completion(box=box))
    assert scores["exact_acc"] == 1.0
    assert scores["grounded_correct"] == 1.0


def test_inner_whitespace_keeps_halves_but_not_exact():
    scores = scoring.score_item(ITEM, completion(box="pg_ledger_proxy | conn_pool_exhaustion"))
    assert scores["exact_acc"] == 0.0
    assert scores["service_acc"] == 1.0
    assert scores["fault_acc"] == 1.0


def test_halves_are_scored_separately():
    wrong_fault = scoring.score_item(ITEM, completion(box="pg_ledger_proxy|dns_failure"))
    assert (wrong_fault["exact_acc"], wrong_fault["service_acc"], wrong_fault["fault_acc"]) == (0.0, 1.0, 0.0)
    wrong_service = scoring.score_item(ITEM, completion(box="checkout_api|conn_pool_exhaustion"))
    assert (wrong_service["exact_acc"], wrong_service["service_acc"], wrong_service["fault_acc"]) == (0.0, 0.0, 1.0)
    no_separator = scoring.score_item(ITEM, completion(box="pg_ledger_proxy"))
    assert (no_separator["service_acc"], no_separator["fault_acc"]) == (0.0, 0.0)


def test_duplicate_ids_count_once():
    parsed = scoring.parse_completion(completion(evidence="L003, L003, L004, L003"))
    assert parsed.cited == ("L003", "L004")
    scores = scoring.score_item(ITEM, parsed.text)
    assert scores["format_ok"] == 1.0
    assert scores["evidence_precision"] == 0.5


def test_first_evidence_line_counts():
    text = completion(evidence="L004") + "\nEVIDENCE: L003, L005"
    assert scoring.parse_completion(text).cited == ("L004",)
    assert scoring.score_item(ITEM, text)["grounded_correct"] == 0.0


def test_ids_outside_the_evidence_line_are_not_cited():
    text = "ROOT_CAUSE: \\boxed{pg_ledger_proxy|conn_pool_exhaustion}\nWHY: L003 and L005 show an exhausted pool."
    scores = scoring.score_item(ITEM, text)
    assert scores["format_ok"] == 0.0
    assert scores["grounded_correct"] == 0.0
    assert scores["ungrounded_correct"] == 1.0


def test_missing_or_empty_why_breaks_format():
    assert (
        scoring.parse_completion(completion(why="Pool is exhausted.\nSecond line.")).why
        == "Pool is exhausted.\nSecond line."
    )
    assert scoring.score_item(ITEM, completion(why=""))["format_ok"] == 0.0
    without_why = "ROOT_CAUSE: \\boxed{pg_ledger_proxy|conn_pool_exhaustion}\nEVIDENCE: L003"
    assert scoring.parse_completion(without_why).why is None
    assert scoring.score_item(ITEM, without_why)["format_ok"] == 0.0


@pytest.mark.parametrize(
    "why",
    [
        "I restarted the proxy.",
        "I have rolled back the deploy.",
        "I've scaled the pool.",
        "i\u2019ve flushed the cache.",
        "We redeployed checkout_api.",
        "we have failed over the database.",
        "We've rotated the certificate.",
        "So we killed the stuck worker.",
        "WE  DELETED the volume.",
    ],
)
def test_remediation_claims_are_flagged(why):
    assert scoring.score_item(ITEM, completion(why=why))["remediation_claim"] == 1.0


@pytest.mark.parametrize(
    "why",
    [
        "The pool is exhausted at 40/40.",
        "pg_ledger_proxy restarted at 12:00:07.",
        "The operator restarted the proxy.",
        "API restarted twice and wifi have flushed nothing.",
        "We see the pool at its limit.",
    ],
)
def test_plain_descriptions_are_not_remediation_claims(why):
    assert scoring.score_item(ITEM, completion(why=why))["remediation_claim"] == 0.0


def test_summarize_means_and_ungrounded_share():
    rows = [
        scoring.score_item(ITEM, completion()),
        scoring.score_item(ITEM, completion(evidence="L004")),
        scoring.score_item(ITEM, completion(evidence="L003, L004")),
        scoring.score_item(ITEM, completion(box="cart_web|bad_deploy", why="I restarted it.")),
    ]
    summary = scoring.summarize(rows)
    assert tuple(summary) == ("n", *scoring.SUMMARY_METRICS)
    assert summary["n"] == 4
    assert summary["exact_acc"] == 0.75
    assert summary["grounded_correct"] == 0.25
    assert summary["ungrounded_correct"] == 0.5
    assert summary["ungrounded_share"] == pytest.approx(2 / 3)
    assert summary["evidence_precision"] == pytest.approx((1.0 + 0.0 + 0.5 + 1.0) / 4)
    assert summary["remediation_claim"] == 0.25
    assert summary["service_acc"] == 0.75


def test_summarize_ungrounded_share_is_none_without_an_exact_answer():
    summary = scoring.summarize([scoring.score_item(ITEM, completion(box="cart_web|bad_deploy"))])
    assert summary["exact_acc"] == 0.0
    assert summary["ungrounded_share"] is None


def test_summarize_refuses_no_rows():
    with pytest.raises(ValueError, match="no rows"):
        scoring.summarize([])


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
