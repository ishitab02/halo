"""The demonstrator baseline: it runs through the model eval's own path and scores, and an exception inside the
demonstrator becomes a counted episode with no answer that scores 0."""

import json
from collections import Counter

from scripts.grounded_pager import investigation_demonstrator, investigation_demonstrator_baseline


def _run(tmp_path, monkeypatch=None, fail=False) -> tuple[dict, Counter]:
    failures: Counter = Counter()
    if fail:

        def broken(*_):
            raise KeyError("kafka")

        monkeypatch.setattr(investigation_demonstrator, "respond", broken)
    backend = investigation_demonstrator_baseline.build_backend(failures)
    out = tmp_path / "out"
    argv = ["--model", investigation_demonstrator_baseline.BASELINE_MODEL, "--splits", "test", "--n_test", "6"]
    investigation_demonstrator_baseline.investigation_eval_local.main(
        [*argv, "--seeds", "0", "--out", str(out)], backend
    )
    summary = json.loads(next(out.glob("*/summary.json")).read_text(encoding="utf-8"))
    return summary, failures


def test_the_baseline_scores_through_the_eval_and_records_its_name(tmp_path):
    summary, failures = _run(tmp_path)
    assert summary["model"] == investigation_demonstrator_baseline.BASELINE_MODEL
    assert summary["splits"]["test"]["n_items"] == 6
    assert summary["splits"]["test"]["mean"]["grounded_correct"] > 0
    assert not failures


def test_an_exception_is_counted_and_scores_zero(tmp_path, monkeypatch):
    summary, failures = _run(tmp_path, monkeypatch, fail=True)
    assert failures == Counter({"KeyError": 6})
    mean = summary["splits"]["test"]["mean"]
    assert mean["grounded_correct"] == 0.0 and mean["exact_acc"] == 0.0
