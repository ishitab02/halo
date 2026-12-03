"""Halo's ``accuracy`` reward rule in plain Python, for data builders that run where Halo is not installed."""

from scripts.grounded_pager import scoring

_DROPPED = str.maketrans("", "", ",$")


def accuracy_reward(completion: str, answer: str) -> float:
    r"""1.0 if the last ``\boxed{}`` matches ``answer`` after dropping ``,`` and ``$`` (case-sensitive), else 0.0. An
    empty box scores 0.0. If ``answer`` has ``####``, only the text after the last one counts."""
    extracted = (scoring.extract_last_boxed(completion) or "").strip().translate(_DROPPED)
    expected = answer.rsplit("####", 1)[-1].strip().translate(_DROPPED)
    return 1.0 if extracted and extracted == expected else 0.0
