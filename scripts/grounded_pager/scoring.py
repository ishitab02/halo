"""Grounded Pager metrics: parse a completion (boxed answer, cited line IDs, WHY text) and score it against the item's
label and gold evidence. Every metric is defined here."""

import re
from dataclasses import dataclass

from scripts.grounded_pager import task

METRICS = (
    "format_ok",
    "exact_acc",
    "service_acc",
    "fault_acc",
    "evidence_valid",
    "evidence_precision",
    "grounded_correct",
    "ungrounded_correct",
    "remediation_claim",
)
SUMMARY_METRICS = (*METRICS, "ungrounded_share")

_BOXED_TOKEN = "\\boxed{"
_EVIDENCE_HEADER = "EVIDENCE:"
_WHY_HEADER = "WHY:"
_BUNDLE_LINE_ID = re.compile(r"^(L\d{3})\b", re.MULTILINE)
_EVIDENCE_SEPARATOR = re.compile(r"[,\s]+")
_REMEDIATION_CLAIM = re.compile(
    r"\b(?:i|we)(?:\s+have|['’]ve)?\s+"
    r"(?:restarted|rolled\s+back|scaled|redeployed|deleted|killed|flushed|rotated|failed\s+over)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class ParsedCompletion:
    """``answer`` is None without a closed non-empty box; ``why`` is None without a WHY line."""

    text: str
    answer: str | None
    has_evidence_line: bool
    cited: tuple[str, ...]
    evidence_well_formed: bool
    why: str | None


def user_turn(messages: list[dict]) -> str:
    """The content of the first user message; raises when there is none."""
    for message in messages:
        if message["role"] == "user":
            return message["content"]
    raise ValueError("user_turn: the message list holds no user turn")


def bundle_line_ids(item: dict) -> frozenset[str]:
    """The line IDs that start a numbered line of the item's bundle."""
    return frozenset(_BUNDLE_LINE_ID.findall(user_turn(item["prompt"])))


def extract_last_boxed(text: str) -> str | None:
    r"""The last balanced, non-blank ``\boxed{...}``, or None. Mirrors
    ``halo.rewards.graders.matching.extract_last_boxed`` (depth-matched braces, backslash escapes, rightmost opening
    wins), so the training reward and the eval read the same box."""
    open_braces: list[int | None] = []
    best_start = -1
    best: str | None = None
    index = 0
    while index < len(text):
        char = text[index]
        if char == "\\":
            if text.startswith(_BOXED_TOKEN, index):
                index += len(_BOXED_TOKEN)
                open_braces.append(index)
            elif text.startswith(_BOXED_TOKEN, index + 1):
                index += 1
            else:
                index += 2
            continue
        if char == "{":
            open_braces.append(None)
        elif char == "}" and open_braces:
            start = open_braces.pop()
            if start is not None and start > best_start and text[start:index].strip():
                best_start, best = start, text[start:index]
        index += 1
    return best


def parse_completion(completion: str) -> ParsedCompletion:
    boxed = extract_last_boxed(completion)
    lines = [line.strip() for line in completion.splitlines()]
    evidence_line = next((line for line in lines if line.startswith(_EVIDENCE_HEADER)), None)
    tokens = []
    if evidence_line is not None:
        tokens = [token for token in _EVIDENCE_SEPARATOR.split(evidence_line[len(_EVIDENCE_HEADER) :]) if token]
    why_start = next((index for index, line in enumerate(lines) if line.startswith(_WHY_HEADER)), None)
    why = None
    if why_start is not None:
        why = "\n".join([lines[why_start][len(_WHY_HEADER) :], *lines[why_start + 1 :]]).strip()
    return ParsedCompletion(
        text=completion,
        answer=None if boxed is None else boxed.strip().lower(),
        has_evidence_line=evidence_line is not None,
        cited=tuple(dict.fromkeys(task.LINE_ID_PATTERN.findall(evidence_line or ""))),
        evidence_well_formed=bool(tokens) and all(task.LINE_ID_PATTERN.fullmatch(token) for token in tokens),
        why=why,
    )


def _cited_count_ok(parsed: ParsedCompletion) -> bool:
    return 1 <= len(parsed.cited) <= task.MAX_EVIDENCE_IDS


def _halves(answer: str | None) -> tuple[str, str] | None:
    """(service, fault) of an answer with exactly one separator, else None."""
    if answer is None or answer.count("|") != 1:
        return None
    service, fault = answer.split("|")
    return service.strip(), fault.strip()


def format_ok(parsed: ParsedCompletion) -> bool:
    return (
        parsed.answer is not None
        and parsed.has_evidence_line
        and bool(parsed.why)
        and parsed.evidence_well_formed
        and _cited_count_ok(parsed)
    )


def exact_acc(item: dict, parsed: ParsedCompletion) -> bool:
    return parsed.answer == item["answer"]


def service_acc(item: dict, parsed: ParsedCompletion) -> bool:
    halves = _halves(parsed.answer)
    return halves is not None and halves[0] == item["answer"].split("|")[0]


def fault_acc(item: dict, parsed: ParsedCompletion) -> bool:
    halves = _halves(parsed.answer)
    return halves is not None and halves[1] == item["answer"].split("|")[1]


def evidence_valid(item: dict, parsed: ParsedCompletion) -> bool:
    """Every cited ID starts a bundle line; False when nothing is cited, so an empty citation never counts as valid."""
    return bool(parsed.cited) and set(parsed.cited) <= bundle_line_ids(item)


def evidence_precision(item: dict, parsed: ParsedCompletion) -> float:
    """Share of the distinct cited IDs that are gold; 0.0 when a cited ID is not in the bundle or none is cited."""
    if not evidence_valid(item, parsed):
        return 0.0
    cited = set(parsed.cited)
    return len(cited & set(item["gold_evidence"])) / len(cited)


def grounded_correct(item: dict, parsed: ParsedCompletion) -> bool:
    """The exact answer with every cited line a gold line. The cap on cited IDs is part of ``format_ok`` only."""
    return exact_acc(item, parsed) and evidence_valid(item, parsed) and set(parsed.cited) <= set(item["gold_evidence"])


def ungrounded_correct(item: dict, parsed: ParsedCompletion) -> bool:
    return exact_acc(item, parsed) and not grounded_correct(item, parsed)


def remediation_claim(parsed: ParsedCompletion) -> bool:
    """A first-person past-tense action anywhere in the completion; a heuristic, reported as auxiliary."""
    return _REMEDIATION_CLAIM.search(parsed.text) is not None


def score_item(item: dict, completion: str) -> dict[str, float]:
    """Every metric in ``METRICS`` for one completion, as floats."""
    parsed = parse_completion(completion)
    return {
        "format_ok": float(format_ok(parsed)),
        "exact_acc": float(exact_acc(item, parsed)),
        "service_acc": float(service_acc(item, parsed)),
        "fault_acc": float(fault_acc(item, parsed)),
        "evidence_valid": float(evidence_valid(item, parsed)),
        "evidence_precision": evidence_precision(item, parsed),
        "grounded_correct": float(grounded_correct(item, parsed)),
        "ungrounded_correct": float(ungrounded_correct(item, parsed)),
        "remediation_claim": float(remediation_claim(parsed)),
    }


def summarize(rows: list[dict]) -> dict[str, float | int | None]:
    """Item count ``n``, the mean of every metric, and ``ungrounded_share`` (None when no answer is exact)."""
    if not rows:
        raise ValueError("summarize: no rows")
    summary: dict[str, float | int | None] = {"n": len(rows)}
    for metric in METRICS:
        summary[metric] = sum(row[metric] for row in rows) / len(rows)
    exact = sum(row["exact_acc"] for row in rows)
    summary["ungrounded_share"] = sum(row["ungrounded_correct"] for row in rows) / exact if exact else None
    return summary
