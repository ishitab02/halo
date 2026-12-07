"""The Grounded Pager task contract: the system prompt, the fault vocabulary, the reply format and the seed range,
fault families and service-name pool of every split."""

import re
from dataclasses import dataclass

GENERATOR_VERSION = "1.3.0"

TRAIN_FAULTS = (
    "conn_pool_exhaustion",
    "bad_deploy",
    "dns_failure",
    "cert_expiry",
    "disk_full",
    "memory_leak_oom",
    "config_error",
    "upstream_rate_limit",
)
HELDOUT_FAULTS = ("clock_skew", "queue_consumer_stall")
FAULTS = TRAIN_FAULTS + HELDOUT_FAULTS

MAX_EVIDENCE_IDS = 3
MAX_PROMPT_CHARS = 9000
LINE_ID_PATTERN = re.compile(r"\bL\d{3}\b")
ANSWER_PATTERN = re.compile(r"^[a-z0-9_]+\|[a-z0-9_]+$")

_REPLY_RULES = (
    "ROOT_CAUSE: \\boxed{<service>|<fault>}\n"
    f"EVIDENCE: <one to {MAX_EVIDENCE_IDS} line IDs of that service's own events, metrics or logs that show the fault, "
    "comma-separated>\n"
    "WHY: <one or two sentences that use only facts from the cited lines>\n"
    "<service> is the service where the fault itself sits, not one that fails because of it, written exactly as in "
    "the bundle. <fault> is one of: "
    f"{', '.join(FAULTS)}.\n"
    "Do not claim that you took any action."
)

SYSTEM_PROMPT = (
    "You are an on-call assistant. You read an incident bundle: a service map, events, metrics and logs. "
    "Every line has an ID such as L017.\n"
    "Find the single root cause and reply in exactly this format, with nothing before or after it:\n" + _REPLY_RULES
)

INVESTIGATION_PROMPT = (
    "You are an on-call assistant. An alert fired, and the incident bundle behind it (a service map, events, metrics "
    "and logs) is read one service at a time through the tools. Every line has an ID such as L017. "
    "The number of tool calls is limited.\n"
    "Once the single root cause is found, reply in exactly this format, with nothing before or after it:\n"
    + _REPLY_RULES
)


@dataclass(frozen=True)
class SplitSpec:
    """One split: its item seeds are ``first_seed`` up to ``first_seed + size`` (``size`` None is unbounded)."""

    first_seed: int
    size: int | None
    faults: tuple[str, ...]
    name_pool: str


SPLITS = {
    "train": SplitSpec(0, 100_000, TRAIN_FAULTS, "a"),
    "val": SplitSpec(900_000, 10_000, TRAIN_FAULTS, "b"),
    "gate": SplitSpec(950_000, 1_000, TRAIN_FAULTS, "b"),
    "test": SplitSpec(1_000_000, 300, TRAIN_FAULTS, "b"),
    "heldout": SplitSpec(1_500_000, 200, HELDOUT_FAULTS, "b"),
    "fresh": SplitSpec(2_000_000, 1_000_000, TRAIN_FAULTS, "b"),
    "fresh_heldout": SplitSpec(3_000_000, None, HELDOUT_FAULTS, "b"),
}


def format_answer(service: str, fault: str) -> str:
    return f"{service}|{fault}"


def build_prompt(bundle: str) -> list[dict[str, str]]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": bundle}]
