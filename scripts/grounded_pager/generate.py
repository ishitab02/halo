"""The item generator and its CLI. One seed draws a topology, a fault, its spread, the red herrings and the background
traffic, and gives the bundle with its label and gold evidence lines. Run as ``python
scripts/grounded_pager/generate.py --split gate --n 300 --out gate.jsonl``."""

import argparse
import json
import random
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.grounded_pager import task  # noqa: E402
from scripts.grounded_pager.faults import (  # noqa: E402
    COLLATERAL_WARNINGS,
    FAMILIES,
    HUB_HEAVY_CLIENT,
    HUB_PRESSURE,
    PRESSURE_METRICS,
    PRESSURE_SYMPTOMS,
    UNNAMED_VICTIM_ERRORS,
    UNNAMED_VICTIM_WARNINGS,
    VICTIM_ERRORS,
    VICTIM_WARNINGS,
    BadDeploy,
    ConfigError,
    FaultFamily,
)
from scripts.grounded_pager.render import (  # noqa: E402
    BACKGROUND,
    ERROR,
    HERRING,
    INFO,
    LINE_RANGE,
    ROOT,
    VICTIM,
    WARN,
    Bundle,
    EventRecord,
    LogRecord,
    MetricRecord,
    assemble_bundle,
    sample_clock,
    sample_styles,
    verify_bundle_size,
)
from scripts.grounded_pager.topology import (  # noqa: E402
    API,
    EDGE,
    NAME_POOLS,
    PROXY,
    SERVICE,
    STORE,
    NamePool,
    Topology,
    sample_topology,
)

TARGET_LINES = (60, 64)
CHAR_TARGET = 5400
METRIC_LINES = (11, 14)
MIN_BACKGROUND_LINES = 4
QUIET_ROOT_SHARE = 0.42
LOUD_ROOT_SHARE = 0.12
EXPLICIT_SYMPTOM_SHARE = 0.5
DIRECT_NAMED_SHARE = 0.2
RELAYED_NAMED_SHARE = 0.5
COLLATERAL_SHARE = 0.7
DEPENDENCY_LINE_SHARE = 0.6
PRESSURE_SHARE = 0.85
LATE_FAULT_SHARE = 0.58
HUB_NAMES_ROOT_SHARE = 0.4
SHARED_ALERT_MAX_HOP = 3
SHARED_TOPOLOGY_DRAWS = 50
LATE_FAULT = "late_fault_elsewhere"

QUIET = "quiet"
NORMAL = "normal"
LOUD = "loud"

DEPLOYABLE = (EDGE, API, SERVICE, PROXY)
LOGGING = (EDGE, API, SERVICE, PROXY, STORE)
CALLING = (EDGE, API, SERVICE)

ALERT_SYMPTOMS = (
    "http_5xx > 5%",
    "p99_latency > 2s",
    "availability < 99%",
    "success ratio < 95%",
    "request failures spiking",
    "synthetic check failing",
)
BASELINE_EVENTS = (
    "autoscaler: {svc} scaled {a} -> {b} replicas",
    "cron job {job} on {svc} completed in {n}s",
    "backup snapshot of {svc} finished ({n} MB)",
    "log rotation on {svc} completed",
    "feature flag sync for {svc}: no changes",
)
BACKGROUND_LINES = (
    "GET /healthz 200 {ms}ms",
    "request ok status=200 {ms}ms",
    "flushed {n} records",
    "cache refresh ok, {n} keys",
    "pool stats: {few} of {n} in use",
    "resolved {few} endpoints in {ms}ms",
    "config rev unchanged",
    "ntp sync ok, offset 0.00{few}s",
    "offsets committed, lag 0",
    "tls certificate valid {n} more days",
    "disk usage {pct}%",
    "gc cycle done in {ms}ms",
    "provider quota usage {pct}%",
    "heartbeat ok",
    "task tick, {n} items",
    "cache hit ratio 0.9{few}",
)
DEPENDENCY_LINES = (
    "call {dep} ok {ms}ms",
    "{dep} responded in {ms}ms",
    "conn to {dep} reused, {few} idle",
    "{dep} probe ok",
    "{few} calls to {dep} in last 10s, 0 failed",
)
PRE_FAULT_ERRORS = (
    "failed to push metrics batch: collector returned 502, batch dropped",
    "export to analytics sink failed: timeout after 30s, next attempt in 15m",
    "email digest job failed: template {name} missing",
    "cache warmup error: key {name} too large, skipped",
    "thumbnail render failed for asset {n}: unsupported format",
    "report upload failed: bucket returned 403 for {name}",
)
ASSET_NAMES = ("weekly_summary", "promo_banner", "onboarding_v2", "invoice_pdf")
CRON_WARNINGS = (
    "cron {job}: run took {n}s, longer than usual",
    "batch {job} skipped {n} malformed rows",
    "cron {job}: lock held by another run, skipping this cycle",
    "batch {job} finished with {n} soft failures",
)
CRON_JOBS = ("nightly_export", "ledger_reconcile", "index_rebuild", "stale_session_sweep", "report_rollup")
GC_PAUSES = (
    "GC pause {ms}ms (young generation), heap after {pct}%",
    "stop-the-world pause {ms}ms, {pct}% heap live",
)
HEALTH_FLAP_EVENTS = ("health check {svc}: failing (1/3 probes)", "health check {svc}: passing again")
HEALTH_FLAP_LINE = "readiness probe timed out once, recovered on next probe"
UNRELATED_DEPLOY_LINE = "started build {new}, health checks passing"
CONFIG_RELOAD_LINE = "config rev {b} loaded, all fields valid"
CERT_RENEWAL_EVENT = "cert_manager: certificate {svc}_tls renewed, valid for {n} days"
TRANSIENT_429_LINE = "429 from partner sandbox endpoint, succeeded on retry {few}"
DISK_NOTICE_LINE = "volume /data at {pct}%, cleanup scheduled"
SLOW_DNS_LINE = "slow DNS lookup for {svc}.svc.cluster.local: {ms}ms"
DEPENDENCY_BLIPS = (
    "slow response from {dep}: {ms}ms, within timeout",
    "retry to {dep} succeeded on attempt {few}",
    "connection to {dep} reset, reconnected in {ms}ms",
    "{dep} latency p99 {ms}ms, near alert threshold",
)
DEPENDENCY_BLIP_ERROR = "call to {dep} failed once: connection reset, retry ok"
STEADY_METRICS = (("cpu_used", "%", 20, 60), ("p99_latency", "ms", 40, 300), ("open_conns", "conns", 20, 200))


@dataclass(frozen=True)
class Victim:
    name: str
    hop: int
    dep: str
    onset: int


@dataclass
class Scene:
    """The records of one incident while it is built; times are seconds from the window start."""

    topology: Topology
    pool: str
    root: str
    t0: int
    end: int
    hub: str | None = None
    victims: dict[str, Victim] = field(default_factory=dict)
    events: list[EventRecord] = field(default_factory=list)
    metrics: list[MetricRecord] = field(default_factory=list)
    logs: list[LogRecord] = field(default_factory=list)

    def size(self) -> int:
        return len(self.events) + len(self.metrics) + len(self.logs)

    def is_calm(self, name: str) -> bool:
        return name not in (self.root, self.hub) and name not in self.victims

    def blamed(self, name: str) -> str:
        """The service at the end of the chain of failing dependencies that starts at victim ``name``."""
        while name in self.victims:
            name = self.victims[name].dep
        return name

    def bystander(self, rng: random.Random, kinds: tuple[str, ...]) -> str:
        """A service of ``kinds`` other than the root, outside the affected set when one exists."""
        eligible = [name for name in self.topology.of_kind(*kinds) if name != self.root]
        calm = [name for name in eligible if self.is_calm(name)]
        return rng.choice(calm or eligible)

    def healthy_callees(self, name: str) -> list[str]:
        return [callee for callee in self.topology.callees(name) if self.is_calm(callee)]

    def add_metric(self, metric: MetricRecord) -> None:
        if not any(seen.service == metric.service and seen.name == metric.name for seen in self.metrics):
            self.metrics.append(metric)

    def herring_log(self, t: int, service: str, level: str, text: str) -> None:
        self.logs.append(LogRecord(t, service, level, text, HERRING))


@dataclass(frozen=True)
class Incident:
    """A built item with the records behind it."""

    item: dict
    bundle: Bundle
    topology: Topology
    t0: int
    alert_victim: str
    alert_at: int
    root_mode: str
    hub: str | None = None


def _version(rng: random.Random) -> tuple[str, str]:
    major, minor, patch = rng.randint(1, 6), rng.randint(0, 30), rng.randint(0, 40)
    return f"v{major}.{minor}.{patch}", f"v{major}.{minor}.{patch + 1}"


def _unrelated_deploy(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, DEPLOYABLE)
    old, new = _version(rng)
    at = rng.randint(30, scene.t0 - 240)
    text = rng.choice(BadDeploy.rollouts.of(scene.pool)).format(root=service, old=old, new=new, pods=rng.randint(2, 6))
    scene.events.append(EventRecord(at, service, text))
    scene.herring_log(at + rng.randint(5, 40), service, INFO, UNRELATED_DEPLOY_LINE.format(new=new))


def _cron_warning(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, LOGGING)
    job, phrasing = rng.choice(CRON_JOBS), rng.choice(CRON_WARNINGS)
    period = rng.randint(300, 600)
    for at in range(rng.randint(20, period), scene.end - 10, period)[:3]:
        scene.herring_log(at, service, WARN, phrasing.format(job=job, n=rng.randint(3, 90)))


def _gc_pause_on_victim(scene: Scene, rng: random.Random) -> None:
    service = rng.choice(list(scene.victims))
    for _ in range(rng.randint(2, 3)):
        text = rng.choice(GC_PAUSES).format(ms=rng.randint(180, 900), pct=rng.randint(35, 70))
        scene.herring_log(rng.randint(10, scene.end - 10), service, WARN, text)


def _flapping_health_check(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, DEPLOYABLE)
    failing, passing = HEALTH_FLAP_EVENTS
    at = rng.randint(30, scene.end - 120)
    scene.events.append(EventRecord(at, service, failing.format(svc=service)))
    scene.events.append(EventRecord(at + rng.randint(20, 60), service, passing.format(svc=service)))
    scene.herring_log(at + rng.randint(1, 15), service, WARN, HEALTH_FLAP_LINE)


def _pre_fault_errors(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, LOGGING)
    for _ in range(rng.randint(2, 3)):
        text = rng.choice(PRE_FAULT_ERRORS).format(name=rng.choice(ASSET_NAMES), n=rng.randint(1000, 99999))
        scene.herring_log(rng.randint(10, scene.t0 - 30), service, ERROR, text)


def _metric_bump_unrelated(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, LOGGING)
    name, unit, low, high = rng.choice(STEADY_METRICS)
    before = rng.randint(low, high)
    scene.add_metric(MetricRecord(service, name, str(before), str(before + before // 3 + rng.randint(4, 12)), unit))


def _benign_config_reload(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, DEPLOYABLE)
    at, rev = rng.randint(30, scene.t0 - 120), rng.randint(12, 480)
    level = rng.choice(("info", "debug", "warn"))
    text = rng.choice(ConfigError.changes.of(scene.pool)).format(
        root=service, field="log_level", bad=level, was=rev, rev=rev + 1
    )
    scene.events.append(EventRecord(at, service, text))
    scene.herring_log(at + rng.randint(2, 20), service, INFO, CONFIG_RELOAD_LINE.format(b=rev + 1))


def _cert_renewal_notice(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, DEPLOYABLE)
    text = CERT_RENEWAL_EVENT.format(svc=service, n=rng.choice((60, 90, 365)))
    scene.events.append(EventRecord(rng.randint(30, scene.end - 60), service, text))


def _transient_429(scene: Scene, rng: random.Random) -> None:
    text = TRANSIENT_429_LINE.format(few=rng.randint(1, 2))
    scene.herring_log(rng.randint(10, scene.end - 10), scene.bystander(rng, CALLING), WARN, text)


def _disk_usage_notice(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, (STORE, SERVICE, API))
    used = rng.randint(72, 83)
    scene.herring_log(rng.randint(10, scene.end - 10), service, WARN, DISK_NOTICE_LINE.format(pct=used))
    disk = FAMILIES["disk_full"]
    scene.add_metric(MetricRecord(service, disk.metric_name, str(used - 2), str(used), disk.metric_unit))


def _slow_dns_lookup(scene: Scene, rng: random.Random) -> None:
    service = scene.bystander(rng, CALLING)
    target = rng.choice(scene.topology.callees(service) or [service])
    text = SLOW_DNS_LINE.format(svc=target, ms=rng.randint(120, 480))
    scene.herring_log(rng.randint(10, scene.end - 10), service, WARN, text)


def _dependency_blip(scene: Scene, rng: random.Random) -> None:
    """A bystander's or victim's passing trouble with a healthy callee."""
    hosts = scene.topology.of_kind(*CALLING)
    callers = [name for name in hosts if name != scene.root and scene.healthy_callees(name)]
    if not callers:
        return
    victim_callers = [name for name in callers if name in scene.victims]
    if victim_callers:
        victim_callers.sort(key=lambda name: (scene.victims[name].hop, name), reverse=True)
        chosen = victim_callers[:3]
    else:
        chosen = [rng.choice(callers)]
    for service in chosen:
        dep = rng.choice(scene.healthy_callees(service))
        if victim_callers or rng.random() < 0.85:
            scene.herring_log(rng.randint(10, scene.t0 - 30), service, ERROR, DEPENDENCY_BLIP_ERROR.format(dep=dep))
            scene.herring_log(
                rng.randint(15, scene.end - 30),
                dep,
                ERROR,
                rng.choice(PRE_FAULT_ERRORS).format(name=rng.choice(ASSET_NAMES), n=rng.randint(1000, 99999)),
            )
        for _ in range(rng.randint(1, 2)):
            text = rng.choice(DEPENDENCY_BLIPS).format(dep=dep, ms=rng.randint(120, 900), few=rng.randint(2, 3))
            scene.herring_log(rng.randint(10, scene.end - 10), service, WARN, text)


HERRINGS: tuple[tuple[str, float, Callable[[Scene, random.Random], None]], ...] = (
    ("unrelated_deploy", 0.35, _unrelated_deploy),
    ("cron_warning", 0.4, _cron_warning),
    ("gc_pause_on_victim", 0.35, _gc_pause_on_victim),
    ("flapping_health_check", 0.3, _flapping_health_check),
    ("pre_fault_errors", 0.45, _pre_fault_errors),
    ("metric_bump_unrelated", 0.4, _metric_bump_unrelated),
    ("benign_config_reload", 0.15, _benign_config_reload),
    ("cert_renewal_notice", 0.15, _cert_renewal_notice),
    ("transient_429", 0.15, _transient_429),
    ("disk_usage_notice", 0.15, _disk_usage_notice),
    ("slow_dns_lookup", 0.15, _slow_dns_lookup),
    ("dependency_blip", 0.85, _dependency_blip),
)


def _require_split(split: str) -> task.SplitSpec:
    if split not in task.SPLITS:
        raise ValueError(f"unknown split {split!r}; task.SPLITS holds {', '.join(task.SPLITS)}")
    return task.SPLITS[split]


def _require_seeds(split: str, first_seed: int, count: int) -> task.SplitSpec:
    spec = _require_split(split)
    stop = None if spec.size is None else spec.first_seed + spec.size
    if count < 0 or first_seed < spec.first_seed or (stop is not None and first_seed + count > stop):
        raise ValueError(
            f"seeds {first_seed} to {first_seed + count - 1} fall outside split {split!r}, "
            f"which owns {spec.first_seed} to {'any larger seed' if stop is None else stop - 1}"
        )
    return spec


def _sample_shared_dependency(rng: random.Random, pool: NamePool, family: FaultFamily) -> tuple[Topology, str, str]:
    """A topology in which a root candidate of ``family`` calls a store or proxy that another service calls too,
    with that root and that dependency."""
    for _ in range(SHARED_TOPOLOGY_DRAWS):
        topology = sample_topology(rng, pool, family.requires)
        pairs = [
            (root, callee)
            for root in family.root_candidates(topology)
            for callee in topology.callees(root)
            if topology.kinds[callee] in (STORE, PROXY) and len(topology.callers(callee)) > 1
        ]
        if pairs:
            return (topology, *rng.choice(pairs))
    raise ValueError(f"no topology in {SHARED_TOPOLOGY_DRAWS} draws gives {family.fault} a root with a shared store")


def first_victims(family: FaultFamily, topology: Topology, root: str, hub: str | None) -> list[tuple[str, str]]:
    """The services hit first, each with the dependency it sees failing: the other callers of ``hub`` when the root
    saturates one, then the family's own."""
    behind_hub = [(caller, hub) for caller in topology.callers(hub) if caller != root] if hub else []
    return behind_hub + family.first_victims(topology, root)


def _draw_root_mode(rng: random.Random) -> str:
    draw = rng.random()
    if draw < QUIET_ROOT_SHARE:
        return QUIET
    return LOUD if draw < QUIET_ROOT_SHARE + LOUD_ROOT_SHARE else NORMAL


def _add_root_evidence(
    scene: Scene,
    family: FaultFamily,
    details: dict,
    mode: str,
    rng: random.Random,
    *,
    silent_logs: bool = False,
) -> int:
    """Add the gold records (diagnostic lines unless ``silent_logs``, trigger events, metric); return when the root
    first fails callers."""
    if not silent_logs:
        count = rng.randint(5, 6) if mode == LOUD else rng.randint(1, 2) if mode == QUIET else rng.randint(2, 3)
        first = scene.t0 + rng.randint(3, 45)
        times = sorted([first] + [rng.randint(first, min(first + 300, scene.end - 20)) for _ in range(count - 1)])
        diagnostics = family.diagnostics.of(scene.pool)
        order = rng.sample(diagnostics, len(diagnostics))
        if mode == NORMAL:
            levels = [rng.choice((WARN, ERROR)) for _ in range(count)]
            if ERROR not in levels:
                levels[rng.randrange(count)] = ERROR
        else:
            levels = [WARN if mode == QUIET else ERROR] * count
        for index, (at, level) in enumerate(zip(times, levels, strict=True)):
            text = order[index % len(order)].format_map(details)
            scene.logs.append(LogRecord(at, scene.root, level, text, ROOT, gold=True))
    else:
        first = scene.t0 + rng.randint(3, 45)
    effect = first
    for offset, phrasing in family.trigger_events(scene.pool, rng):
        scene.events.append(EventRecord(scene.t0 + offset, scene.root, phrasing.format_map(details), gold=True))
        effect = max(effect, scene.t0 + offset)
    before, after = family.faulted_metric(rng)
    scene.metrics.append(MetricRecord(scene.root, family.metric_name, before, after, family.metric_unit, gold=True))
    return effect


def _propagate(scene: Scene, family: FaultFamily, effect: int, rng: random.Random) -> None:
    """Walk the callers upward from the first victims; each hop adds 5 to 90 s, held inside the window."""
    latest = scene.end - 150

    def reach(name: str, hop: int, dep: str, after: int) -> Victim:
        return Victim(name, hop, dep, min(after + rng.randint(5, 90), latest))

    direct = first_victims(family, scene.topology, scene.root, scene.hub)
    frontier = [reach(name, 1, dep, effect) for name, dep in direct]
    while frontier:
        reached = []
        for victim in frontier:
            if victim.name in (scene.root, scene.hub) or victim.name in scene.victims:
                continue
            scene.victims[victim.name] = victim
            reached += [
                reach(caller, victim.hop + 1, victim.name, victim.onset)
                for caller in scene.topology.callers(victim.name)
            ]
        frontier = reached
    if not scene.victims:
        raise ValueError(f"fault on {scene.root} reaches no caller; every root candidate has one by construction")


def _add_victim_symptoms(
    scene: Scene, family: FaultFamily, details: dict, alert_victim: str, mode: str, rng: random.Random
) -> None:
    """Add every victim's lines. Unless the root is loud, the alerted victim logs more ERROR lines than the root. A
    victim's first line names the dependency it sees failing, so the chain to the root follows the service map."""
    root_errors = sum(log.level == ERROR for log in scene.logs if log.role == ROOT)
    explicit = rng.random() < EXPLICIT_SYMPTOM_SHARE
    for victim in scene.victims.values():
        if victim.name == alert_victim:
            errors = rng.randint(2, 4) if mode == LOUD else max(root_errors + rng.randint(1, 3), rng.randint(4, 6))
            warnings = rng.randint(1, 2)
        elif victim.hop == 1:
            errors, warnings = rng.randint(1, 2), rng.randint(0, 1)
        else:
            errors, warnings = rng.randint(2, 3), rng.randint(0, 1)
        levels = [ERROR] * errors + [WARN] * warnings
        bystanders = scene.healthy_callees(victim.name)
        seen = details | (family.victim_details(scene.topology, victim.name, rng) if victim.hop == 1 else {})
        named_share = DIRECT_NAMED_SHARE if victim.hop == 1 else RELAYED_NAMED_SHARE
        rng.shuffle(levels)
        last = min(victim.onset + 420, scene.end - 5)
        times = sorted([victim.onset] + [rng.randint(victim.onset, last) for _ in levels[1:]])
        for index, (at, level) in enumerate(zip(times, levels, strict=True)):
            named = index == 0 or rng.random() < named_share
            fill = seen | {"dep": victim.dep, "ms": rng.choice((1000, 2000, 3000, 5000)), "k": rng.randint(2, 5)}
            if level == WARN and not named and bystanders and rng.random() < COLLATERAL_SHARE:
                phrasing, fill = rng.choice(COLLATERAL_WARNINGS.of(scene.pool)), {"other": rng.choice(bystanders)}
            elif level == WARN:
                phrasing = rng.choice((VICTIM_WARNINGS if named else UNNAMED_VICTIM_WARNINGS).of(scene.pool))
            elif not named:
                phrasing = rng.choice(UNNAMED_VICTIM_ERRORS.of(scene.pool))
            elif explicit and victim.hop == 1 and victim.dep != scene.hub and rng.random() < 0.6:
                phrasing = rng.choice(family.victim_symptoms.of(scene.pool))
            else:
                phrasing = rng.choice(VICTIM_ERRORS.of(scene.pool))
            spare = 0 if victim.name == alert_victim or index == 0 else 1
            scene.logs.append(LogRecord(at, victim.name, level, phrasing.format_map(fill), VICTIM, spare=spare))


def _add_hub_pressure(scene: Scene, effect: int, rng: random.Random) -> None:
    """The shared dependency fills up once the root floods it. It logs the saturation, names the root in
    HUB_NAMES_ROOT_SHARE of incidents, and carries no gold line: the fault is not its own."""
    slots = rng.choice((100, 200, 500))
    fill = {"root": scene.root, "n": slots, "k": slots - rng.randint(5, slots // 4)}
    phrasings = rng.sample(HUB_PRESSURE.of(scene.pool), rng.randint(2, 3))
    if rng.random() < HUB_NAMES_ROOT_SHARE:
        phrasings.append(rng.choice(HUB_HEAVY_CLIENT.of(scene.pool)))
    last = min(effect + 300, scene.end - 20)
    for phrasing in phrasings:
        text = phrasing.format_map(fill | {"w": rng.randint(12, 90), "ms": rng.choice((1000, 2000, 3000, 5000))})
        at = rng.randint(min(effect + 1, last), last)
        scene.logs.append(LogRecord(at, scene.hub, rng.choice((WARN, ERROR)), text, VICTIM))
    scene.add_metric(
        MetricRecord(scene.hub, "open_conns", str(rng.randint(slots // 10, slots // 2)), str(slots), "conns")
    )


def _add_victim_pressure(scene: Scene, rng: random.Random) -> None:
    """A victim backs up behind its failing dependency and shows resource trouble of its own, later than its first
    symptom. Victims further from the root are preferred, so the lines seldom name the root."""
    relayed = [victim for victim in scene.victims.values() if victim.hop > 1]
    pressed = rng.sample(relayed, min(len(relayed), rng.randint(1, 2))) or [rng.choice(list(scene.victims.values()))]
    for victim in pressed:
        last = min(victim.onset + 420, scene.end - 5)
        for _ in range(rng.randint(2, 3)):
            text = rng.choice(PRESSURE_SYMPTOMS.of(scene.pool)).format(
                dep=victim.dep, n=rng.choice((16, 32, 64, 100)), w=rng.randint(12, 90), pct=rng.randint(88, 96)
            )
            at = rng.randint(min(victim.onset + 1, last), last)
            scene.logs.append(LogRecord(at, victim.name, rng.choice((WARN, ERROR)), text, VICTIM, spare=1))
        name, unit, low, high, peak_low, peak_high = rng.choice(PRESSURE_METRICS)
        scene.add_metric(
            MetricRecord(victim.name, name, str(rng.randint(low, high)), str(rng.randint(peak_low, peak_high)), unit)
        )


def _add_late_fault(scene: Scene, faults: tuple[str, ...], alert_at: int, rng: random.Random) -> bool:
    """A second, unrelated fault on a bystander that starts after the alert fired, so it cannot be the cause."""
    options = []
    for fault in faults:
        family = FAMILIES[fault]
        options += [(family, name) for name in family.root_candidates(scene.topology) if scene.is_calm(name)]
    if not options:
        return False
    family, service = rng.choice(options)
    details = {"root": service, **family.details(scene.topology, service, rng)}
    start = rng.randint(alert_at + 15, scene.end - 5)
    for phrasing in rng.sample(family.diagnostics.of(scene.pool), rng.randint(1, 2)):
        at = rng.randint(start, scene.end - 1)
        scene.herring_log(at, service, rng.choice((WARN, ERROR)), phrasing.format_map(details))
    immediate = [phrasing for offset, phrasing in family.trigger_events(scene.pool, rng) if offset == 0]
    if immediate:
        scene.events.append(EventRecord(start, service, immediate[0].format_map(details)))
    before, after = family.faulted_metric(rng)
    scene.add_metric(MetricRecord(service, family.metric_name, before, after, family.metric_unit))
    return True


def _add_baseline_events(scene: Scene, rng: random.Random) -> None:
    for _ in range(rng.randint(1, 3)):
        service = scene.bystander(rng, DEPLOYABLE)
        replicas = rng.randint(2, 5)
        text = rng.choice(BASELINE_EVENTS).format(
            svc=service, a=replicas, b=replicas + 1, job=rng.choice(CRON_JOBS), n=rng.randint(4, 300)
        )
        scene.events.append(EventRecord(rng.randint(10, scene.end - 10), service, text))


def _add_victim_metrics(scene: Scene, alert_victim: str, rng: random.Random) -> None:
    def failures(service: str) -> MetricRecord:
        return MetricRecord(service, "http_5xx", str(rng.randint(0, 1)), str(rng.randint(6, 60)), "%")

    def latency(service: str) -> MetricRecord:
        return MetricRecord(service, "p99_latency", str(rng.randint(60, 300)), str(rng.randint(1500, 9000)), "ms")

    scene.add_metric(failures(alert_victim))
    scene.add_metric(latency(alert_victim))
    others = [name for name in scene.victims if name != alert_victim]
    for service in rng.sample(others, min(len(others), rng.randint(1, 3))):
        scene.add_metric(rng.choice((failures, latency))(service))


def _add_steady_metrics(scene: Scene, rng: random.Random) -> None:
    """Fill up to METRIC_LINES with flat readings on unaffected services, the families' metrics included."""
    calm = [name for name in scene.topology.of_kind(*LOGGING) if scene.is_calm(name)]
    target = rng.randint(*METRIC_LINES)
    lookalikes = list(FAMILIES.values())
    for _ in range(40):
        if not calm or len(scene.metrics) >= target:
            break
        service = rng.choice(calm)
        if rng.random() < 0.5:
            family = rng.choice(lookalikes)
            before, after = family.steady_metric(rng)
            scene.add_metric(MetricRecord(service, family.metric_name, before, after, family.metric_unit))
        else:
            name, unit, low, high = rng.choice(STEADY_METRICS)
            before = rng.randint(low, high)
            scene.add_metric(MetricRecord(service, name, str(before), str(before + rng.randint(-3, 3)), unit))
    rng.shuffle(scene.metrics)


def _add_background(scene: Scene, count: int, rng: random.Random, *, skip_root: bool = False) -> None:
    """Add INFO traffic, some of it naming a dependency that is healthy at that moment. The root goes quiet once the
    fault starts, a victim once its symptoms begin."""

    def healthy_until(service: str) -> int:
        if service in (scene.root, scene.hub):
            return scene.t0
        return scene.victims[service].onset if service in scene.victims else scene.end

    hosts = scene.topology.of_kind(*LOGGING)
    if skip_root:
        hosts = tuple(host for host in hosts if host != scene.root)
    for _ in range(count):
        service = rng.choice(hosts)
        until = healthy_until(service)
        callees = scene.topology.callees(service)
        phrasing, dep = rng.choice(BACKGROUND_LINES), None
        if callees and rng.random() < DEPENDENCY_LINE_SHARE:
            phrasing, dep = rng.choice(DEPENDENCY_LINES), rng.choice(callees)
            until = min(until, healthy_until(dep))
        text = phrasing.format(
            dep=dep, ms=rng.randint(2, 90), n=rng.randint(10, 400), few=rng.randint(1, 9), pct=rng.randint(11, 48)
        )
        scene.logs.append(LogRecord(rng.randrange(until), service, INFO, text, BACKGROUND, spare=2))


def _fit_bundle(scene: Scene, alert: str, alert_at: int, rng: random.Random) -> Bundle:
    """Assemble the bundle. While it is over CHAR_TARGET and above the line minimum, drop spare log lines, background
    first and newest first. Then check the hard limits."""
    styles = sample_styles(scene.topology.services, rng)
    clock = sample_clock(rng)
    logs = sorted(scene.logs, key=lambda log: log.t)
    while True:
        bundle = assemble_bundle(
            alert, alert_at, scene.end, scene.topology.map_lines(), scene.events, scene.metrics, logs, styles, clock
        )
        spare = max(log.spare for log in logs)
        if len(bundle.text) <= CHAR_TARGET or len(bundle.lines) <= LINE_RANGE[0] or spare == 0:
            break
        del logs[max(index for index, log in enumerate(logs) if log.spare == spare)]
    verify_bundle_size(bundle)
    return bundle


def build_incident(split: str, seed: int) -> Incident:
    """Build the item of ``seed`` with its records; raises ValueError when the seed is outside the split."""
    spec = _require_seeds(split, seed, 1)
    rng = random.Random(seed)
    family = FAMILIES[rng.choice(spec.faults)]
    hub = None
    if spec.shared_dependency:
        topology, root, hub = _sample_shared_dependency(rng, NAME_POOLS[spec.name_pool], family)
    else:
        topology = sample_topology(rng, NAME_POOLS[spec.name_pool], family.requires)
        root = family.choose_root(topology, rng)
    details = {"root": root, **family.details(topology, root, rng)}
    if hub is not None:
        details["dep"] = hub
    window = rng.randint(20, 40) * 60
    scene = Scene(topology, spec.name_pool, root, t0=rng.randint(window * 3 // 10, window // 2), end=window, hub=hub)
    mode = _draw_root_mode(rng)
    effect = _add_root_evidence(scene, family, details, mode, rng, silent_logs=spec.silent_root_logs)
    _propagate(scene, family, effect + rng.randint(2, 10), rng)
    reached = list(scene.victims)
    if hub is not None:
        reached = [
            name
            for name, victim in scene.victims.items()
            if scene.blamed(name) == hub and victim.hop <= SHARED_ALERT_MAX_HOP
        ]
    facing = [name for name in reached if topology.kinds[name] in (EDGE, API)]
    alerted = facing or reached
    (alert_victim,) = rng.choices(alerted, weights=[scene.victims[name].hop ** 2 for name in alerted])
    alert_at = scene.victims[alert_victim].onset + rng.randint(45, 120)
    _add_victim_symptoms(scene, family, details, alert_victim, mode, rng)
    if hub is not None:
        _add_hub_pressure(scene, effect, rng)
    red_herrings = []
    for tag, share, add in HERRINGS:
        size = scene.size()
        if rng.random() < share:
            add(scene, rng)
        if scene.size() > size:
            red_herrings.append(tag)
    if rng.random() < PRESSURE_SHARE:
        _add_victim_pressure(scene, rng)
    others = tuple(fault for fault in dict.fromkeys(spec.faults + task.TRAIN_FAULTS) if fault != family.fault)
    if rng.random() < LATE_FAULT_SHARE and _add_late_fault(scene, others, alert_at, rng):
        red_herrings.append(LATE_FAULT)
    calm = [name for name in scene.topology.of_kind(*LOGGING) if scene.is_calm(name)]
    for _ in range(rng.randint(2, 3)):
        if not calm or not others:
            break
        bystander = rng.choice(calm)
        noise_family = FAMILIES[rng.choice(others)]
        before, after = noise_family.faulted_metric(rng)
        scene.add_metric(MetricRecord(bystander, noise_family.metric_name, before, after, noise_family.metric_unit))
    _add_baseline_events(scene, rng)
    _add_victim_metrics(scene, alert_victim, rng)
    _add_steady_metrics(scene, rng)
    _add_background(
        scene,
        max(MIN_BACKGROUND_LINES, rng.randint(*TARGET_LINES) - scene.size()),
        rng,
        skip_root=spec.silent_root_logs,
    )
    bundle = _fit_bundle(scene, f"{alert_victim} {rng.choice(ALERT_SYMPTOMS)}", alert_at, rng)

    gold = [line.line_id for line in bundle.lines if line.record.gold]
    if not gold:
        raise ValueError(f"item {seed} of {split} has no gold evidence line")
    item = {
        "id": f"gp-{split}-{seed}",
        "split": split,
        "seed": seed,
        "generator_version": task.GENERATOR_VERSION,
        "fault_family": family.fault,
        "root_service": root,
        "answer": task.format_answer(root, family.fault),
        "gold_evidence": gold,
        "topology_hash": topology.digest(),
        "n_services": len(topology.services),
        "n_lines": len(bundle.lines),
        "red_herrings": red_herrings,
        "prompt": task.build_prompt(bundle.text),
    }
    return Incident(item, bundle, topology, scene.t0, alert_victim, alert_at, mode, hub)


def build_item(split: str, seed: int) -> dict:
    return build_incident(split, seed).item


def build_items(split: str, n: int, first_seed: int | None = None) -> list[dict]:
    """Items for seeds ``first_seed`` onward (the split's first seed by default); ValueError outside its range."""
    start = _require_split(split).first_seed if first_seed is None else first_seed
    _require_seeds(split, start, n)
    return [build_item(split, seed) for seed in range(start, start + n)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Write Grounded Pager items as JSONL.")
    parser.add_argument("--split", required=True, choices=tuple(task.SPLITS))
    parser.add_argument("--n", required=True, type=int, help="number of items")
    parser.add_argument("--item_seed", type=int, default=None, help="first item seed; default is the split's first")
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    items = build_items(args.split, args.n, args.item_seed)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as handle:
        for item in items:
            handle.write(json.dumps(item) + "\n")
    print(f"wrote {len(items)} {args.split} items to {args.out}")


if __name__ == "__main__":
    main()
