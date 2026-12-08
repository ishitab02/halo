"""Fault families: each class says where its root sits, how the root reports the fault (log lines, trigger events,
metric) and what its direct victims show. Also the family-neutral victim symptoms, with and without the failing
dependency's name. Every phrasing belongs to one name pool, so train and the other splits share no template."""

import random
from types import MappingProxyType
from typing import ClassVar, NamedTuple

from scripts.grounded_pager.topology import API, EXTERNAL, PROXY, QUEUE, RESOLVER, SERVICE, STORE, Topology


class Wording(NamedTuple):
    """Phrasings of one kind per name pool, so the splits of pool ``a`` and of pool ``b`` share no template."""

    a: tuple[str, ...]
    b: tuple[str, ...]

    def of(self, pool: str) -> tuple[str, ...]:
        phrasings = self._asdict()[pool]
        if not phrasings:
            raise ValueError(f"no phrasing for name pool {pool!r}; a held-out family is worded for pool b only")
        return phrasings


VICTIM_ERRORS = Wording(
    a=(
        "upstream {dep} timed out after {ms}ms",
        "deadline exceeded calling {dep} ({ms}ms)",
        "circuit breaker OPEN for {dep} after {k} consecutive failures",
        "call to {dep} aborted: no response in {ms}ms",
    ),
    b=(
        "request to {dep} failed: 503 Service Unavailable",
        "5xx from {dep}: giving up after {k} attempts",
        "{dep} unavailable, returning 500 to client",
        "{dep} did not answer within {ms}ms, failing the request",
    ),
)
VICTIM_WARNINGS = Wording(
    a=(
        "retrying {dep} (attempt {k}/5) after timeout",
        "circuit breaker HALF_OPEN for {dep}, probing",
        "latency to {dep} rising: last call {ms}ms",
    ),
    b=(
        "slow response from {dep}: {ms}ms",
        "request to {dep} queued behind {k} others",
        "backing off {dep}: {k} failed calls in a row",
    ),
)
UNNAMED_VICTIM_ERRORS = Wording(
    a=(
        "request failed with status 502 after {ms}ms",
        "handler aborted, dependency call did not complete in {ms}ms",
        "503 returned to caller after {k} attempts",
    ),
    b=(
        "returning 500 to client: dependency call failed",
        "{k} requests failed in last 10s, shedding load",
        "outbound call gave up after {ms}ms, responding 504",
    ),
)
UNNAMED_VICTIM_WARNINGS = Wording(
    a=(
        "worker pool busy: {k} requests waiting on a dependency",
        "retry budget at {k}/5 for outbound calls",
    ),
    b=(
        "p99 latency {ms}ms over budget",
        "{k} in-flight requests older than {ms}ms",
    ),
)
PRESSURE_SYMPTOMS = Wording(
    a=(
        "connection pool to {dep} exhausted: {n} of {n} in use, {w} waiting",
        "memory at {pct}% of limit: {w} responses buffered for calls to {dep}",
        "retry storm: {w} retries/s to {dep}, backing off",
    ),
    b=(
        "worker threads exhausted ({n}/{n} busy) waiting on {dep}",
        "request queue at limit, {w} waiting on {dep}; shedding load",
        "heap {pct}% used, {w} pending calls to {dep} held in memory",
    ),
)
PRESSURE_METRICS = (("pool_utilization", "%", 35, 70, 100, 100), ("memory_used", "%", 40, 60, 88, 96))
COLLATERAL_WARNINGS = Wording(
    a=(
        "calls to {other} queued: worker pool saturated",
        "serving cached {other} response, worker pool saturated",
    ),
    b=(
        "optional call to {other} skipped while degraded",
        "{other} lookups deferred, request workers all busy",
    ),
)


HUB_PRESSURE = Wording(
    a=(
        "max connections reached ({n}/{n}), refusing new clients",
        "{w} clients queued for a connection slot, oldest waiting {ms}ms",
        "connection slots exhausted: {n} in use, new sessions rejected",
    ),
    b=(
        "too many clients already: {n} of {n} slots taken",
        "backend saturated, {w} sessions waiting longer than {ms}ms",
        "rejecting connection attempt: all {n} slots busy",
    ),
)
HUB_HEAVY_CLIENT = Wording(
    a=(
        "client {root} holds {k} of {n} connections",
        "{k} of the last {n} sessions were opened by {root}",
    ),
    b=(
        "top client by open sessions: {root} ({k} of {n})",
        "{root} opened {k} sessions in the last minute, limit {n}",
    ),
)


def _address(rng: random.Random) -> str:
    return f"10.{rng.randint(0, 250)}.{rng.randint(0, 250)}.{rng.randint(2, 250)}"


class FaultFamily:
    """One fault family. A phrasing is a ``str.format`` template over ``root`` and the keys of ``details``."""

    fault: ClassVar[str]
    requires: ClassVar[frozenset[str]] = frozenset()
    root_kinds: ClassVar[tuple[str, ...]]
    diagnostics: ClassVar[Wording]
    victim_symptoms: ClassVar[Wording]
    metric_name: ClassVar[str]
    metric_unit: ClassVar[str]
    steady_range: ClassVar[tuple[int, int]]

    def root_candidates(self, topology: Topology) -> list[str]:
        return [name for name in topology.of_kind(*self.root_kinds) if topology.callers(name)]

    def choose_root(self, topology: Topology, rng: random.Random) -> str:
        """Draw the kind first, then the service, so a root is not mostly of the most numerous kind."""
        candidates = self.root_candidates(topology)
        if not candidates:
            raise ValueError(
                f"topology holds no root candidate for {self.fault}; sample it with requires={self.requires}"
            )
        kind = rng.choice(sorted({topology.kinds[name] for name in candidates}))
        return rng.choice([name for name in candidates if topology.kinds[name] == kind])

    def first_victims(self, topology: Topology, root: str) -> list[tuple[str, str]]:
        """The services hit first, each with the dependency it sees failing."""
        return [(caller, root) for caller in topology.callers(root)]

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        raise NotImplementedError

    def victim_details(self, topology: Topology, victim: str, rng: random.Random) -> dict[str, object]:
        """The keys of ``details`` one direct victim sees differently."""
        return {}

    def trigger_events(self, pool: str, rng: random.Random) -> list[tuple[int, str]]:
        """The root's own events as (seconds after the fault starts, phrasing in ``pool``'s wording)."""
        return []

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        """The before and after values of the root's diagnostic metric."""
        raise NotImplementedError

    def steady_metric(self, rng: random.Random) -> tuple[str, str]:
        """The same metric on a healthy service: two values a few units apart."""
        before = rng.randint(*self.steady_range)
        return str(before), str(max(0, before + rng.randint(-2, 2)))


class ConnPoolExhaustion(FaultFamily):
    fault = "conn_pool_exhaustion"
    root_kinds = (API, SERVICE, PROXY)
    diagnostics = Wording(
        a=(
            "timeout acquiring connection from pool (active={n}/{n}, waiters={w})",
            "pool checkout timed out after {ms}ms, no idle connection to {dep} (size={n})",
            "pool saturated ({n}/{n} active), rejecting new checkout for {dep}",
            "no free connection for {dep}: {n}/{n} checked out, oldest waiter {ms}ms",
        ),
        b=(
            "connection pool exhausted: {n} of {n} in use, {w} requests queued for {dep}",
            "could not obtain connection within {ms}ms: all {n} pooled connections busy",
            "connection wait queue for {dep} at {w}, pool size {n} fully leased",
            "acquire timeout ({ms}ms): 0 idle of {n} connections, {w} callers blocked",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "503 from {root}: no connection available",
            "timed out waiting on {root} ({ms}ms), pool busy upstream",
            "{root} answered 503 after {ms}ms: connection wait timeout",
        ),
        b=(
            "{root} rejected request: connection wait queue over limit",
            "query via {root} failed: could not get a connection",
            "request to {root} failed: connection limit reached",
        ),
    )
    metric_name = "pool_utilization"
    metric_unit = "%"
    steady_range = (10, 45)

    def root_candidates(self, topology: Topology) -> list[str]:
        pooled = topology.of_kind(STORE, PROXY)
        return [
            name
            for name in super().root_candidates(topology)
            if any(callee in pooled for callee in topology.callees(name))
        ]

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        pooled = topology.of_kind(STORE, PROXY)
        return {
            "n": rng.choice((10, 20, 32, 40, 50, 64, 100)),
            "w": rng.randint(12, 90),
            "ms": rng.choice((3000, 5000, 10000, 30000)),
            "dep": rng.choice([callee for callee in topology.callees(root) if callee in pooled]),
        }

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(35, 70)), "100"


class BadDeploy(FaultFamily):
    fault = "bad_deploy"
    root_kinds = (API, SERVICE)
    diagnostics = Wording(
        a=(
            "unhandled {exc} in {handler} (build {new})",
            "{exc}: request handler {handler} failed after rollout of {new}",
            "handler {handler} raised {exc}; no occurrences before {new}",
            "regression in {new}: {handler} throws {exc} on every call",
        ),
        b=(
            "panic: {exc} at {handler}, first seen in release {new}",
            "new exception class {exc} since {new}: {handler} aborted",
            "{handler} failing with {exc}, error absent in {old}",
            "error rate jumped after upgrade to {new}: {exc} in {handler}",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "500 Internal Server Error from {root}",
            "unexpected 5xx from {root} since its last rollout",
            "{root} responded 500 to every request since its release",
        ),
        b=(
            "{root} returned 500: unhandled exception",
            "bad response from {root}: status 500, body truncated",
            "internal error from {root} (500), response not parseable",
        ),
    )
    rollouts = Wording(
        a=("deploy {root} {old} -> {new} rolled out, {pods}/{pods} pods updated",),
        b=("release {new} of {root} live on {pods}/{pods} pods, replacing {old}",),
    )
    metric_name = "handler_errors"
    metric_unit = "/min"
    steady_range = (0, 3)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        major, minor, patch = rng.randint(1, 6), rng.randint(0, 30), rng.randint(0, 40)
        return {
            "old": f"v{major}.{minor}.{patch}",
            "new": f"v{major}.{minor}.{patch + 1}",
            "pods": rng.randint(2, 6),
            "exc": rng.choice(
                (
                    "NullPointerException",
                    "KeyError: 'tenant_id'",
                    "TypeError: undefined is not a function",
                    "IndexOutOfBoundsException",
                    "nil pointer dereference",
                    "AttributeError: 'NoneType' object has no attribute 'id'",
                )
            ),
            "handler": rng.choice(
                (
                    "POST /v1/quote",
                    "handleCheckout",
                    "OrderMapper.toDto",
                    "serialize_invoice",
                    "GET /v2/items/:id",
                    "RefundJob.perform",
                )
            ),
        }

    def trigger_events(self, pool: str, rng: random.Random) -> list[tuple[int, str]]:
        return [(0, rng.choice(self.rollouts.of(pool)))]

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(0, 3)), str(rng.randint(120, 900))


class DnsFailure(FaultFamily):
    fault = "dns_failure"
    requires = frozenset({RESOLVER})
    root_kinds = (RESOLVER,)
    diagnostics = Wording(
        a=(
            "SERVFAIL resolving {host}. A: upstream {upstream}:53 unreachable",
            "forward plugin: no healthy upstreams, returning SERVFAIL for {host}.",
            "resolver upstream {upstream} did not answer within 2s, query {host}. dropped",
            "{n} lookups answered SERVFAIL: forwarder {upstream} timing out",
        ),
        b=(
            "upstream timeout: read udp {upstream}:53: i/o timeout ({host}.)",
            "{n} queries failed in last 10s: rcode=SERVFAIL upstream={upstream}",
            "cannot reach forwarder {upstream}:53, cached answer for {host}. expired",
            "resolution of {host}. failed: all upstreams ({upstream}) marked down",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "lookup {host}: no such host",
            "dial tcp: lookup {host} on {listen}:53: server misbehaving",
            "DNS resolution failed for {host}: SERVFAIL",
        ),
        b=(
            "Temporary failure in name resolution: {host}",
            "getaddrinfo EAI_AGAIN {host}",
            "could not resolve {host}: resolver returned SERVFAIL",
        ),
    )
    metric_name = "dns_servfail"
    metric_unit = "/s"
    steady_range = (0, 1)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        client = rng.choice(topology.callers(root))
        targets = [callee for callee in topology.callees(client) if callee != root] or [client]
        return {
            "host": f"{rng.choice(targets)}.svc.cluster.local",
            "upstream": _address(rng),
            "listen": _address(rng),
            "n": rng.randint(40, 900),
        }

    def victim_details(self, topology: Topology, victim: str, rng: random.Random) -> dict[str, object]:
        """A client fails to resolve one of its own dependencies."""
        targets = [callee for callee in topology.callees(victim) if topology.kinds[callee] != RESOLVER]
        return {"host": f"{rng.choice(targets)}.svc.cluster.local"} if targets else {}

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return "0", str(rng.randint(40, 400))


class CertExpiry(FaultFamily):
    fault = "cert_expiry"
    root_kinds = (API, SERVICE, PROXY)
    diagnostics = Wording(
        a=(
            "http: TLS handshake error from {peer}:{port}: remote error: tls: expired certificate",
            "serving certificate {root}_tls is past notAfter, handshakes failing",
            "tls: {n} handshake failures in 30s, peer alert=certificate_expired",
            "certificate serial {serial} expired, {n} clients dropped during handshake",
        ),
        b=(
            "TLS handshake failed: client rejected server certificate (serial {serial})",
            "ssl: alert certificate_expired received from peer {peer}",
            "handshake aborted by {peer}: server certificate no longer valid (serial {serial})",
            "{n} TLS sessions refused: leaf certificate {root}_tls expired",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "x509: certificate has expired or is not yet valid: {root}",
            "tls: failed to verify certificate for {root}.internal",
            "handshake with {root} failed: certificate expired",
        ),
        b=(
            "SSL: CERTIFICATE_VERIFY_FAILED calling {root}",
            "remote certificate rejected: expired ({root})",
            "TLS error from {root}: certificate validity period ended",
        ),
    )
    expiries = Wording(
        a=("cert_manager: certificate {root}_tls reached notAfter, no renewal issued",),
        b=("cert_manager: {root}_tls expired, renewal order not completed",),
    )
    metric_name = "tls_handshake_failures"
    metric_unit = "/min"
    steady_range = (0, 2)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        return {
            "peer": _address(rng),
            "port": rng.randint(32768, 60999),
            "serial": f"{rng.randrange(16**8):08x}",
            "n": rng.randint(30, 400),
        }

    def trigger_events(self, pool: str, rng: random.Random) -> list[tuple[int, str]]:
        return [(0, rng.choice(self.expiries.of(pool)))]

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(0, 2)), str(rng.randint(90, 600))


class DiskFull(FaultFamily):
    fault = "disk_full"
    root_kinds = (STORE, SERVICE)
    diagnostics = Wording(
        a=(
            "write {path} failed: No space left on device",
            "could not extend file {path}: No space left on device",
            "wal append failed on {vol} (errno 28, device out of space)",
            "fsync {path} failed: no free space on {vol}",
        ),
        b=(
            "ENOSPC: no space left on device, write '{path}'",
            "volume {vol} at 100%: flush aborted, 0 bytes free",
            "cannot create {path}: filesystem {vol} has no free blocks",
            "checkpoint aborted: {vol} full, write of {path} incomplete",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "write to {root} failed: 500 storage error",
            "insert via {root} failed, retry {k}/5",
            "save through {root} failed with 500",
        ),
        b=(
            "{root} returned error: could not persist record",
            "5xx from {root} on write path",
            "write request to {root} errored, record not stored",
        ),
    )
    metric_name = "disk_used"
    metric_unit = "%"
    steady_range = (30, 70)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        vol = rng.choice(("/var/lib/data", "/data", "/mnt/wal", "/var/spool"))
        leaf = rng.choice(("segment-000{}.log", "base/1663{}/2619", "spool/batch-{}.tmp", "appendonly-{}.aof"))
        return {"vol": vol, "path": f"{vol}/{leaf.format(rng.randint(1, 9))}"}

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(84, 96)), "100"


class MemoryLeakOom(FaultFamily):
    fault = "memory_leak_oom"
    root_kinds = (API, SERVICE)
    diagnostics = Wording(
        a=(
            "heap in use {pct}% of limit after a complete GC, {mb}MB not reclaimed",
            "GC overhead: {pct}% of time in collection, old generation keeps growing",
            "rss grew {grown}MB in 10m with flat traffic; cache entries never evicted",
            "heap {mb}MB of {lim}MB and climbing, full GC freed under 1%",
        ),
        b=(
            "memory usage {mb}MB approaching container limit {lim}MB",
            "allocation failure: cannot reserve {kb}KB, rss {mb}MB near cgroup limit",
            "resident memory up {grown}MB since start, now {pct}% of the {lim}MB limit",
            "out of memory soon: {mb}MB live after GC, limit {lim}MB",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "connection reset by peer talking to {root}",
            "upstream {root} closed connection mid-response",
            "{root} dropped the connection before replying",
        ),
        b=(
            "502 Bad Gateway from {root}",
            "EOF reading response from {root}",
            "no response from {root}: socket closed by remote",
        ),
    )
    kills = Wording(
        a=("{root}: container killed, reason OOMKilled, exit 137, memory limit {lim}Mi",),
        b=("{root}: pod terminated by the kernel OOM killer (limit {lim}Mi, exit 137)",),
    )
    restarts = Wording(
        a=("{root}: container restarted, restart count {restarts}",),
        b=("{root}: new container started after the kill, restarts={restarts}",),
    )
    metric_name = "memory_used"
    metric_unit = "%"
    steady_range = (30, 65)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        lim = rng.choice((512, 1024, 2048, 4096))
        return {
            "lim": lim,
            "mb": lim - rng.randint(8, 40),
            "grown": lim // rng.randint(2, 4),
            "pct": rng.randint(91, 98),
            "kb": rng.choice((256, 512, 2048)),
            "restarts": rng.randint(1, 4),
        }

    def trigger_events(self, pool: str, rng: random.Random) -> list[tuple[int, str]]:
        killed = rng.randint(30, 90)
        return [
            (killed, rng.choice(self.kills.of(pool))),
            (killed + rng.randint(8, 25), rng.choice(self.restarts.of(pool))),
        ]

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(48, 70)), str(rng.randint(97, 99))


class ConfigError(FaultFamily):
    fault = "config_error"
    root_kinds = (API, SERVICE, PROXY)
    diagnostics = Wording(
        a=(
            "startup failed: invalid value for field {field}: {bad}",
            "refusing to start: cannot parse {field} from rev {rev}",
            "exiting (code 78): invalid config, {field} rejected",
            "config rev {rev} rejected at boot: {field} has unusable value {bad}",
        ),
        b=(
            "config validation error: {field}={bad} is not a valid setting",
            "fatal: bad configuration rev {rev}, field {field} out of range",
            "cannot load settings rev {rev}: {field} ({bad}) failed validation, process stopping",
            "boot aborted, unparseable {field} in rev {rev}",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "connect to {root}: connection refused",
            "no healthy upstream for {root}",
            "{root} not accepting connections",
        ),
        b=(
            "dial tcp {listen}:8080: connect: connection refused ({root})",
            "ECONNREFUSED {root}:8080",
            "connection to {root} refused, 0 endpoints ready",
        ),
    )
    changes = Wording(
        a=("config change {root}: {field} set to {bad} (rev {was} -> {rev})",),
        b=("config rev {rev} applied to {root} (was {was}): {field} = {bad}",),
    )
    crash_loops = Wording(
        a=("{root}: pod in CrashLoopBackOff, restarting failed container",),
        b=("{root}: back-off restarting container, last exit non-zero",),
    )
    metric_name = "ready_replicas"
    metric_unit = "pods"
    steady_range = (3, 6)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        rev = rng.randint(12, 480)
        return {
            "field": rng.choice(
                (
                    "db.pool_size",
                    "cache.ttl_seconds",
                    "upstream.timeout_ms",
                    "listen.port",
                    "tls.min_version",
                    "retry.backoff",
                    "feature.flags_url",
                )
            ),
            "bad": rng.choice(("-1", "10O0", "tru", "none", "0x", "1e999")),
            "was": rev - 1,
            "rev": rev,
            "listen": _address(rng),
        }

    def trigger_events(self, pool: str, rng: random.Random) -> list[tuple[int, str]]:
        events = [(0, rng.choice(self.changes.of(pool)))]
        if rng.random() < 0.5:
            events.append((rng.randint(40, 120), rng.choice(self.crash_loops.of(pool))))
        return events

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(3, 6)), "0"

    def steady_metric(self, rng: random.Random) -> tuple[str, str]:
        ready = str(rng.randint(*self.steady_range))
        return ready, ready


class UpstreamRateLimit(FaultFamily):
    fault = "upstream_rate_limit"
    requires = frozenset({EXTERNAL})
    root_kinds = (EXTERNAL,)
    diagnostics = Wording(
        a=(
            "429 Too Many Requests, retry-after={s}s (account quota window exhausted)",
            "HTTP 429 returned to caller: limit of {quota} req/min reached",
            "quota bucket empty for key {key}; responding 429 until reset in {s}s",
            "rate limit hit for key {key}: {n} calls rejected this window",
        ),
        b=(
            "request rejected: quota exceeded for key {key}, retry-after: {s}",
            "throttling: {n} requests over quota in last 60s, retry-after={s}",
            "over limit: {quota} req/min allowance used up, 429 for {s}s more",
            "key {key} throttled, {n} requests refused since quota ran out",
        ),
    )
    victim_symptoms = Wording(
        a=(
            "HTTP 429 from {root}, retry in {s}s",
            "retries exhausted calling {root}: last status 429",
            "{root} says rate limited, waiting {s}s",
        ),
        b=(
            "{root} throttled request, backing off (attempt {k})",
            "429 Too Many Requests from {root}; request deferred",
            "quota error from {root} (429), call dropped",
        ),
    )
    metric_name = "quota_used"
    metric_unit = "%"
    steady_range = (5, 40)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        return {
            "s": rng.choice((15, 30, 60, 120)),
            "key": f"acct_{rng.randrange(16**4):04x}",
            "quota": rng.choice((100, 300, 600, 1000)),
            "n": rng.randint(40, 700),
        }

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(40, 75)), "100"


class ClockSkew(FaultFamily):
    fault = "clock_skew"
    root_kinds = (API, SERVICE)
    diagnostics = Wording(
        a=(),
        b=(
            "system clock offset {off}s from NTP peer {ntp}, step refused",
            "chronyd: clock drift {off}s exceeds tolerance, source {ntp} unreachable",
            "issued token iat is {off}s ahead of peer time: token used before issued (iat in the future)",
            "peer rejected our token: iat in the future by {off}s",
            "time jumped: local clock {off}s ahead of cluster time, lease renewals rejected",
        ),
    )
    victim_symptoms = Wording(
        a=(),
        b=(
            "401 Unauthorized from {root}: token not yet valid",
            "auth failed calling {root}: 401 (iat check)",
            "{root} token rejected: issued in the future",
            "401 from {root}, refreshing credentials (attempt {k})",
        ),
    )
    metric_name = "ntp_offset"
    metric_unit = "s"
    steady_range = (0, 1)

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        return {"off": rng.randint(95, 900), "ntp": _address(rng)}

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return "0", str(rng.randint(95, 900))


class QueueConsumerStall(FaultFamily):
    fault = "queue_consumer_stall"
    requires = frozenset({QUEUE})
    root_kinds = (SERVICE,)
    diagnostics = Wording(
        a=(),
        b=(
            "consumer group {group} stuck: no offsets committed for {s}s on {topic}",
            "rebalance in progress for group {group} (generation {gen}), partitions revoked again",
            "poll timeout exceeded ({ms}ms): member left group {group}, processing stalled",
            "handler blocked on partition {topic}-{part} for {s}s, 0 records acked",
            "consumer heartbeat expired; rejoining group {group}, lag on {topic} growing",
        ),
    )
    victim_symptoms = Wording(
        a=(),
        b=(
            "enqueue to {topic} timed out after {ms}ms",
            "backpressure from {queue}: buffer for {topic} at limit, blocking producers",
            "publish to {queue} rejected: {topic} over quota",
            "send buffer exhausted for {topic}, parking message for retry",
        ),
    )
    metric_name = "consumer_lag"
    metric_unit = "msgs"
    steady_range = (0, 50)

    def root_candidates(self, topology: Topology) -> list[str]:
        return [topology.consumer] if topology.consumer else []

    def first_victims(self, topology: Topology, root: str) -> list[tuple[str, str]]:
        (queue,) = topology.of_kind(QUEUE)
        return [(producer, queue) for producer in topology.callers(queue) if producer != root]

    def details(self, topology: Topology, root: str, rng: random.Random) -> dict[str, object]:
        (queue,) = topology.of_kind(QUEUE)
        return {
            "queue": queue,
            "group": f"{root}_group",
            "topic": rng.choice(("events.main", "outbox.v2", "jobs.default", "stream.changes", "ingest.raw")),
            "part": rng.randint(0, 11),
            "s": rng.randint(90, 600),
            "ms": rng.choice((30000, 60000, 300000)),
            "gen": rng.randint(40, 400),
        }

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(20, 400)), str(rng.randint(20000, 90000))


FAMILIES = MappingProxyType({family.fault: family() for family in FaultFamily.__subclasses__()})
