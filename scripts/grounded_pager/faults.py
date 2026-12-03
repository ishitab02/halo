"""Fault families: each class says where its root sits, how the root reports the fault (log lines, trigger events,
metric) and what its direct victims show. Also the family-neutral victim symptoms, with and without the failing
dependency's name."""

import random
from types import MappingProxyType
from typing import ClassVar

from scripts.grounded_pager.topology import API, EXTERNAL, PROXY, QUEUE, RESOLVER, SERVICE, STORE, Topology

VICTIM_ERRORS = (
    "upstream {dep} timed out after {ms}ms",
    "request to {dep} failed: 503 Service Unavailable",
    "deadline exceeded calling {dep} ({ms}ms)",
    "5xx from {dep}: giving up after {k} attempts",
    "circuit breaker OPEN for {dep} after {k} consecutive failures",
    "{dep} unavailable, returning 500 to client",
)
VICTIM_WARNINGS = (
    "retrying {dep} (attempt {k}/5) after timeout",
    "slow response from {dep}: {ms}ms",
    "circuit breaker HALF_OPEN for {dep}, probing",
    "request to {dep} queued behind {k} others",
)
UNNAMED_VICTIM_ERRORS = (
    "request failed with status 502 after {ms}ms",
    "returning 500 to client: dependency call failed",
    "handler aborted, dependency call did not complete in {ms}ms",
    "{k} requests failed in last 10s, shedding load",
    "503 returned to caller after {k} attempts",
)
UNNAMED_VICTIM_WARNINGS = (
    "worker pool busy: {k} requests waiting on a dependency",
    "p99 latency {ms}ms over budget",
    "retry budget at {k}/5 for outbound calls",
)
COLLATERAL_WARNINGS = (
    "calls to {other} queued: worker pool saturated",
    "optional call to {other} skipped while degraded",
    "serving cached {other} response, worker pool saturated",
)


def _address(rng: random.Random) -> str:
    return f"10.{rng.randint(0, 250)}.{rng.randint(0, 250)}.{rng.randint(2, 250)}"


class FaultFamily:
    """One fault family. A phrasing is a ``str.format`` template over ``root`` and the keys of ``details``."""

    fault: ClassVar[str]
    requires: ClassVar[frozenset[str]] = frozenset()
    root_kinds: ClassVar[tuple[str, ...]]
    diagnostics: ClassVar[tuple[str, ...]]
    victim_symptoms: ClassVar[tuple[str, ...]]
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

    def trigger_events(self, rng: random.Random) -> list[tuple[int, str]]:
        """The root's own events as (seconds after the fault starts, phrasing)."""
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
    diagnostics = (
        "timeout acquiring connection from pool (active={n}/{n}, waiters={w})",
        "connection pool exhausted: {n} of {n} in use, {w} requests queued for {dep}",
        "pool checkout timed out after {ms}ms, no idle connection to {dep} (size={n})",
        "could not obtain connection within {ms}ms: all {n} pooled connections busy",
        "pool saturated ({n}/{n} active), rejecting new checkout for {dep}",
    )
    victim_symptoms = (
        "503 from {root}: no connection available",
        "{root} rejected request: connection wait queue over limit",
        "timed out waiting on {root} ({ms}ms), pool busy upstream",
        "query via {root} failed: could not get a connection",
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
    diagnostics = (
        "unhandled {exc} in {handler} (build {new})",
        "panic: {exc} at {handler}, first seen in release {new}",
        "{exc}: request handler {handler} failed after rollout of {new}",
        "new exception class {exc} since {new}: {handler} aborted",
        "handler {handler} raised {exc}; no occurrences before {new}",
    )
    victim_symptoms = (
        "500 Internal Server Error from {root}",
        "{root} returned 500: unhandled exception",
        "unexpected 5xx from {root} since its last rollout",
        "bad response from {root}: status 500, body truncated",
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

    def trigger_events(self, rng: random.Random) -> list[tuple[int, str]]:
        return [(0, "deploy {root} {old} -> {new} rolled out, {pods}/{pods} pods updated")]

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(0, 3)), str(rng.randint(120, 900))


class DnsFailure(FaultFamily):
    fault = "dns_failure"
    requires = frozenset({RESOLVER})
    root_kinds = (RESOLVER,)
    diagnostics = (
        "SERVFAIL resolving {host}. A: upstream {upstream}:53 unreachable",
        "upstream timeout: read udp {upstream}:53: i/o timeout ({host}.)",
        "forward plugin: no healthy upstreams, returning SERVFAIL for {host}.",
        "{n} queries failed in last 10s: rcode=SERVFAIL upstream={upstream}",
        "resolver upstream {upstream} did not answer within 2s, query {host}. dropped",
    )
    victim_symptoms = (
        "lookup {host}: no such host",
        "Temporary failure in name resolution: {host}",
        "dial tcp: lookup {host} on {listen}:53: server misbehaving",
        "getaddrinfo EAI_AGAIN {host}",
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
    diagnostics = (
        "http: TLS handshake error from {peer}:{port}: remote error: tls: expired certificate",
        "TLS handshake failed: client rejected server certificate (serial {serial})",
        "serving certificate {root}_tls is past notAfter, handshakes failing",
        "ssl: alert certificate_expired received from peer {peer}",
        "tls: {n} handshake failures in 30s, peer alert=certificate_expired",
    )
    victim_symptoms = (
        "x509: certificate has expired or is not yet valid: {root}",
        "SSL: CERTIFICATE_VERIFY_FAILED calling {root}",
        "tls: failed to verify certificate for {root}.internal",
        "remote certificate rejected: expired ({root})",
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

    def trigger_events(self, rng: random.Random) -> list[tuple[int, str]]:
        return [(0, "cert_manager: certificate {root}_tls reached notAfter, no renewal issued")]

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(0, 2)), str(rng.randint(90, 600))


class DiskFull(FaultFamily):
    fault = "disk_full"
    root_kinds = (STORE, SERVICE)
    diagnostics = (
        "write {path} failed: No space left on device",
        "ENOSPC: no space left on device, write '{path}'",
        "could not extend file {path}: No space left on device",
        "volume {vol} at 100%: flush aborted, 0 bytes free",
        "wal append failed on {vol} (errno 28, device out of space)",
    )
    victim_symptoms = (
        "write to {root} failed: 500 storage error",
        "{root} returned error: could not persist record",
        "insert via {root} failed, retry {k}/5",
        "5xx from {root} on write path",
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
    diagnostics = (
        "heap in use {pct}% of limit after a complete GC, {mb}MB not reclaimed",
        "memory usage {mb}MB approaching container limit {lim}MB",
        "GC overhead: {pct}% of time in collection, old generation keeps growing",
        "allocation failure: cannot reserve {kb}KB, rss {mb}MB near cgroup limit",
        "rss grew {grown}MB in 10m with flat traffic; cache entries never evicted",
    )
    victim_symptoms = (
        "connection reset by peer talking to {root}",
        "502 Bad Gateway from {root}",
        "upstream {root} closed connection mid-response",
        "EOF reading response from {root}",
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

    def trigger_events(self, rng: random.Random) -> list[tuple[int, str]]:
        killed = rng.randint(30, 90)
        return [
            (killed, "{root}: container killed, reason OOMKilled, exit 137, memory limit {lim}Mi"),
            (killed + rng.randint(8, 25), "{root}: container restarted, restart count {restarts}"),
        ]

    def faulted_metric(self, rng: random.Random) -> tuple[str, str]:
        return str(rng.randint(48, 70)), str(rng.randint(97, 99))


class ConfigError(FaultFamily):
    fault = "config_error"
    root_kinds = (API, SERVICE, PROXY)
    diagnostics = (
        "startup failed: invalid value for field {field}: {bad}",
        "config validation error: {field}={bad} is not a valid setting",
        "refusing to start: cannot parse {field} from rev {rev}",
        "fatal: bad configuration rev {rev}, field {field} out of range",
        "exiting (code 78): invalid config, {field} rejected",
    )
    victim_symptoms = (
        "connect to {root}: connection refused",
        "dial tcp {listen}:8080: connect: connection refused ({root})",
        "no healthy upstream for {root}",
        "ECONNREFUSED {root}:8080",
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

    def trigger_events(self, rng: random.Random) -> list[tuple[int, str]]:
        events = [(0, "config change {root}: {field} set to {bad} (rev {was} -> {rev})")]
        if rng.random() < 0.5:
            events.append((rng.randint(40, 120), "{root}: pod in CrashLoopBackOff, restarting failed container"))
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
    diagnostics = (
        "429 Too Many Requests, retry-after={s}s (account quota window exhausted)",
        "request rejected: quota exceeded for key {key}, retry-after: {s}",
        "HTTP 429 returned to caller: limit of {quota} req/min reached",
        "throttling: {n} requests over quota in last 60s, retry-after={s}",
        "quota bucket empty for key {key}; responding 429 until reset in {s}s",
    )
    victim_symptoms = (
        "HTTP 429 from {root}, retry in {s}s",
        "{root} throttled request, backing off (attempt {k})",
        "retries exhausted calling {root}: last status 429",
        "429 Too Many Requests from {root}; request deferred",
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
    diagnostics = (
        "system clock offset {off}s from NTP peer {ntp}, step refused",
        "chronyd: clock drift {off}s exceeds tolerance, source {ntp} unreachable",
        "issued token iat is {off}s ahead of peer time: token used before issued (iat in the future)",
        "peer rejected our token: iat in the future by {off}s",
        "time jumped: local clock {off}s ahead of cluster time, lease renewals rejected",
    )
    victim_symptoms = (
        "401 Unauthorized from {root}: token not yet valid",
        "auth failed calling {root}: 401 (iat check)",
        "{root} token rejected: issued in the future",
        "401 from {root}, refreshing credentials (attempt {k})",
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
    diagnostics = (
        "consumer group {group} stuck: no offsets committed for {s}s on {topic}",
        "rebalance in progress for group {group} (generation {gen}), partitions revoked again",
        "poll timeout exceeded ({ms}ms): member left group {group}, processing stalled",
        "handler blocked on partition {topic}-{part} for {s}s, 0 records acked",
        "consumer heartbeat expired; rejoining group {group}, lag on {topic} growing",
    )
    victim_symptoms = (
        "enqueue to {topic} timed out after {ms}ms",
        "backpressure from {queue}: buffer for {topic} at limit, blocking producers",
        "publish to {queue} rejected: {topic} over quota",
        "send buffer exhausted for {topic}, parking message for retry",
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
