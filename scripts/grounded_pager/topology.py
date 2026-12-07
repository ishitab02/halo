"""Service topology of one incident: the two disjoint service-name pools, the component kinds, and the seeded
sampler of a dependency graph that holds whatever component a fault family requires."""

import hashlib
import random
from dataclasses import dataclass

EDGE = "edge"
API = "api"
SERVICE = "service"
PROXY = "proxy"
STORE = "store"
EXTERNAL = "external"
RESOLVER = "resolver"
QUEUE = "queue"

SIZE_RANGE = (22, 26)
FRONTED_EDGE_SHARE = 0.8
API_FANOUT_SHARE = 0.5
RESOLVER_NAMES = ("coredns", "kube_dns", "node_local_dns", "unbound_resolver")
QUEUE_NAMES = ("kafka", "rabbitmq", "nats_stream", "pulsar_broker")


@dataclass(frozen=True)
class NamePool:
    """The names one group of splits draws from; every domain yields an API, two services and three stores."""

    edge: tuple[str, ...]
    domains: tuple[str, ...]
    external: tuple[str, ...]

    def names(self) -> tuple[str, ...]:
        derived = tuple(
            name
            for domain in self.domains
            for name in (
                f"{domain}_api",
                f"{domain}_svc",
                f"{domain}_worker",
                f"pg_{domain}",
                f"pg_{domain}_proxy",
                f"redis_{domain}",
            )
        )
        return self.edge + derived + self.external


NAME_POOLS = {
    "a": NamePool(
        edge=(
            "web_frontend",
            "mobile_bff",
            "edge_gateway",
            "storefront_web",
            "partner_portal",
            "admin_console",
            "public_ingress",
            "api_gateway",
            "shop_web",
            "graphql_edge",
        ),
        domains=(
            "checkout",
            "ledger",
            "orders",
            "billing",
            "catalog",
            "inventory",
            "shipping",
            "search",
            "profile",
            "notify",
            "pricing",
            "cart",
            "invoice",
            "refund",
            "loyalty",
            "session",
            "payments",
            "fulfil",
            "promo",
            "account",
            "rewards",
            "escrow",
            "webhook",
            "payouts",
            "settlement",
            "clearing",
        ),
        external=(
            "stripe_gateway",
            "twilio_sms",
            "sendgrid_mail",
            "maps_provider",
            "fraud_vendor",
            "tax_provider",
            "fx_feed",
            "oauth_idp",
            "carrier_ext",
            "push_provider",
        ),
    ),
    "b": NamePool(
        edge=(
            "site_frontend",
            "app_bff",
            "edge_router",
            "traveler_web",
            "vendor_portal",
            "ops_console",
            "public_lb",
            "gateway_proxy",
            "wallet_web",
            "rest_edge",
        ),
        domains=(
            "booking",
            "payroll",
            "claims",
            "fleet",
            "tickets",
            "wallet",
            "media",
            "feed",
            "geo",
            "roster",
            "trips",
            "quotes",
            "audit",
            "consent",
            "tenant",
            "metering",
            "dispatch",
            "returns",
            "coupons",
            "onboarding",
            "customs",
            "freight",
            "permits",
            "tolls",
            "charter",
            "voyage",
        ),
        external=(
            "adyen_gateway",
            "vonage_sms",
            "mailgun_mail",
            "geocode_provider",
            "kyc_vendor",
            "vat_provider",
            "tariff_feed",
            "saml_idp",
            "courier_ext",
            "apns_provider",
        ),
    ),
}


@dataclass(frozen=True)
class Topology:
    """A dependency DAG: ``kinds`` maps each service, in map order, to its kind; an edge is (caller, callee)."""

    kinds: dict[str, str]
    edges: tuple[tuple[str, str], ...]
    consumer: str | None

    @property
    def services(self) -> tuple[str, ...]:
        return tuple(self.kinds)

    def of_kind(self, *kinds: str) -> list[str]:
        return [name for name, kind in self.kinds.items() if kind in kinds]

    def callees(self, name: str) -> list[str]:
        return [callee for caller, callee in self.edges if caller == name]

    def callers(self, name: str) -> list[str]:
        return [caller for caller, callee in self.edges if callee == name]

    def map_lines(self) -> list[str]:
        return [f"{name} -> {', '.join(callees)}" for name in self.kinds if (callees := self.callees(name))]

    def digest(self) -> str:
        return "sha256:" + hashlib.sha256("\n".join(self.map_lines()).encode()).hexdigest()


def sample_topology(rng: random.Random, pool: NamePool, requires: frozenset[str]) -> Topology:
    """Draw a graph of 22 to 26 services. Every kind in ``requires`` is present, every service except an edge has a
    caller, and every edge has a callee. One edge may front the other, and an API may sit behind another API."""
    size = rng.randint(*SIZE_RANGE)
    if QUEUE in requires:
        size = max(size, 9)
    roomy = size >= 9
    n_external = 1 if EXTERNAL in requires or rng.random() < 0.45 else 0
    has_resolver = RESOLVER in requires or (roomy and rng.random() < 0.3)
    has_queue = QUEUE in requires or (roomy and rng.random() < 0.3)
    n_edge = 2 if size >= 7 and rng.random() < 0.75 else 1
    inner = size - n_edge - n_external - has_resolver - has_queue
    n_api = rng.randint(2, min(4, inner // 3))
    n_store = rng.randint(1, min(4, (inner - n_api) // 2))
    n_service = inner - n_api - n_store

    domains = rng.sample(pool.domains, inner)
    edge_nodes = rng.sample(pool.edge, n_edge)
    apis = [f"{domain}_api" for domain in domains[:n_api]]
    services = [f"{domain}_{rng.choice(('svc', 'worker'))}" for domain in domains[:n_service]]
    stores: list[str] = []
    proxies: list[tuple[str, str]] = []
    heads: list[str] = []
    left = n_store
    for domain in domains:
        if not left:
            break
        if left >= 2 and rng.random() < 0.45:
            proxies.append((f"pg_{domain}_proxy", f"pg_{domain}"))
            stores.append(f"pg_{domain}")
            heads.append(f"pg_{domain}_proxy")
            left -= 2
        else:
            stores.append(f"{rng.choice(('pg', 'redis'))}_{domain}")
            heads.append(stores[-1])
            left -= 1
    externals = rng.sample(pool.external, n_external)
    resolver = rng.choice(RESOLVER_NAMES) if has_resolver else None
    queue = rng.choice(QUEUE_NAMES) if has_queue else None

    edges: list[tuple[str, str]] = []

    def link(caller: str, callee: str) -> None:
        if (caller, callee) not in edges:
            edges.append((caller, callee))

    workers = apis + services
    fronted = n_edge == 2 and rng.random() < FRONTED_EDGE_SHARE
    if fronted:
        link(edge_nodes[0], edge_nodes[1])
    for index, api in enumerate(apis):
        behind_api = index > 0 and rng.random() < API_FANOUT_SHARE
        if behind_api:
            link(rng.choice(apis[:index]), api)
        if not behind_api or rng.random() < 0.5:
            link(edge_nodes[1 if fronted else index % n_edge], api)
    for edge_node in edge_nodes[fronted:]:
        if rng.random() < 0.4 or not any(caller == edge_node for caller, _ in edges):
            link(edge_node, rng.choice(apis))
        if len([callee for caller, callee in edges if caller == edge_node]) < 2:
            other_apis = [api for api in apis if (edge_node, api) not in edges]
            if other_apis:
                link(edge_node, rng.choice(other_apis))
    for index, service in enumerate(services):
        callers = apis + services[:index]
        link(rng.choice(callers), service)
        if rng.random() < 0.3:
            link(rng.choice(callers), service)
    for head in heads:
        link(rng.choice(services or apis), head)
        if rng.random() < 0.35:
            link(rng.choice(workers), head)
    for proxy, store in proxies:
        link(proxy, store)
    for api in apis:
        if not any(caller == api for caller, _ in edges):
            link(api, rng.choice(heads))
    for external in externals:
        link(rng.choice(workers), external)
        if rng.random() < 0.3:
            link(rng.choice(workers), external)
    if resolver:
        for client in rng.sample(workers, min(len(workers), rng.randint(2, 4))):
            link(client, resolver)
    consumer = None
    if queue:
        consumer = rng.choice(services)
        producers = [name for name in workers if name != consumer]
        for producer in rng.sample(producers, min(len(producers), rng.randint(1, 3))):
            link(producer, queue)
        link(consumer, queue)

    kinds = dict.fromkeys(edge_nodes, EDGE)
    kinds.update(dict.fromkeys(apis, API))
    kinds.update(dict.fromkeys(services, SERVICE))
    kinds.update(dict.fromkeys((proxy for proxy, _ in proxies), PROXY))
    kinds.update(dict.fromkeys(stores, STORE))
    kinds.update(dict.fromkeys(externals, EXTERNAL))
    if resolver:
        kinds[resolver] = RESOLVER
    if queue:
        kinds[queue] = QUEUE
    return Topology(kinds=kinds, edges=tuple(edges), consumer=consumer)
