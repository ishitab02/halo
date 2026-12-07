"""The investigation view of an incident: the alert a responder starts from and the queries that each reveal one
service's events, metrics, logs or neighbours, with the line IDs of the full bundle."""

from dataclasses import dataclass

from scripts.grounded_pager.generate import Incident
from scripts.grounded_pager.render import EVENTS, LOGS, METRICS, Bundle
from scripts.grounded_pager.topology import Topology

NEIGHBOURS = "NEIGHBOURS"


@dataclass(frozen=True)
class Query:
    """A read-only question about one service; ``section`` is a bundle section or NEIGHBOURS."""

    name: str
    description: str
    section: str


QUERIES = (
    Query("read_logs", "The log lines one service wrote during the incident window.", LOGS),
    Query("read_metrics", "One service's metrics: the value 5 minutes before against the last 5 minutes.", METRICS),
    Query("read_events", "Deploys, config changes, restarts and other events recorded for one service.", EVENTS),
    Query("list_dependencies", "The services one service calls and the services that call it.", NEIGHBOURS),
)
SERVICE_PARAMETER = "service"
CALLS_KEY = "pager_calls"
SCORES_KEY = "pager_scores"
OUTCOME_METRICS = ("exact_acc", "grounded_correct", "format_ok", "evidence_precision", "cited_unseen")
SERVICE_DESCRIPTION = "A service name, exactly as written in the service list."


@dataclass(frozen=True)
class Investigation:
    """One incident as a responder meets it: nothing is shown but the alert until a query asks for it."""

    topology: Topology
    bundle: Bundle

    @property
    def services(self) -> tuple[str, ...]:
        return tuple(sorted(self.topology.services))

    def opening(self) -> str:
        """The alert and window lines of the bundle, then the service names in alphabetical order."""
        incident, window = self.bundle.text.split("\n", 2)[:2]
        return f"{incident}\n{window}\nSERVICES: {', '.join(self.services)}"

    def answer(self, query: str, service: str) -> str:
        """The reply to one query; an unknown service gets the service list, and an unknown query raises."""
        section = _SECTIONS.get(query)
        if section is None:
            raise ValueError(f"unknown query {query!r}; QUERIES lists the supported ones")
        if service not in self.topology.kinds:
            return f"no service named {service!r}; the services are: {', '.join(self.services)}"
        if section == NEIGHBOURS:
            callees = ", ".join(self.topology.callees(service)) or "nothing"
            callers = ", ".join(self.topology.callers(service)) or "nothing"
            return f"{service} calls: {callees}\n{service} is called by: {callers}"
        lines = [line.text for line in self.bundle.lines if line.section == section and line.record.service == service]
        return "\n".join(lines) or f"no {section.lower()} recorded for {service} in the window"


_SECTIONS = {query.name: query.section for query in QUERIES}


def open_investigation(incident: Incident) -> Investigation:
    return Investigation(incident.topology, incident.bundle)
