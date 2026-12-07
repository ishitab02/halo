"""The Grounded Pager investigation as a Halo environment: an episode rebuilds its incident from the row's split and
seed, answers the four queries against it under a call budget, and grades the final reply with the eval's scorer."""

from typing import Any

from halo.environments.episodes.episode_keys import COMPLETED_KEY, SOLVE_RATE_KEY
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Trajectory
from halo.environments.protocols.native_tool_use import NativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolCallRefused, ToolParameter
from scripts.grounded_pager import generate, investigation, scoring, task

ENVIRONMENT_TYPE = "grounded_pager_investigation"
DEFAULT_CALL_BUDGET = 8
INCIDENT_KEY = "_incident"
SEEN_KEY = "pager_seen_ids"


def grade_reply(item: dict, reply: str, seen_ids: set[str]) -> dict[str, float]:
    """The eval's scores, with grounded credit only when every cited line was shown by a tool reply this episode."""
    scores = scoring.score_item(item, reply)
    cited = set(scoring.parse_completion(reply).cited)
    scores["cited_unseen"] = float(bool(cited - seen_ids))
    if scores["cited_unseen"]:
        scores["grounded_correct"] = 0.0
    return scores


def episode_objective(scores: dict[str, float]) -> float:
    """Half for the exact root cause, the other half only when every cited line is gold evidence."""
    return 0.5 * scores["exact_acc"] + 0.5 * scores["grounded_correct"]


class InvestigationEnvironment(NativeToolUseEnvironment):
    """One instance serves many episodes, so the incident and the call count live on each trajectory."""

    DEFAULT_MAX_TURNS = 12
    DEFAULT_TOOL_SUCCESS_REWARD = 0.0
    DEFAULT_TOOL_ERROR_PENALTY = 0.0
    requires_answer = True

    def __init__(self, call_budget: int = DEFAULT_CALL_BUDGET, system_prompt: str | None = None, **kwargs: Any):
        if not isinstance(call_budget, int) or call_budget < 1:
            raise ValueError(f"call_budget must be an integer >= 1, got {call_budget!r}")
        self.call_budget = call_budget
        registry = NativeToolRegistry()
        for query in investigation.QUERIES:
            registry.register(
                NativeTool(
                    name=query.name,
                    description=query.description,
                    parameters=[
                        ToolParameter(investigation.SERVICE_PARAMETER, "string", investigation.SERVICE_DESCRIPTION)
                    ],
                    handler=self._handler(query.name),
                )
            )
        super().__init__(tool_registry=registry, system_prompt=system_prompt or task.INVESTIGATION_PROMPT, **kwargs)

    def _handler(self, query: str):
        def run(service: str) -> str:
            return self._answer(query, service)

        return run

    def _reset_single(self, prompt: str, context: dict[str, Any] | None = None) -> Trajectory:
        row = context or {}
        incident = generate.build_incident(str(row["split"]), int(row["seed"]))
        if row.get("answer") is not None and row["answer"] != incident.item["answer"]:
            raise ValueError(
                f"row {row['split']}/{row['seed']} answers {row['answer']!r} but the generator gives "
                f"{incident.item['answer']!r}; rebuild the rows with this generator version"
            )
        opening = f"{prompt}\nTOOL CALLS ALLOWED: {self.call_budget}"
        trajectory = super()._reset_single(opening, context)
        trajectory.info[INCIDENT_KEY] = incident
        trajectory.info[investigation.CALLS_KEY] = 0
        trajectory.info[SEEN_KEY] = []
        return trajectory

    def _answer(self, query: str, service: str) -> str:
        trajectory = self.active_trajectory()
        if trajectory is None:
            raise ValueError(f"{query} called outside an active episode")
        used = trajectory.info[investigation.CALLS_KEY]
        if used >= self.call_budget:
            raise ToolCallRefused("no tool calls left; reply with the root cause now")
        trajectory.info[investigation.CALLS_KEY] = used + 1
        reply = investigation.open_investigation(trajectory.info[INCIDENT_KEY]).answer(query, service)
        seen = trajectory.info[SEEN_KEY]
        seen.extend(line_id for line_id in task.LINE_ID_PATTERN.findall(reply) if line_id not in seen)
        return f"{reply}\n(tool calls left: {self.call_budget - used - 1})"

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            trajectory.info[investigation.SCORES_KEY] = dict.fromkeys(investigation.OUTCOME_METRICS, 0.0)
            return EpisodeGrade(0.0)
        incident, seen = trajectory.info[INCIDENT_KEY], set(trajectory.info[SEEN_KEY])
        scores = grade_reply(incident.item, trajectory.info["final_response"], seen)
        trajectory.info[investigation.SCORES_KEY] = {name: scores[name] for name in investigation.OUTCOME_METRICS}
        return EpisodeGrade(episode_objective(scores))

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        scores = trajectory.info.get(investigation.SCORES_KEY) or dict.fromkeys(investigation.OUTCOME_METRICS, 0.0)
        metrics.update({f"outcome/{name}": value for name, value in scores.items()})
        metrics["outcome/tool_calls"] = float(trajectory.info.get(investigation.CALLS_KEY, 0))
        metrics[SOLVE_RATE_KEY] = scores["grounded_correct"]
        return metrics


def register() -> None:
    register_environment(ENVIRONMENT_TYPE, build, override=True)


def build(env_config: dict[str, Any]) -> InvestigationEnvironment:
    return InvestigationEnvironment(**env_config)
