"""
Local ANP-style implementation for HelloAgents.

ANP stands for Agent Network Protocol.

This is a lightweight local implementation for learning:
- Agent registration
- Agent discovery
- Capability-based routing
- Dispatching tasks through LocalA2ANetwork

It is not a full official ANP implementation.
It is a pedagogical version that demonstrates the core idea:
"discover the right agent before communicating with it."
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from src.hello_agents.protocols.a2a.local import LocalA2ANetwork
from src.hello_agents.protocols.common import AgentCard, AgentResponse


@dataclass
class ANPAgentRecord:
    """
    One agent record in an ANP-style directory.

    Compared with AgentCard, this record adds:
    - endpoint_type
    - endpoint_id
    - tags
    - registered_at

    AgentCard describes what the agent can do.
    ANPAgentRecord describes how the network can discover and route to it.
    """

    card: AgentCard
    endpoint_type: str = "local_a2a"
    endpoint_id: Optional[str] = None
    tags: List[str] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)
    registered_at: datetime = field(default_factory=datetime.now)

    def searchable_text(self) -> str:
        """
        Build searchable text for discovery and routing.
        """
        parts = [
            self.card.agent_id,
            self.card.name,
            self.card.description,
            " ".join(self.tags),
        ]

        for skill in self.card.skills:
            parts.append(skill.name)
            parts.append(skill.description)
            parts.append(skill.input_format)
            parts.append(skill.output_format)

        for key, value in self.metadata.items():
            parts.append(str(key))
            parts.append(str(value))

        return " ".join(parts).lower()

    def render_text(self) -> str:
        """
        Render the record as text.
        """
        lines = []
        lines.append(f"Agent ID: {self.card.agent_id}")
        lines.append(f"Name: {self.card.name}")
        lines.append(f"Description: {self.card.description}")
        lines.append(f"Endpoint: {self.endpoint_type}:{self.endpoint_id or self.card.agent_id}")
        lines.append(f"Tags: {', '.join(self.tags) if self.tags else 'None'}")

        if self.card.skills:
            lines.append("Skills:")
            for skill in self.card.skills:
                lines.append(f"- {skill.name}: {skill.description}")
        else:
            lines.append("Skills: None")

        return "\n".join(lines)


@dataclass
class ANPDiscoveryResult:
    """
    One discovery result.
    """

    record: ANPAgentRecord
    score: float
    reason: str


@dataclass
class ANPRouteResult:
    """
    Route decision result.
    """

    task: str
    selected_agent_id: Optional[str]
    score: float
    reason: str
    candidates: List[ANPDiscoveryResult] = field(default_factory=list)


class LocalANPDirectory:
    """
    Local ANP-style directory.

    Responsibilities:
    - register agent records
    - list known agents
    - discover agents by query
    - route a task to the most suitable agent
    """

    def __init__(self):
        self.records: Dict[str, ANPAgentRecord] = {}

    def register_record(self, record: ANPAgentRecord) -> None:
        """
        Register one agent record.
        """
        agent_id = record.card.agent_id

        if agent_id in self.records:
            raise ValueError(f"ANP agent already registered: {agent_id}")

        if record.endpoint_id is None:
            record.endpoint_id = agent_id

        self.records[agent_id] = record

    def register_card(
        self,
        card: AgentCard,
        endpoint_type: str = "local_a2a",
        endpoint_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        """
        Register an AgentCard as an ANP record.
        """
        record = ANPAgentRecord(
            card=card,
            endpoint_type=endpoint_type,
            endpoint_id=endpoint_id or card.agent_id,
            tags=tags or [],
            metadata=metadata or {},
        )

        self.register_record(record)

    def list_records(self) -> List[ANPAgentRecord]:
        """
        List all records.
        """
        return list(self.records.values())

    def get_record(self, agent_id: str) -> Optional[ANPAgentRecord]:
        """
        Get one record.
        """
        return self.records.get(agent_id)

    def _score_record(
        self,
        record: ANPAgentRecord,
        query: str,
        required_skill: Optional[str] = None,
    ) -> tuple[float, str]:
        """
        Score how relevant one record is to a query.

        This is a simple keyword-based router.
        Later it can be replaced by embedding-based routing or LLM routing.
        """
        query_lower = query.lower()
        text = record.searchable_text()

        score = 0.0
        reasons = []

        if query_lower and query_lower in text:
            score += 4.0
            reasons.append("exact phrase match")

        query_tokens = [
            token.strip()
            for token in query_lower.replace(",", " ").replace("，", " ").split()
            if token.strip()
        ]

        for token in query_tokens:
            if token in text:
                score += 1.0

        if query_tokens:
            matched = [token for token in query_tokens if token in text]
            if matched:
                reasons.append(f"matched tokens: {matched}")

        if required_skill:
            required_skill_lower = required_skill.lower()

            for skill in record.card.skills:
                skill_text = f"{skill.name} {skill.description}".lower()

                if required_skill_lower in skill_text:
                    score += 5.0
                    reasons.append(f"required skill matched: {required_skill}")
                    break

        # Heuristic routing for common tasks.
        heuristic_text = f"{query_lower} {required_skill or ''}".lower()

        if any(word in heuristic_text for word in ["paper", "论文", "rag", "detectgpt", "adadetectgpt"]):
            if "paper" in text or "rag" in text:
                score += 3.0
                reasons.append("paper/RAG heuristic")

        if any(word in heuristic_text for word in ["memory", "记忆", "偏好", "进度"]):
            if "memory" in text or "preference" in text:
                score += 3.0
                reasons.append("memory heuristic")

        if any(word in heuristic_text for word in ["note", "笔记", "总结", "记录"]):
            if "note" in text or "research note" in text:
                score += 3.0
                reasons.append("note heuristic")

        if not reasons:
            reasons.append("low confidence keyword match")

        return score, "; ".join(reasons)

    def discover(
        self,
        query: str,
        required_skill: Optional[str] = None,
        limit: int = 5,
    ) -> List[ANPDiscoveryResult]:
        """
        Discover agents relevant to a query.
        """
        results: List[ANPDiscoveryResult] = []

        for record in self.records.values():
            score, reason = self._score_record(
                record=record,
                query=query,
                required_skill=required_skill,
            )

            if score > 0:
                results.append(
                    ANPDiscoveryResult(
                        record=record,
                        score=score,
                        reason=reason,
                    )
                )

        results.sort(key=lambda item: item.score, reverse=True)

        return results[:limit]

    def route(
        self,
        task: str,
        required_skill: Optional[str] = None,
    ) -> ANPRouteResult:
        """
        Route a task to the most suitable agent.
        """
        candidates = self.discover(
            query=task,
            required_skill=required_skill,
            limit=5,
        )

        if not candidates:
            return ANPRouteResult(
                task=task,
                selected_agent_id=None,
                score=0.0,
                reason="No candidate agent found.",
                candidates=[],
            )

        best = candidates[0]

        return ANPRouteResult(
            task=task,
            selected_agent_id=best.record.card.agent_id,
            score=best.score,
            reason=best.reason,
            candidates=candidates,
        )


class LocalANPRouter:
    """
    Local ANP-style router.

    It uses:
    - LocalANPDirectory for discovery and routing
    - LocalA2ANetwork for actual message dispatch
    """

    def __init__(
        self,
        directory: LocalANPDirectory,
        a2a_network: LocalA2ANetwork,
    ):
        self.directory = directory
        self.a2a_network = a2a_network

    def send_task(
        self,
        sender_agent_id: str,
        task: str,
        target_agent_id: Optional[str] = None,
        required_skill: Optional[str] = None,
        task_type: str = "general",
        metadata: Optional[Dict[str, Any]] = None,
    ) -> tuple[AgentResponse, ANPRouteResult]:
        """
        Send a task to an agent.

        If target_agent_id is provided, use it directly.
        Otherwise, discover and route automatically.
        """
        if target_agent_id:
            record = self.directory.get_record(target_agent_id)

            if record is None:
                route_result = ANPRouteResult(
                    task=task,
                    selected_agent_id=None,
                    score=0.0,
                    reason=f"Target agent not found in ANP directory: {target_agent_id}",
                    candidates=[],
                )

                response = AgentResponse(
                    content=route_result.reason,
                    source_agent_id="local_anp_router",
                    target_agent_id=sender_agent_id,
                    success=False,
                    error="Target agent not found",
                )

                return response, route_result

            route_result = ANPRouteResult(
                task=task,
                selected_agent_id=target_agent_id,
                score=999.0,
                reason="Target agent explicitly specified.",
                candidates=[],
            )

        else:
            route_result = self.directory.route(
                task=task,
                required_skill=required_skill,
            )

            if route_result.selected_agent_id is None:
                response = AgentResponse(
                    content="ANP routing failed: no suitable agent found.",
                    source_agent_id="local_anp_router",
                    target_agent_id=sender_agent_id,
                    success=False,
                    error="No suitable agent found",
                    metadata={
                        "route_reason": route_result.reason,
                    },
                )

                return response, route_result

            target_agent_id = route_result.selected_agent_id

        response = self.a2a_network.send_message(
            sender_agent_id=sender_agent_id,
            target_agent_id=target_agent_id,
            content=task,
            task_type=task_type,
            metadata=metadata or {},
        )

        response.metadata["anp_route_reason"] = route_result.reason
        response.metadata["anp_route_score"] = route_result.score
        response.metadata["anp_selected_agent_id"] = route_result.selected_agent_id

        return response, route_result