"""
Local A2A protocol implementation for HelloAgents.

This is a lightweight in-process Agent-to-Agent communication layer.

It is not a full external A2A server.
It is used to teach and implement the core concepts:
- AgentCard
- Agent discovery
- Message passing
- Task delegation
"""

from typing import Callable, Dict, List, Optional

from src.hello_agents.protocols.common import (
    AgentCard,
    AgentMessage,
    AgentResponse,
)


AgentHandler = Callable[[AgentMessage], str | AgentResponse]


class LocalA2AAgent:
    """
    A locally callable agent service.
    """

    def __init__(self, card: AgentCard, handler: AgentHandler):
        self.card = card
        self.handler = handler

    def handle(self, message: AgentMessage) -> AgentResponse:
        """
        Handle one incoming message.
        """
        try:
            result = self.handler(message)

            if isinstance(result, AgentResponse):
                return result

            return AgentResponse(
                content=str(result),
                source_agent_id=self.card.agent_id,
                target_agent_id=message.sender_agent_id,
                success=True,
                metadata={
                    "request_id": message.id,
                    "task_type": message.task_type,
                },
            )

        except Exception as e:
            return AgentResponse(
                content=f"Agent {self.card.agent_id} failed: {e}",
                source_agent_id=self.card.agent_id,
                target_agent_id=message.sender_agent_id,
                success=False,
                error=str(e),
                metadata={
                    "request_id": message.id,
                    "task_type": message.task_type,
                },
            )


class LocalA2ANetwork:
    """
    A local in-process A2A network.

    Responsibilities:
    - register agents
    - list agent cards
    - find agents by skill keyword
    - send messages between agents
    """

    def __init__(self):
        self.agents: Dict[str, LocalA2AAgent] = {}

    def register_agent(self, card: AgentCard, handler: AgentHandler) -> None:
        """
        Register one local agent.
        """
        if card.agent_id in self.agents:
            raise ValueError(f"Agent already registered: {card.agent_id}")

        self.agents[card.agent_id] = LocalA2AAgent(
            card=card,
            handler=handler,
        )

    def list_cards(self) -> List[AgentCard]:
        """
        List all registered agent cards.
        """
        return [agent.card for agent in self.agents.values()]

    def get_card(self, agent_id: str) -> Optional[AgentCard]:
        """
        Get one agent card.
        """
        agent = self.agents.get(agent_id)

        if agent is None:
            return None

        return agent.card

    def find_agents(self, query: str) -> List[AgentCard]:
        """
        Find agents by keyword over name, description, and skills.
        """
        query_lower = query.lower()
        matched_cards = []

        for agent in self.agents.values():
            card = agent.card

            searchable_text = " ".join(
                [
                    card.agent_id,
                    card.name,
                    card.description,
                    " ".join(skill.name for skill in card.skills),
                    " ".join(skill.description for skill in card.skills),
                ]
            ).lower()

            if query_lower in searchable_text:
                matched_cards.append(card)

        return matched_cards

    def send_message(
        self,
        sender_agent_id: str,
        target_agent_id: str,
        content: str,
        task_type: str = "general",
        metadata: Optional[dict] = None,
    ) -> AgentResponse:
        """
        Send one message to a target agent.
        """
        if target_agent_id not in self.agents:
            return AgentResponse(
                content=f"Target agent not found: {target_agent_id}",
                source_agent_id="local_a2a_network",
                target_agent_id=sender_agent_id,
                success=False,
                error="Target agent not found",
            )

        message = AgentMessage(
            content=content,
            sender_agent_id=sender_agent_id,
            target_agent_id=target_agent_id,
            task_type=task_type,
            metadata=metadata or {},
        )

        return self.agents[target_agent_id].handle(message)