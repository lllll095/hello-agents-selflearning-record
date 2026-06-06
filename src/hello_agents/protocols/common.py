"""
Common protocol abstractions for HelloAgents.

This module defines shared data structures used by communication protocols:
- AgentSkill
- AgentCard
- AgentMessage
- AgentResponse
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid


@dataclass
class AgentSkill:
    """
    One capability exposed by an agent.
    """

    name: str
    description: str
    input_format: str = "text"
    output_format: str = "text"


@dataclass
class AgentCard:
    """
    Public description of an agent.

    An AgentCard tells other agents:
    - who this agent is
    - what it can do
    - how to call it
    """

    agent_id: str
    name: str
    description: str
    skills: List[AgentSkill] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def render_text(self) -> str:
        """
        Render the card as human-readable text.
        """
        lines = []
        lines.append(f"Agent ID: {self.agent_id}")
        lines.append(f"Name: {self.name}")
        lines.append(f"Description: {self.description}")

        if self.skills:
            lines.append("Skills:")
            for skill in self.skills:
                lines.append(
                    f"- {skill.name}: {skill.description} "
                    f"(input={skill.input_format}, output={skill.output_format})"
                )
        else:
            lines.append("Skills: None")

        return "\n".join(lines)


@dataclass
class AgentMessage:
    """
    A message sent from one agent to another.
    """

    content: str
    sender_agent_id: str
    target_agent_id: str
    task_type: str = "general"
    metadata: Dict[str, Any] = field(default_factory=dict)

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)


@dataclass
class AgentResponse:
    """
    Response returned by a target agent.
    """

    content: str
    source_agent_id: str
    target_agent_id: str
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)