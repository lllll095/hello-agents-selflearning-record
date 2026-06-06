"""
Training data abstractions for HelloAgents Agentic-RL.

This module defines trajectory-level data structures.

Agentic RL does not only train on:
    prompt -> answer

It trains on trajectories:
    task -> thought/action/observation/... -> final answer -> reward
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid


@dataclass
class AgentStep:
    """
    One step in an agent trajectory.

    For ReAct-style agents, a step usually contains:
    - thought
    - action
    - action_input
    - observation
    """

    thought: str = ""
    action: str = ""
    action_input: str = ""
    observation: str = ""
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    created_at: datetime = field(default_factory=datetime.now)

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert step to dictionary.
        """
        return {
            "thought": self.thought,
            "action": self.action,
            "action_input": self.action_input,
            "observation": self.observation,
            "success": self.success,
            "error": self.error,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentStep":
        """
        Rebuild AgentStep from dictionary.
        """
        created_at = data.get("created_at")

        try:
            created_at_dt = datetime.fromisoformat(created_at) if created_at else datetime.now()
        except Exception:
            created_at_dt = datetime.now()

        return cls(
            thought=data.get("thought", ""),
            action=data.get("action", ""),
            action_input=data.get("action_input", ""),
            observation=data.get("observation", ""),
            success=bool(data.get("success", True)),
            error=data.get("error"),
            metadata=data.get("metadata", {}),
            created_at=created_at_dt,
        )


@dataclass
class AgentTrajectory:
    """
    One complete agent trajectory.

    It is the basic unit for:
    - trajectory analysis
    - SFT data generation
    - reward modeling
    - GRPO-style group comparison
    """

    task: str
    final_answer: str
    steps: List[AgentStep] = field(default_factory=list)

    trajectory_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    agent_name: str = "unknown_agent"
    reward: Optional[float] = None
    reward_details: Dict[str, Any] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)
    created_at: datetime = field(default_factory=datetime.now)

    def add_step(self, step: AgentStep) -> None:
        """
        Add one step to trajectory.
        """
        self.steps.append(step)

    def tool_names(self) -> List[str]:
        """
        Return the tool/action names used in this trajectory.
        """
        return [
            step.action
            for step in self.steps
            if step.action
        ]

    def has_tool(self, tool_name: str) -> bool:
        """
        Check whether the trajectory used a specific tool.
        """
        return tool_name in self.tool_names()

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert trajectory to dictionary.
        """
        return {
            "trajectory_id": self.trajectory_id,
            "agent_name": self.agent_name,
            "task": self.task,
            "final_answer": self.final_answer,
            "steps": [step.to_dict() for step in self.steps],
            "reward": self.reward,
            "reward_details": self.reward_details,
            "metadata": self.metadata,
            "created_at": self.created_at.isoformat(),
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "AgentTrajectory":
        """
        Rebuild AgentTrajectory from dictionary.
        """
        created_at = data.get("created_at")

        try:
            created_at_dt = datetime.fromisoformat(created_at) if created_at else datetime.now()
        except Exception:
            created_at_dt = datetime.now()

        return cls(
            trajectory_id=data.get("trajectory_id", str(uuid.uuid4())),
            agent_name=data.get("agent_name", "unknown_agent"),
            task=data.get("task", ""),
            final_answer=data.get("final_answer", ""),
            steps=[
                AgentStep.from_dict(step_data)
                for step_data in data.get("steps", [])
            ],
            reward=data.get("reward"),
            reward_details=data.get("reward_details", {}),
            metadata=data.get("metadata", {}),
            created_at=created_at_dt,
        )


@dataclass
class SFTExample:
    """
    One supervised fine-tuning example.

    This is converted from good trajectories.
    """

    messages: List[Dict[str, str]]
    source_trajectory_id: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "messages": self.messages,
            "source_trajectory_id": self.source_trajectory_id,
            "metadata": self.metadata,
        }


@dataclass
class GRPOGroup:
    """
    One GRPO-style group.

    A group contains multiple candidate trajectories for the same task.
    GRPO compares candidates within the group using relative rewards.
    """

    task: str
    trajectories: List[AgentTrajectory]
    group_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    def sorted_by_reward(self) -> List[AgentTrajectory]:
        """
        Return trajectories sorted by reward descending.
        """
        return sorted(
            self.trajectories,
            key=lambda traj: traj.reward if traj.reward is not None else -999.0,
            reverse=True,
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "group_id": self.group_id,
            "task": self.task,
            "trajectories": [
                trajectory.to_dict()
                for trajectory in self.trajectories
            ],
        }