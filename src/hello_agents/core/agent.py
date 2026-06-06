"""
Base Agent abstraction for HelloAgents.

This module defines the abstract Agent class.
All concrete agents, such as SimpleAgent, ReActAgent,
ReflectionAgent, and PlanAndSolveAgent, should inherit from it.
"""

from abc import ABC, abstractmethod
from typing import List, Optional

from src.hello_agents.core.config import AgentConfig
from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.core.message import Message


class Agent(ABC):
    """
    Abstract base class for all HelloAgents agents.

    Responsibilities:
    - Maintain conversation history.
    - Hold an LLM client.
    - Hold agent configuration.
    - Provide a unified run() interface.
    """

    def __init__(
        self,
        llm: Optional[HelloAgentsLLM] = None,
        config: Optional[AgentConfig] = None,
    ):
        self.llm = llm or HelloAgentsLLM()
        self.config = config or AgentConfig()

        self.history: List[Message] = []

        if self.config.system_prompt:
            self.history.append(Message.system(self.config.system_prompt))

    @property
    def name(self) -> str:
        return self.config.name

    def add_message(self, message: Message) -> None:
        """
        Add a message to agent history.
        """
        self.history.append(message)

    def clear_history(self) -> None:
        """
        Clear conversation history and restore system prompt.
        """
        self.history = []

        if self.config.system_prompt:
            self.history.append(Message.system(self.config.system_prompt))

    def get_history(self) -> List[Message]:
        """
        Return the current message history.
        """
        return self.history

    def build_messages(self, user_input: str) -> List[Message]:
        """
        Build messages for the current turn.

        This method does not mutate history.
        It only returns a new message list for LLM calling.
        """
        return self.history + [Message.user(user_input)]

    @abstractmethod
    def run(self, user_input: str) -> str:
        """
        Run the agent.

        Concrete agents must implement this method.
        """
        raise NotImplementedError