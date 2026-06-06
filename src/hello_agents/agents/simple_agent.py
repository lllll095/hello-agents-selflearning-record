"""
SimpleAgent implementation.

SimpleAgent is the most basic Agent type in HelloAgents.
It sends the user's input to the LLM and returns the assistant response directly.
"""

from typing import Optional

from src.hello_agents.core.agent import Agent
from src.hello_agents.core.config import AgentConfig
from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.core.message import Message


class SimpleAgent(Agent):
    """
    A simple one-step chat agent.

    It does not use tools, planning, or reflection.
    It only demonstrates the unified Agent interface.
    """

    def __init__(
        self,
        llm: Optional[HelloAgentsLLM] = None,
        config: Optional[AgentConfig] = None,
    ):
        if config is None:
            config = AgentConfig(
                name="simple_agent",
                description="A simple one-step conversational agent.",
                system_prompt=(
                    "你是一个 AI Agent 教学助手。"
                    "请用清楚、准确、适合初学者的方式回答用户问题。"
                ),
                max_steps=1,
                verbose=True,
            )

        super().__init__(llm=llm, config=config)

    def run(self, user_input: str) -> str:
        """
        Run one LLM call and return the response.

        This method also updates conversation history.
        """
        messages = self.build_messages(user_input)

        assistant_message = self.llm.chat(messages)

        self.add_message(Message.user(user_input))
        self.add_message(assistant_message)

        if self.config.verbose:
            print("\n[SimpleAgent Response]")
            print(assistant_message.content)

        return assistant_message.content