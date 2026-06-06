# examples/chat_agent.py

from __future__ import annotations

import asyncio

from hello_agents.conversation import MemoryAgent
from hello_agents.memory import ConversationMemory


def build_base_agent():
    """
    Build the original agent from previous chapters.

    You need to replace this function with the actual agent-building code
    from your Chapter 7 demo.
    """

    # Example:
    #
    # from hello_agents.agents.react_agent import ReactAgent
    # from hello_agents.llms.openai_chat import OpenAIChatLLM
    # from hello_agents.tools import get_default_tools
    #
    # llm = OpenAIChatLLM()
    # tools = get_default_tools()
    # agent = ReactAgent(llm=llm, tools=tools)
    # return agent

    raise NotImplementedError(
        "Please replace build_base_agent() with your Chapter 7 agent initialization code."
    )


async def main():
    base_agent = build_base_agent()

    memory = ConversationMemory(
        system_prompt="You are a helpful AI agent. Answer clearly and step by step.",
        max_messages=20,
    )

    agent = MemoryAgent(
        agent=base_agent,
        memory=memory,
        max_context_messages=10,
    )

    print("Memory Agent started.")
    print("Type 'exit' or 'quit' to stop.")
    print("Type 'clear' to clear conversation memory.")
    print("-" * 50)

    while True:
        user_input = input("\nUser: ").strip()

        if not user_input:
            continue

        if user_input.lower() in {"exit", "quit"}:
            print("Goodbye.")
            break

        if user_input.lower() == "clear":
            agent.clear_memory()
            print("Memory cleared.")
            continue

        try:
            response = await agent.arun(user_input)
            print(f"\nAgent: {response}")

        except Exception as error:
            print(f"\nError: {error}")


if __name__ == "__main__":
    asyncio.run(main())