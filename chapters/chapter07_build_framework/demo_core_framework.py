from pathlib import Path
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.core import HelloAgentsLLM, LLMConfig, Message


def main():
    """
    Test the core HelloAgents framework layer.

    This demo only tests:
    - LLMConfig
    - Message
    - HelloAgentsLLM

    It does not implement a concrete Agent yet.
    Concrete agents will be implemented in the next step.
    """
    llm_config = LLMConfig.from_env()
    llm = HelloAgentsLLM(config=llm_config)

    messages = [
        Message.system("你是一个擅长解释 AI Agent 架构的老师。"),
        Message.user("用三句话解释 HelloAgents 框架为什么需要 Message、Config 和 Agent 基类。"),
    ]

    response = llm.chat(messages)

    print("\n========== Assistant Response ==========")
    print(response.content)

    print("\n========== Response Metadata ==========")
    print(response.metadata)


if __name__ == "__main__":
    main()