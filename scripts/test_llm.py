from pathlib import Path
import sys


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.core.llm_client import LLMClient


def main():
    """
    Test whether the LLM API is configured correctly.
    """
    llm = LLMClient()

    response = llm.chat(
        user_message="用一句话解释什么是 AI Agent。",
        system_message="你是一个擅长用中文解释 AI 概念的老师。",
    )

    print("\n模型回复：")
    print(response)


if __name__ == "__main__":
    main()