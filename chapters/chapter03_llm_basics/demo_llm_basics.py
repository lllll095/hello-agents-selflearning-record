from pathlib import Path
import sys
import json
import re
from typing import Any, Dict


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.core.llm_client import LLMClient


# =========================
# 1. Helper: JSON extraction
# =========================

def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract JSON from model output.

    In real projects, LLMs may not always return perfect JSON.
    This function first tries json.loads directly.
    If that fails, it tries to find a JSON object inside the text.
    """
    text = text.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    match = re.search(r"\{.*\}", text, re.DOTALL)

    if not match:
        raise ValueError(f"Cannot find JSON in model output:\n{text}")

    return json.loads(match.group(0))


# =========================
# 2. Demo 1: Basic chat
# =========================

def demo_basic_chat(llm: LLMClient):
    """
    Demonstrate the simplest LLM call.
    """
    print("\n" + "=" * 80)
    print("Demo 1: Basic Chat")
    print("=" * 80)

    response = llm.chat(
        user_message="用三句话解释什么是大语言模型。",
        system_message="你是一个擅长用中文讲解 AI 基础概念的老师。",
        temperature=0.0,
    )

    print(response)


# =========================
# 3. Demo 2: System prompt effect
# =========================

def demo_system_prompt_effect(llm: LLMClient):
    """
    Demonstrate how system prompt changes the model's behavior.
    """
    print("\n" + "=" * 80)
    print("Demo 2: System Prompt Effect")
    print("=" * 80)

    question = "什么是 AI Agent？"

    teacher_response = llm.chat(
        user_message=question,
        system_message="你是一个耐心的大学老师，请用适合初学者的方式解释。",
        temperature=0.0,
    )

    interviewer_response = llm.chat(
        user_message=question,
        system_message="你是一个面试官，请用简洁、项目导向的方式解释。",
        temperature=0.0,
    )

    print("\n[Teacher Style]")
    print(teacher_response)

    print("\n[Interview Style]")
    print(interviewer_response)


# =========================
# 4. Demo 3: Temperature effect
# =========================

def demo_temperature_effect(llm: LLMClient):
    """
    Demonstrate how temperature affects output diversity.

    Note:
    Some models may still produce similar outputs even with higher temperature.
    The key idea is that higher temperature allows more randomness.
    """
    print("\n" + "=" * 80)
    print("Demo 3: Temperature Effect")
    print("=" * 80)

    prompt = "给我 3 个适合作为 Agent 入门项目的小项目名称。"

    print("\n[temperature = 0.0]")
    response_low = llm.chat(
        user_message=prompt,
        system_message="你是一个 AI 项目导师。",
        temperature=0.0,
    )
    print(response_low)

    print("\n[temperature = 0.8]")
    response_high = llm.chat(
        user_message=prompt,
        system_message="你是一个 AI 项目导师。",
        temperature=0.8,
    )
    print(response_high)


# =========================
# 5. Demo 4: Structured JSON output
# =========================

def demo_structured_output(llm: LLMClient):
    """
    Demonstrate structured JSON output.

    This is very important for Agent systems because tools require structured actions.
    """
    print("\n" + "=" * 80)
    print("Demo 4: Structured JSON Output")
    print("=" * 80)

    system_message = """
你是一个信息抽取器。
你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

JSON 格式如下：

{
  "task": "用户想完成的任务",
  "location": "地点，如果没有则为空字符串",
  "time": "时间，如果没有则为空字符串",
  "need_tool": true 或 false
}
"""

    user_message = "我明天想去北京玩半天，帮我查一下天气并推荐活动。"

    response = llm.chat(
        user_message=user_message,
        system_message=system_message,
        temperature=0.0,
    )

    print("\n[Raw Model Output]")
    print(response)

    parsed = extract_json(response)

    print("\n[Parsed JSON]")
    print(json.dumps(parsed, ensure_ascii=False, indent=2))


# =========================
# 6. Demo 5: LLM as an Agent decision maker
# =========================

def demo_agent_decision(llm: LLMClient):
    """
    Demonstrate how an LLM can decide whether a tool is needed.

    This is the bridge from LLM basics to Agent.
    """
    print("\n" + "=" * 80)
    print("Demo 5: LLM as Agent Decision Maker")
    print("=" * 80)

    system_message = """
你是一个 Agent 决策器。
你需要判断用户请求是否需要调用外部工具。

你可以使用的工具只有：

1. get_weather
   用于查询天气。

2. search_web
   用于查询实时信息。

3. no_tool
   表示不需要工具，直接回答即可。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "reason": "简要说明为什么需要或不需要工具",
  "tool": "get_weather 或 search_web 或 no_tool",
  "arguments": {
    "query": "工具参数，如果不需要工具则为空字符串"
  }
}
"""

    examples = [
        "什么是 AI Agent？",
        "今天北京天气怎么样？",
        "请查询一下 OpenAI 最近发布了什么新模型。",
    ]

    for user_message in examples:
        print("\n[User Message]")
        print(user_message)

        response = llm.chat(
            user_message=user_message,
            system_message=system_message,
            temperature=0.0,
        )

        print("\n[Raw Decision]")
        print(response)

        parsed = extract_json(response)

        print("\n[Parsed Decision]")
        print(json.dumps(parsed, ensure_ascii=False, indent=2))


# =========================
# 7. Main
# =========================

def main():
    llm = LLMClient()

    demo_basic_chat(llm)
    demo_system_prompt_effect(llm)
    demo_temperature_effect(llm)
    demo_structured_output(llm)
    demo_agent_decision(llm)


if __name__ == "__main__":
    main()