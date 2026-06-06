from pathlib import Path
import sys
import json
import re
from typing import Callable, Dict, Any


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from src.core.llm_client import LLMClient


# =========================
# 1. System Prompt
# =========================

AGENT_SYSTEM_PROMPT = """
你是一个最小智能体 Agent。

你的任务是根据用户目标，一步一步调用工具完成任务。

你可以使用以下工具：

1. get_weather
   参数：
   - city: 城市名称
   作用：
   - 查询某个城市的天气。

2. recommend_activity
   参数：
   - city: 城市名称
   - weather: 天气信息
   作用：
   - 根据城市和天气推荐适合的活动。

当你需要调用工具时，必须只输出一个 JSON，不要输出 Markdown，不要输出额外解释。

工具调用格式如下：

{
  "thought": "说明你为什么要调用这个工具",
  "action": {
    "name": "工具名",
    "arguments": {
      "参数名": "参数值"
    }
  }
}

当你已经可以给出最终答案时，使用：

{
  "thought": "我已经获得足够信息，可以回答用户。",
  "action": {
    "name": "finish",
    "arguments": {
      "answer": "最终回答"
    }
  }
}

注意：
- 每次只能选择一个 action。
- 工具名必须是 get_weather、recommend_activity 或 finish。
- 不要编造工具观察结果，必须等待 Observation。
"""


# =========================
# 2. Tools
# =========================

def get_weather(city: str) -> str:
    """
    A mock weather tool.

    In a real agent, this function may call a weather API.
    Here we use fixed fake data to focus on the Agent Loop itself.
    """
    weather_database = {
        "北京": "晴天，气温 26 摄氏度，适合户外活动。",
        "上海": "小雨，气温 22 摄氏度，更适合室内活动。",
        "杭州": "多云，气温 24 摄氏度，适合城市漫步。",
        "Seattle": "阴天，气温 16 摄氏度，可能有小雨。",
        "New York": "晴天，气温 23 摄氏度，适合户外游览。",
    }

    return weather_database.get(
        city,
        f"{city} 的天气信息暂时未知，可以选择室内外都比较灵活的活动。"
    )


def recommend_activity(city: str, weather: str) -> str:
    """
    Recommend an activity based on city and weather.
    """
    if "雨" in weather or "小雨" in weather:
        return f"{city} 今天更适合室内活动，比如博物馆、美术馆、书店或咖啡馆。"

    if "晴" in weather:
        return f"{city} 今天天气不错，适合户外活动，比如公园散步、城市骑行或参观历史街区。"

    if "多云" in weather or "阴天" in weather:
        return f"{city} 今天适合轻量户外活动，比如城市漫步，也可以准备一个室内备选方案。"

    return f"{city} 今天建议选择交通方便、室内外都可调整的活动。"


AVAILABLE_TOOLS: Dict[str, Callable[..., str]] = {
    "get_weather": get_weather,
    "recommend_activity": recommend_activity,
}


# =========================
# 3. Parser
# =========================

def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract and parse JSON from the LLM response.

    The prompt asks the model to return pure JSON.
    However, some models may still add extra text.
    This function makes the parser slightly more robust.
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
# 4. Agent Loop
# =========================

def run_basic_agent(user_query: str, max_steps: int = 5) -> str:
    """
    Run a minimal LLM Agent.

    The loop is:

    1. Send current context to LLM
    2. LLM decides the next action
    3. Python executes the selected tool
    4. Tool result becomes Observation
    5. Observation is appended to history
    6. Repeat until finish
    """
    llm = LLMClient()

    history = []
    history.append(f"User request: {user_query}")

    for step in range(1, max_steps + 1):
        print(f"\n========== Step {step} ==========")

        current_context = "\n\n".join(history)

        llm_output = llm.chat(
            user_message=current_context,
            system_message=AGENT_SYSTEM_PROMPT,
        )

        print("\n[LLM Output]")
        print(llm_output)

        parsed = extract_json(llm_output)

        thought = parsed["thought"]
        action = parsed["action"]
        action_name = action["name"]
        arguments = action.get("arguments", {})

        print("\n[Thought]")
        print(thought)

        print("\n[Action]")
        print(action_name, arguments)

        if action_name == "finish":
            answer = arguments.get("answer", "")
            print("\n[Final Answer]")
            print(answer)
            return answer

        if action_name not in AVAILABLE_TOOLS:
            observation = f"Error: unknown tool '{action_name}'."
        else:
            tool_func = AVAILABLE_TOOLS[action_name]
            observation = tool_func(**arguments)

        print("\n[Observation]")
        print(observation)

        history.append(f"Assistant action: {json.dumps(parsed, ensure_ascii=False)}")
        history.append(f"Observation: {observation}")

    return "Agent stopped because it reached the maximum number of steps."


if __name__ == "__main__":
    query = "我今天想在北京玩半天，请先查一下天气，再根据天气推荐一个合适的活动。"
    run_basic_agent(query)