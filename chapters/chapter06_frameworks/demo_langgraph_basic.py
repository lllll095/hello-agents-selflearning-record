from pathlib import Path
import sys
import json
import re
from typing import Any, Dict, TypedDict


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(PROJECT_ROOT))


from langgraph.graph import StateGraph, END
from src.core.llm_client import LLMClient


# =========================
# 1. State Definition
# =========================

class AgentState(TypedDict):
    """
    The shared state of the LangGraph workflow.

    Every node receives this state and returns partial updates.
    LangGraph will merge the returned updates into the state.
    """
    question: str
    need_search: bool
    search_query: str
    observation: str
    answer: str


# =========================
# 2. Helper: JSON extraction
# =========================

def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract JSON from model output.

    This is used to parse the decision made by the understand_node.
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
# 3. Mock Search Tool
# =========================

def mock_search(query: str) -> str:
    """
    A mock search tool.

    In a real project, this could be replaced by:
    - web search
    - RAG retriever
    - database query
    - document search
    """
    knowledge_base = {
        "ReAct": (
            "ReAct 是 Reasoning and Acting 的缩写。"
            "它通过 Thought、Action、Observation 的循环，"
            "让语言模型交替进行推理和工具调用。"
        ),
        "Plan-and-Solve": (
            "Plan-and-Solve 是一种先规划再执行的 Agent 范式。"
            "它通常包含 Planner、Executor 和 Synthesizer 三个部分。"
        ),
        "Reflection": (
            "Reflection 是一种先生成初稿、再审查、再改进的 Agent 范式。"
            "它适合提升答案质量、检查遗漏和优化表达。"
        ),
        "LangGraph": (
            "LangGraph 是一个用于构建有状态 LLM workflow / Agent 的图框架。"
            "它用节点表示计算步骤，用边表示流程转移，用 State 保存中间状态。"
        ),
    }

    for keyword, content in knowledge_base.items():
        if keyword.lower() in query.lower():
            return content

    return "没有在 mock knowledge base 中找到相关信息。"


# =========================
# 4. Node 1: Understand
# =========================

def understand_node(state: AgentState) -> Dict[str, Any]:
    """
    Decide whether the question needs search.

    This node is similar to a Query Router.
    It reads the user question and outputs:
    - need_search
    - search_query
    """
    llm = LLMClient()

    system_message = """
你是一个 LangGraph workflow 中的任务理解节点。

你需要判断用户问题是否需要查询外部知识。

可用工具：
- mock_search：用于查询 Agent 范式、LangGraph 等相关知识。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "need_search": true 或 false,
  "search_query": "如果需要查询，写出查询词；如果不需要，写空字符串",
  "reason": "简要说明原因"
}

判断规则：
- 如果问题涉及 ReAct、Plan-and-Solve、Reflection、LangGraph 等具体知识，need_search=true。
- 如果只是普通寒暄或简单常识，need_search=false。
"""

    response = llm.chat(
        user_message=state["question"],
        system_message=system_message,
        temperature=0.0,
    )

    print("\n[understand_node raw output]")
    print(response)

    decision = extract_json(response)

    return {
        "need_search": bool(decision.get("need_search", False)),
        "search_query": decision.get("search_query", ""),
    }


# =========================
# 5. Conditional Edge
# =========================

def route_after_understand(state: AgentState) -> str:
    """
    Decide the next node after understand_node.

    If need_search is true, go to search_node.
    Otherwise, go directly to answer_node.
    """
    if state["need_search"]:
        return "search"

    return "answer"


# =========================
# 6. Node 2: Search
# =========================

def search_node(state: AgentState) -> Dict[str, Any]:
    """
    Execute mock search based on search_query.
    """
    query = state["search_query"]
    observation = mock_search(query)

    print("\n[search_node]")
    print(f"query: {query}")
    print(f"observation: {observation}")

    return {
        "observation": observation,
    }


# =========================
# 7. Node 3: Answer
# =========================

def answer_node(state: AgentState) -> Dict[str, Any]:
    """
    Generate the final answer based on the question and observation.
    """
    llm = LLMClient()

    system_message = """
你是一个 Agent 教学助手。

你会收到：
1. 用户问题
2. 可能存在的搜索结果 observation

你的任务是生成最终答案。

要求：
- 用中文回答。
- 面向初学者。
- 结构清楚。
- 如果 observation 为空，直接根据已有知识回答。
- 如果 observation 不为空，优先基于 observation 回答。
"""

    user_message = json.dumps(
        {
            "question": state["question"],
            "observation": state["observation"],
        },
        ensure_ascii=False,
        indent=2,
    )

    answer = llm.chat(
        user_message=user_message,
        system_message=system_message,
        temperature=0.0,
    )

    return {
        "answer": answer,
    }


# =========================
# 8. Build LangGraph Workflow
# =========================

def build_graph():
    """
    Build and compile a LangGraph workflow.

    Graph structure:

        understand
          ├── search -> answer -> END
          └── answer -> END
    """
    workflow = StateGraph(AgentState)

    workflow.add_node("understand", understand_node)
    workflow.add_node("search", search_node)
    workflow.add_node("answer", answer_node)

    workflow.set_entry_point("understand")

    workflow.add_conditional_edges(
        "understand",
        route_after_understand,
        {
            "search": "search",
            "answer": "answer",
        },
    )

    workflow.add_edge("search", "answer")
    workflow.add_edge("answer", END)

    app = workflow.compile()

    return app


# =========================
# 9. Run Demo
# =========================

def main():
    app = build_graph()

    question = "请用初学者能理解的方式解释 ReAct 和 LangGraph 的关系。"

    initial_state: AgentState = {
        "question": question,
        "need_search": False,
        "search_query": "",
        "observation": "",
        "answer": "",
    }

    result = app.invoke(initial_state)

    print("\n" + "=" * 80)
    print("Final Result")
    print("=" * 80)
    print(result["answer"])


if __name__ == "__main__":
    main()