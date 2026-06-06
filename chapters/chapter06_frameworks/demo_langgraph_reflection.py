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

class ReflectionState(TypedDict):
    """
    Shared state for the LangGraph reflection workflow.

    Each node reads this state and returns partial updates.
    LangGraph merges those updates into the global state.
    """
    question: str
    current_answer: str
    critique: Dict[str, Any]
    is_good_enough: bool
    revision_count: int
    max_revisions: int
    final_answer: str


# =========================
# 2. Helper: JSON extraction
# =========================

def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract JSON from model output.

    The critique node asks the model to return structured JSON feedback.
    This helper makes parsing slightly more robust.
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
# 3. Node 1: Draft
# =========================

def draft_node(state: ReflectionState) -> Dict[str, Any]:
    """
    Generate the first draft answer.
    """
    llm = LLMClient()

    system_message = """
你是一个 AI Agent 教学助手。

请先生成一个面向初学者的回答初稿。

要求：
- 用中文回答。
- 结构清楚。
- 不要太长。
- 可以使用小标题。
"""

    answer = llm.chat(
        user_message=state["question"],
        system_message=system_message,
        temperature=0.3,
    )

    print("\n[draft_node]")
    print(answer)

    return {
        "current_answer": answer,
        "revision_count": 0,
    }


# =========================
# 4. Node 2: Critique
# =========================

def critique_node(state: ReflectionState) -> Dict[str, Any]:
    """
    Critique the current answer and decide whether it is good enough.
    """
    llm = LLMClient()

    system_message = """
你是一个严格的 AI Agent 答案审查器。

你需要判断当前答案是否适合初学者学习。

请从以下维度审查：
1. 是否回答了用户问题。
2. 概念是否准确。
3. 结构是否清楚。
4. 是否有对比或例子。
5. 是否遗漏关键点。
6. 是否需要继续修改。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "score": 1 到 10 的整数,
  "is_good_enough": true 或 false,
  "strengths": ["优点1", "优点2"],
  "weaknesses": ["问题1", "问题2"],
  "revision_suggestions": ["修改建议1", "修改建议2"]
}

判断标准：
- 如果 score >= 8，并且没有明显遗漏，则 is_good_enough=true。
- 否则 is_good_enough=false。
"""

    user_message = json.dumps(
        {
            "question": state["question"],
            "current_answer": state["current_answer"],
            "revision_count": state["revision_count"],
        },
        ensure_ascii=False,
        indent=2,
    )

    raw_output = llm.chat(
        user_message=user_message,
        system_message=system_message,
        temperature=0.0,
    )

    print("\n[critique_node raw output]")
    print(raw_output)

    critique = extract_json(raw_output)

    return {
        "critique": critique,
        "is_good_enough": bool(critique.get("is_good_enough", False)),
    }


# =========================
# 5. Conditional Edge
# =========================

def route_after_critique(state: ReflectionState) -> str:
    """
    Route after critique_node.

    If the answer is good enough, finalize.
    If the maximum number of revisions has been reached, finalize anyway.
    Otherwise, revise and critique again.
    """
    if state["is_good_enough"]:
        return "finalize"

    if state["revision_count"] >= state["max_revisions"]:
        return "finalize"

    return "revise"


# =========================
# 6. Node 3: Revise
# =========================

def revise_node(state: ReflectionState) -> Dict[str, Any]:
    """
    Revise the current answer based on critique feedback.
    """
    llm = LLMClient()

    system_message = """
你是一个 AI Agent 教学助手。

你会收到：
1. 用户原始问题
2. 当前答案
3. 审查反馈

请根据反馈修改答案。

要求：
- 用中文回答。
- 面向初学者。
- 结构更清楚。
- 修正不准确或含糊的地方。
- 补上遗漏点。
- 不要提到“审查器”或“反馈指出”。
"""

    user_message = json.dumps(
        {
            "question": state["question"],
            "current_answer": state["current_answer"],
            "critique": state["critique"],
        },
        ensure_ascii=False,
        indent=2,
    )

    revised_answer = llm.chat(
        user_message=user_message,
        system_message=system_message,
        temperature=0.0,
    )

    new_revision_count = state["revision_count"] + 1

    print("\n[revise_node]")
    print(f"revision_count: {new_revision_count}")
    print(revised_answer)

    return {
        "current_answer": revised_answer,
        "revision_count": new_revision_count,
    }


# =========================
# 7. Node 4: Finalize
# =========================

def finalize_node(state: ReflectionState) -> Dict[str, Any]:
    """
    Finalize the current answer.

    This node does not call the LLM.
    It simply copies current_answer to final_answer.
    """
    print("\n[finalize_node]")
    print("Finalizing answer...")

    return {
        "final_answer": state["current_answer"],
    }


# =========================
# 8. Build Graph
# =========================

def build_reflection_graph():
    """
    Build and compile a LangGraph reflection workflow.

    Graph structure:

        draft
          ↓
        critique
          ├── finalize → END
          └── revise → critique
    """
    workflow = StateGraph(ReflectionState)

    workflow.add_node("draft", draft_node)
    workflow.add_node("critique", critique_node)
    workflow.add_node("revise", revise_node)
    workflow.add_node("finalize", finalize_node)

    workflow.set_entry_point("draft")

    workflow.add_edge("draft", "critique")

    workflow.add_conditional_edges(
        "critique",
        route_after_critique,
        {
            "revise": "revise",
            "finalize": "finalize",
        },
    )

    workflow.add_edge("revise", "critique")
    workflow.add_edge("finalize", END)

    app = workflow.compile()

    return app


# =========================
# 9. Run Demo
# =========================

def main():
    app = build_reflection_graph()

    question = (
        "请面向初学者解释 ReAct、Plan-and-Solve 和 Reflection "
        "这三种 Agent 范式的区别，并说明它们分别适合什么场景。"
    )

    initial_state: ReflectionState = {
        "question": question,
        "current_answer": "",
        "critique": {},
        "is_good_enough": False,
        "revision_count": 0,
        "max_revisions": 2,
        "final_answer": "",
    }

    result = app.invoke(
        initial_state,
        config={"recursion_limit": 10},
    )

    print("\n" + "=" * 80)
    print("Final Answer")
    print("=" * 80)
    print(result["final_answer"])

    print("\n" + "=" * 80)
    print("Final State Summary")
    print("=" * 80)
    print(f"revision_count: {result['revision_count']}")
    print(f"is_good_enough: {result['is_good_enough']}")
    print("critique:")
    print(json.dumps(result["critique"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()