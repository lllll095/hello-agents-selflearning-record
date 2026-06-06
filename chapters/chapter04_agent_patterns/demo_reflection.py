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

    The reflection step asks the LLM to return structured feedback.
    This helper parses the feedback into a Python dictionary.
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
# 2. Prompts
# =========================

DRAFT_SYSTEM_PROMPT = """
你是一个 AI Agent 教学助手。

你的任务是先给出一个清楚但不必完美的初稿答案。

要求：
- 用中文回答。
- 面向初学者。
- 结构清楚。
- 不要太长。
"""


REFLECTION_SYSTEM_PROMPT = """
你是一个严格的答案审查器。

你需要审查一个初稿答案是否适合初学者学习 AI Agent。

请从以下维度检查：
1. 是否回答了用户问题。
2. 是否概念清楚。
3. 是否结构清楚。
4. 是否有具体例子。
5. 是否遗漏关键点。
6. 是否有表达含糊或可能误导的地方。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "overall_quality": "good / medium / poor",
  "strengths": ["优点1", "优点2"],
  "weaknesses": ["问题1", "问题2"],
  "missing_points": ["遗漏点1", "遗漏点2"],
  "revision_suggestions": ["修改建议1", "修改建议2"]
}
"""


REFINE_SYSTEM_PROMPT = """
你是一个 AI Agent 教学助手。

你会收到：
1. 用户原始问题
2. 初稿答案
3. 审查器给出的结构化反馈

你的任务是根据反馈改进初稿，生成最终答案。

要求：
- 用中文回答。
- 面向初学者。
- 结构清楚。
- 补上遗漏点。
- 修正含糊表达。
- 不要提到“根据反馈”或“审查器说”。
"""


# =========================
# 3. Stage 1: Draft
# =========================

def generate_draft(llm: LLMClient, question: str) -> str:
    """
    Generate the first draft answer.

    This stage simulates the model's initial response.
    It may be useful but not necessarily complete.
    """
    draft = llm.chat(
        user_message=question,
        system_message=DRAFT_SYSTEM_PROMPT,
        temperature=0.3,
    )

    return draft


# =========================
# 4. Stage 2: Reflection / Critique
# =========================

def reflect_on_answer(llm: LLMClient, question: str, draft: str) -> Dict[str, Any]:
    """
    Ask the LLM to critique the draft answer.

    The output is structured JSON so that the refinement stage can use it reliably.
    """
    user_message = json.dumps(
        {
            "question": question,
            "draft_answer": draft,
        },
        ensure_ascii=False,
        indent=2,
    )

    reflection_output = llm.chat(
        user_message=user_message,
        system_message=REFLECTION_SYSTEM_PROMPT,
        temperature=0.0,
    )

    print("\n[Raw Reflection Output]")
    print(reflection_output)

    reflection = extract_json(reflection_output)
    return reflection


# =========================
# 5. Stage 3: Refinement
# =========================

def refine_answer(
    llm: LLMClient,
    question: str,
    draft: str,
    reflection: Dict[str, Any],
) -> str:
    """
    Improve the draft answer based on structured reflection feedback.
    """
    user_message = json.dumps(
        {
            "question": question,
            "draft_answer": draft,
            "reflection_feedback": reflection,
        },
        ensure_ascii=False,
        indent=2,
    )

    final_answer = llm.chat(
        user_message=user_message,
        system_message=REFINE_SYSTEM_PROMPT,
        temperature=0.0,
    )

    return final_answer


# =========================
# 6. Reflection Agent
# =========================

def run_reflection_agent(question: str) -> str:
    """
    Run a minimal Reflection Agent.

    Pipeline:
    1. Generate a draft answer.
    2. Critique the draft answer.
    3. Refine the answer using the critique.
    """
    llm = LLMClient()

    print("\n" + "=" * 80)
    print("Stage 1: Generate Draft")
    print("=" * 80)

    draft = generate_draft(llm, question)

    print("\n[Draft Answer]")
    print(draft)

    print("\n" + "=" * 80)
    print("Stage 2: Reflect / Critique")
    print("=" * 80)

    reflection = reflect_on_answer(llm, question, draft)

    print("\n[Parsed Reflection]")
    print(json.dumps(reflection, ensure_ascii=False, indent=2))

    print("\n" + "=" * 80)
    print("Stage 3: Refine Answer")
    print("=" * 80)

    final_answer = refine_answer(llm, question, draft, reflection)

    print("\n[Final Answer]")
    print(final_answer)

    return final_answer


if __name__ == "__main__":
    question = (
        "请面向初学者解释 ReAct、Plan-and-Solve 和 Reflection "
        "这三种 Agent 范式的区别，并说明分别适合什么场景。"
    )

    run_reflection_agent(question)