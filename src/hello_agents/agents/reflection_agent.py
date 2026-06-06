"""
ReflectionAgent implementation.

ReflectionAgent follows the pattern:

Draft -> Critique -> Refine
"""

import json
import re
from typing import Any, Dict, Optional

from src.hello_agents.core.agent import Agent
from src.hello_agents.core.config import AgentConfig
from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.core.message import Message


def extract_json(text: str) -> Dict[str, Any]:
    """
    Extract JSON from LLM output.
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


class ReflectionAgent(Agent):
    """
    An agent that improves its answer through self-critique.

    Pipeline:
    1. Generate a draft answer.
    2. Critique the draft.
    3. Refine the answer based on critique.
    """

    def __init__(
        self,
        llm: Optional[HelloAgentsLLM] = None,
        config: Optional[AgentConfig] = None,
    ):
        if config is None:
            config = AgentConfig(
                name="reflection_agent",
                description="An agent that generates, critiques, and refines answers.",
                system_prompt="你是一个擅长解释 AI Agent 概念的教学助手。",
                max_steps=3,
                verbose=True,
            )

        super().__init__(llm=llm, config=config)

    def generate_draft(self, user_input: str) -> str:
        """
        Stage 1: Generate the first draft.
        """
        system_message = """
你是一个 AI Agent 教学助手。

请先生成一个清楚但不必完美的初稿答案。

要求：
- 用中文回答。
- 面向初学者。
- 结构清楚。
- 不要太长。
"""

        response = self.llm.generate(
            user_message=user_input,
            system_message=system_message,
            temperature=0.3,
        )

        return response

    def critique(self, user_input: str, draft: str) -> Dict[str, Any]:
        """
        Stage 2: Critique the draft answer.
        """
        system_message = """
你是一个严格的答案审查器。

你需要审查一个初稿答案是否适合初学者学习 AI Agent。

请从以下维度检查：
1. 是否回答了用户问题。
2. 概念是否清楚。
3. 结构是否清楚。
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

        user_message = json.dumps(
            {
                "question": user_input,
                "draft_answer": draft,
            },
            ensure_ascii=False,
            indent=2,
        )

        raw_output = self.llm.generate(
            user_message=user_message,
            system_message=system_message,
            temperature=0.0,
        )

        if self.config.verbose:
            print("\n[ReflectionAgent Raw Critique]")
            print(raw_output)

        return extract_json(raw_output)

    def refine(self, user_input: str, draft: str, critique: Dict[str, Any]) -> str:
        """
        Stage 3: Refine the draft based on critique.
        """
        system_message = """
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

        user_message = json.dumps(
            {
                "question": user_input,
                "draft_answer": draft,
                "critique": critique,
            },
            ensure_ascii=False,
            indent=2,
        )

        final_answer = self.llm.generate(
            user_message=user_message,
            system_message=system_message,
            temperature=0.0,
        )

        return final_answer

    def run(self, user_input: str) -> str:
        """
        Run the full Reflection pipeline.
        """
        if self.config.verbose:
            print("\n========== ReflectionAgent: Draft ==========")

        draft = self.generate_draft(user_input)

        if self.config.verbose:
            print(draft)
            print("\n========== ReflectionAgent: Critique ==========")

        critique = self.critique(user_input, draft)

        if self.config.verbose:
            print(json.dumps(critique, ensure_ascii=False, indent=2))
            print("\n========== ReflectionAgent: Refine ==========")

        final_answer = self.refine(user_input, draft, critique)

        if self.config.verbose:
            print(final_answer)

        self.add_message(Message.user(user_input))
        self.add_message(
            Message.assistant(
                final_answer,
                metadata={
                    "agent": self.name,
                    "draft": draft,
                    "critique": critique,
                },
            )
        )

        return final_answer