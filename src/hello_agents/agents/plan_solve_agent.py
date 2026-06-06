"""
PlanAndSolveAgent implementation.

PlanAndSolveAgent follows the pattern:

Plan -> Execute Steps -> Synthesize
"""

import json
import re
from typing import Any, Dict, List, Optional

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


class PlanAndSolveAgent(Agent):
    """
    An agent that first plans and then solves step by step.

    Pipeline:
    1. Generate a structured plan.
    2. Solve each step.
    3. Synthesize the final answer.
    """

    def __init__(
        self,
        llm: Optional[HelloAgentsLLM] = None,
        config: Optional[AgentConfig] = None,
    ):
        if config is None:
            config = AgentConfig(
                name="plan_and_solve_agent",
                description="An agent that plans first and then solves step by step.",
                system_prompt="你是一个擅长任务规划和分步解决问题的 Agent。",
                max_steps=6,
                verbose=True,
            )

        super().__init__(llm=llm, config=config)

    def generate_plan(self, user_input: str) -> Dict[str, Any]:
        """
        Stage 1: Generate a structured plan.
        """
        system_message = """
你是一个 Plan-and-Solve Agent 的 Planner。

你的任务是把用户问题拆解成清晰的执行计划。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

输出格式：

{
  "goal": "用户想完成的总体目标",
  "steps": [
    {
      "step_id": 1,
      "description": "这一步要做什么",
      "expected_output": "这一步应该产出什么"
    }
  ]
}

规则：
- 步骤要清楚、可执行。
- 最后一步通常是综合前面结果。
- 不要把一个简单问题拆得过细。
"""

        raw_output = self.llm.generate(
            user_message=user_input,
            system_message=system_message,
            temperature=0.0,
        )

        if self.config.verbose:
            print("\n[PlanAndSolveAgent Raw Plan]")
            print(raw_output)

        return extract_json(raw_output)

    def solve_step(
        self,
        user_input: str,
        plan: Dict[str, Any],
        previous_results: List[Dict[str, Any]],
        step: Dict[str, Any],
    ) -> Dict[str, Any]:
        """
        Stage 2: Solve one step using the LLM.
        """
        system_message = """
你是一个 Plan-and-Solve Agent 的 Step Solver。

你会收到：
1. 用户原始问题
2. 总体计划
3. 之前步骤的结果
4. 当前步骤

你的任务是完成当前步骤。

要求：
- 用中文输出。
- 只完成当前步骤，不要提前写最终答案。
- 如果当前步骤依赖之前结果，请使用 previous_results。
"""

        user_message = json.dumps(
            {
                "question": user_input,
                "plan": plan,
                "previous_results": previous_results,
                "current_step": step,
            },
            ensure_ascii=False,
            indent=2,
        )

        result = self.llm.generate(
            user_message=user_message,
            system_message=system_message,
            temperature=0.0,
        )

        return {
            "step_id": step.get("step_id"),
            "description": step.get("description"),
            "result": result,
        }

    def synthesize(
        self,
        user_input: str,
        plan: Dict[str, Any],
        step_results: List[Dict[str, Any]],
    ) -> str:
        """
        Stage 3: Synthesize final answer.
        """
        system_message = """
你是一个 Plan-and-Solve Agent 的 Synthesizer。

你会收到：
1. 用户原始问题
2. 总体计划
3. 每一步执行结果

你的任务是生成最终答案。

要求：
- 用中文回答。
- 结构清楚。
- 不要编造没有出现在步骤结果里的内容。
- 如果某些步骤没有解决，要明确说明。
"""

        user_message = json.dumps(
            {
                "question": user_input,
                "plan": plan,
                "step_results": step_results,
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
        Run the full Plan-and-Solve pipeline.
        """
        if self.config.verbose:
            print("\n========== PlanAndSolveAgent: Plan ==========")

        plan = self.generate_plan(user_input)

        if self.config.verbose:
            print(json.dumps(plan, ensure_ascii=False, indent=2))
            print("\n========== PlanAndSolveAgent: Execute Steps ==========")

        step_results: List[Dict[str, Any]] = []

        for step in plan.get("steps", []):
            if len(step_results) >= self.config.max_steps:
                break

            if self.config.verbose:
                print(f"\n--- Solving Step {step.get('step_id')} ---")
                print(step.get("description"))

            step_result = self.solve_step(
                user_input=user_input,
                plan=plan,
                previous_results=step_results,
                step=step,
            )

            step_results.append(step_result)

            if self.config.verbose:
                print(step_result["result"])

        if self.config.verbose:
            print("\n========== PlanAndSolveAgent: Synthesize ==========")

        final_answer = self.synthesize(user_input, plan, step_results)

        if self.config.verbose:
            print(final_answer)

        self.add_message(Message.user(user_input))
        self.add_message(
            Message.assistant(
                final_answer,
                metadata={
                    "agent": self.name,
                    "plan": plan,
                    "step_results": step_results,
                },
            )
        )

        return final_answer