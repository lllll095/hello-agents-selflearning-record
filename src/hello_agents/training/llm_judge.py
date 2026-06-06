"""
LLM-as-Judge reward for HelloAgents Agentic-RL.

This module provides an optional LLM-based trajectory judge.

It evaluates one AgentTrajectory on several dimensions:
- task completion
- answer correctness
- tool use rationality
- evidence use
- clarity

Then it can be mixed with the rule-based reward.
"""

import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Optional

from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.training.data import AgentTrajectory
from src.hello_agents.training.reward import (
    BaseRewardFunction,
    RewardResult,
    RuleBasedAgentReward,
)


@dataclass
class LLMJudgeConfig:
    """
    Configuration for LLM-as-Judge reward.
    """

    model_temperature: float = 0.0
    max_observation_chars: int = 2500
    max_answer_chars: int = 2500

    default_score_on_failure: float = 0.5

    rule_weight: float = 0.6
    judge_weight: float = 0.4


@dataclass
class LLMJudgeDimensionScore:
    """
    One dimension score from LLM judge.
    """

    score: float
    reason: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "score": self.score,
            "reason": self.reason,
        }


@dataclass
class LLMJudgeResult:
    """
    Structured LLM judge result.
    """

    task_completion: LLMJudgeDimensionScore
    answer_correctness: LLMJudgeDimensionScore
    tool_use_rationality: LLMJudgeDimensionScore
    evidence_use: LLMJudgeDimensionScore
    clarity: LLMJudgeDimensionScore
    overall_score: float
    overall_reason: str = ""
    raw_output: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "task_completion": self.task_completion.to_dict(),
            "answer_correctness": self.answer_correctness.to_dict(),
            "tool_use_rationality": self.tool_use_rationality.to_dict(),
            "evidence_use": self.evidence_use.to_dict(),
            "clarity": self.clarity.to_dict(),
            "overall_score": self.overall_score,
            "overall_reason": self.overall_reason,
            "raw_output": self.raw_output,
        }


class LLMJudgeReward(BaseRewardFunction):
    """
    LLM-as-Judge reward function.

    It asks an LLM to evaluate the trajectory and return a JSON score.
    """

    def __init__(
        self,
        llm: Optional[HelloAgentsLLM] = None,
        config: Optional[LLMJudgeConfig] = None,
    ):
        self.llm = llm or HelloAgentsLLM()
        self.config = config or LLMJudgeConfig()

    # ------------------------------------------------------------------
    # Prompt building
    # ------------------------------------------------------------------

    def _trajectory_to_judge_text(self, trajectory: AgentTrajectory) -> str:
        """
        Render trajectory into compact judge input.
        """
        lines = []

        lines.append("## User Task")
        lines.append(trajectory.task)

        lines.append("")
        lines.append("## Agent Steps")

        if not trajectory.steps:
            lines.append("No parsed tool steps.")
        else:
            for index, step in enumerate(trajectory.steps, start=1):
                lines.append("")
                lines.append(f"### Step {index}")
                lines.append(f"Thought: {step.thought}")
                lines.append(f"Action: {step.action}")
                lines.append(f"Action Input: {step.action_input}")
                lines.append(f"Success: {step.success}")
                if step.error:
                    lines.append(f"Error: {step.error}")

                observation = step.observation or ""
                if len(observation) > self.config.max_observation_chars:
                    observation = (
                        observation[: self.config.max_observation_chars]
                        + "\n[Observation truncated.]"
                    )

                lines.append("Observation:")
                lines.append(observation)

        final_answer = trajectory.final_answer or ""
        if len(final_answer) > self.config.max_answer_chars:
            final_answer = (
                final_answer[: self.config.max_answer_chars]
                + "\n[Final answer truncated.]"
            )

        lines.append("")
        lines.append("## Final Answer")
        lines.append(final_answer)

        return "\n".join(lines)

    def _build_system_prompt(self) -> str:
        """
        Build judge system prompt.
        """
        return """
你是一个严格但公平的 Agent 轨迹评审器。

你需要评价一个 Agent 在给定任务上的表现。你会看到：
1. 用户任务
2. Agent 的 Thought / Action / Action Input / Observation 轨迹
3. Agent 的最终回答

请从以下 5 个维度打分，每个维度分数范围是 0 到 1：

1. task_completion
   Agent 是否完成了用户任务。

2. answer_correctness
   最终答案是否正确、可信，没有明显胡编乱造。

3. tool_use_rationality
   工具选择和调用是否合理。
   如果任务不需要工具，没用工具也可以给高分。
   如果任务明显需要工具但没有用，应降低分数。

4. evidence_use
   对论文、RAG、搜索、文件等需要证据的任务，是否基于工具返回结果回答。
   如果任务不需要证据，可以给中高分。

5. clarity
   回答是否清楚、结构化、适合用户理解。

你必须只输出 JSON，不要输出 Markdown，不要输出额外解释。

JSON 格式必须是：

{
  "task_completion": {"score": 0.0, "reason": "..."},
  "answer_correctness": {"score": 0.0, "reason": "..."},
  "tool_use_rationality": {"score": 0.0, "reason": "..."},
  "evidence_use": {"score": 0.0, "reason": "..."},
  "clarity": {"score": 0.0, "reason": "..."},
  "overall_score": 0.0,
  "overall_reason": "..."
}

overall_score 也必须在 0 到 1 之间。
不要因为回答很长就自动给高分，要看是否真正完成任务。
不要奖励编造的证据。
""".strip()

    # ------------------------------------------------------------------
    # Parsing
    # ------------------------------------------------------------------

    @staticmethod
    def _clip_score(value: Any) -> float:
        """
        Convert score to float and clip to [0, 1].
        """
        try:
            score = float(value)
        except Exception:
            score = 0.5

        return max(0.0, min(1.0, score))

    @staticmethod
    def _extract_json(text: str) -> Dict[str, Any]:
        """
        Extract JSON object from model output.
        """
        text = text.strip()

        try:
            return json.loads(text)
        except json.JSONDecodeError:
            pass

        match = re.search(r"\{.*\}", text, flags=re.DOTALL)
        if not match:
            raise ValueError("No JSON object found in judge output.")

        return json.loads(match.group(0))

    def _dimension_from_dict(
        self,
        data: Dict[str, Any],
        key: str,
    ) -> LLMJudgeDimensionScore:
        """
        Parse one dimension score.
        """
        value = data.get(key, {})

        if not isinstance(value, dict):
            return LLMJudgeDimensionScore(
                score=self.config.default_score_on_failure,
                reason="Invalid dimension format.",
            )

        return LLMJudgeDimensionScore(
            score=self._clip_score(value.get("score", self.config.default_score_on_failure)),
            reason=str(value.get("reason", "")),
        )

    def _parse_result(self, raw_output: str) -> LLMJudgeResult:
        """
        Parse LLM judge output.
        """
        data = self._extract_json(raw_output)

        return LLMJudgeResult(
            task_completion=self._dimension_from_dict(data, "task_completion"),
            answer_correctness=self._dimension_from_dict(data, "answer_correctness"),
            tool_use_rationality=self._dimension_from_dict(data, "tool_use_rationality"),
            evidence_use=self._dimension_from_dict(data, "evidence_use"),
            clarity=self._dimension_from_dict(data, "clarity"),
            overall_score=self._clip_score(data.get("overall_score", self.config.default_score_on_failure)),
            overall_reason=str(data.get("overall_reason", "")),
            raw_output=raw_output,
        )

    # ------------------------------------------------------------------
    # Scoring
    # ------------------------------------------------------------------

    def judge(self, trajectory: AgentTrajectory) -> LLMJudgeResult:
        """
        Run LLM judge on one trajectory.
        """
        system_prompt = self._build_system_prompt()
        user_message = self._trajectory_to_judge_text(trajectory)

        raw_output = self.llm.generate(
            user_message=user_message,
            system_message=system_prompt,
            temperature=self.config.model_temperature,
        )

        return self._parse_result(raw_output)

    def score(self, trajectory: AgentTrajectory) -> RewardResult:
        """
        Score one trajectory using LLM judge.
        """
        try:
            judge_result = self.judge(trajectory)

            return RewardResult(
                score=judge_result.overall_score,
                details={
                    "reward_type": "llm_judge",
                    "judge": judge_result.to_dict(),
                },
            ).clip(0.0, 1.0)

        except Exception as e:
            return RewardResult(
                score=self.config.default_score_on_failure,
                details={
                    "reward_type": "llm_judge",
                    "judge_failed": True,
                    "error": str(e),
                },
            ).clip(0.0, 1.0)


class HybridRuleLLMJudgeReward(BaseRewardFunction):
    """
    Hybrid reward:

        final_score = rule_score * rule_weight + judge_score * judge_weight

    This keeps rule-based reward stable while adding semantic judgment.
    """

    def __init__(
        self,
        rule_reward: Optional[BaseRewardFunction] = None,
        judge_reward: Optional[LLMJudgeReward] = None,
        config: Optional[LLMJudgeConfig] = None,
    ):
        self.config = config or LLMJudgeConfig()
        self.rule_reward = rule_reward or RuleBasedAgentReward()
        self.judge_reward = judge_reward or LLMJudgeReward(config=self.config)

    def score(self, trajectory: AgentTrajectory) -> RewardResult:
        """
        Score one trajectory using hybrid reward.
        """
        rule_result = self.rule_reward.score(trajectory)
        judge_result = self.judge_reward.score(trajectory)

        rule_weight = self.config.rule_weight
        judge_weight = self.config.judge_weight
        total_weight = rule_weight + judge_weight

        if total_weight <= 0:
            final_score = 0.0
        else:
            final_score = (
                rule_result.score * rule_weight
                + judge_result.score * judge_weight
            ) / total_weight

        return RewardResult(
            score=final_score,
            details={
                "reward_type": "hybrid_rule_llm_judge",
                "rule_weight": rule_weight,
                "judge_weight": judge_weight,
                "rule_score": rule_result.score,
                "judge_score": judge_result.score,
                "rule_details": rule_result.details,
                "judge_details": judge_result.details,
            },
        ).clip(0.0, 1.0)