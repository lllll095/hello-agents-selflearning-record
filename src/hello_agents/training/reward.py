"""
Reward functions for HelloAgents Agentic-RL.

This module provides modular reward functions for agent trajectories.

Compared with a simple single-score reward, this version uses multiple
reward components:

- final answer quality
- tool execution success
- task-tool matching
- evidence / source usage
- answer structure
- efficiency
- error penalty

The final reward is a weighted sum of component scores.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.hello_agents.training.data import AgentTrajectory


@dataclass
class RewardResult:
    """
    Reward score and detailed components.
    """

    score: float
    details: Dict[str, Any] = field(default_factory=dict)

    def clip(self, min_value: float = 0.0, max_value: float = 1.0) -> "RewardResult":
        """
        Clip reward score into a range.
        """
        self.score = max(min_value, min(max_value, self.score))
        return self


class BaseRewardFunction(ABC):
    """
    Abstract base class for reward functions.
    """

    @abstractmethod
    def score(self, trajectory: AgentTrajectory) -> RewardResult:
        """
        Score one trajectory.
        """
        raise NotImplementedError


class RewardComponent(ABC):
    """
    One component of a composite reward function.
    """

    name: str = "base_component"
    weight: float = 1.0

    def __init__(self, weight: float = 1.0):
        self.weight = weight

    @abstractmethod
    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        """
        Return a score in [0, 1] and component details.
        """
        raise NotImplementedError

    def score_weighted(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        """
        Return weighted score and details.
        """
        raw_score, details = self.score_component(trajectory)
        raw_score = max(0.0, min(1.0, raw_score))
        weighted_score = raw_score * self.weight

        return weighted_score, {
            "raw_score": raw_score,
            "weight": self.weight,
            "weighted_score": weighted_score,
            **details,
        }


class FinalAnswerQualityComponent(RewardComponent):
    """
    Reward a useful non-empty final answer.
    """

    name = "final_answer_quality"

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        answer = (trajectory.final_answer or "").strip()
        length = len(answer)

        if length == 0:
            score = 0.0
        elif length < 30:
            score = 0.2
        elif length < 120:
            score = 0.6
        else:
            score = 1.0

        return score, {
            "answer_length": length,
        }


class NoObviousFailureComponent(RewardComponent):
    """
    Penalize obvious failures in final answer or observations.
    """

    name = "no_obvious_failure"

    FAILURE_KEYWORDS = [
        "traceback",
        "error",
        "failed",
        "exception",
        "调用失败",
        "操作失败",
        "报错",
        "无法回答",
        "无法完成",
    ]

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        text_parts = [trajectory.final_answer or ""]

        for step in trajectory.steps:
            text_parts.append(step.observation or "")
            if step.error:
                text_parts.append(step.error)

        all_text = "\n".join(text_parts).lower()

        matched_keywords = [
            keyword
            for keyword in self.FAILURE_KEYWORDS
            if keyword.lower() in all_text
        ]

        if matched_keywords:
            score = 0.0
        else:
            score = 1.0

        return score, {
            "matched_failure_keywords": matched_keywords,
        }


class StructureComponent(RewardComponent):
    """
    Reward structured, readable answers.
    """

    name = "answer_structure"

    STRUCTURE_MARKERS = [
        "1.",
        "2.",
        "3.",
        "一、",
        "二、",
        "三、",
        "- ",
        "：",
        ":",
        "##",
        "**",
    ]

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        answer = trajectory.final_answer or ""

        matched_markers = [
            marker
            for marker in self.STRUCTURE_MARKERS
            if marker in answer
        ]

        if len(matched_markers) >= 3:
            score = 1.0
        elif len(matched_markers) == 2:
            score = 0.8
        elif len(matched_markers) == 1:
            score = 0.5
        else:
            score = 0.2

        return score, {
            "matched_structure_markers": matched_markers,
        }


class ToolExecutionComponent(RewardComponent):
    """
    Reward successful tool use when the agent uses tools.
    """

    name = "tool_execution"

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        if not trajectory.steps:
            return 0.5, {
                "tool_step_count": 0,
                "successful_step_count": 0,
                "note": "No tool step parsed. Neutral score.",
            }

        successful_steps = [
            step for step in trajectory.steps
            if step.success
        ]

        success_rate = len(successful_steps) / len(trajectory.steps)

        return success_rate, {
            "tool_step_count": len(trajectory.steps),
            "successful_step_count": len(successful_steps),
            "success_rate": success_rate,
        }


class TaskToolMatchComponent(RewardComponent):
    """
    Reward using tools that match the task intent.
    """

    name = "task_tool_match"

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        task = (trajectory.task or "").lower()
        tool_names = trajectory.tool_names()

        expected_tools: List[str] = []

        if any(word in task for word in ["论文", "paper", "rag", "detectgpt", "adadetectgpt"]):
            expected_tools.extend(["paper_rag", "a2a", "anp"])

        if any(word in task for word in ["记忆", "记住", "偏好", "学习进度", "memory"]):
            expected_tools.extend(["memory", "a2a", "anp"])

        if any(word in task for word in ["笔记", "保存", "记录", "note"]):
            expected_tools.extend(["note", "a2a", "anp"])

        if any(word in task for word in ["目录", "文件", "代码", "项目结构", "terminal"]):
            expected_tools.extend(["terminal", "mcp"])

        if any(word in task for word in ["mcp", "资源", "prompt", "配置"]):
            expected_tools.extend(["mcp"])

        if any(word in task for word in ["a2a", "专家 agent", "另一个 agent"]):
            expected_tools.extend(["a2a"])

        if any(word in task for word in ["anp", "自动找", "路由", "agent 网络"]):
            expected_tools.extend(["anp"])

        if any(word in task for word in ["计算", "calculator", "*", "+", "-", "/"]):
            expected_tools.extend(["calculator", "mcp"])

        expected_tools = sorted(set(expected_tools))

        if not expected_tools:
            return 0.8, {
                "expected_tools": expected_tools,
                "used_tools": tool_names,
                "note": "No obvious expected tool. High neutral score.",
            }

        matched_tools = [
            tool
            for tool in expected_tools
            if tool in tool_names
        ]

        if matched_tools:
            score = 1.0
        elif tool_names:
            score = 0.4
        else:
            score = 0.0

        return score, {
            "expected_tools": expected_tools,
            "used_tools": tool_names,
            "matched_tools": matched_tools,
        }


class EvidenceUseComponent(RewardComponent):
    """
    Reward evidence/source usage for RAG-style tasks.
    """

    name = "evidence_use"

    EVIDENCE_MARKERS = [
        "source",
        "retrieved",
        "observation",
        "根据",
        "依据",
        "检索",
        "片段",
        "论文库",
        "Retrieved Sources",
    ]

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        task = (trajectory.task or "").lower()
        answer = trajectory.final_answer or ""

        is_evidence_task = any(
            word in task
            for word in ["论文", "paper", "rag", "依据", "source", "detectgpt"]
        )

        if not is_evidence_task:
            return 0.8, {
                "is_evidence_task": False,
                "note": "Not an evidence-heavy task. High neutral score.",
            }

        matched_markers = [
            marker
            for marker in self.EVIDENCE_MARKERS
            if marker.lower() in answer.lower()
        ]

        used_evidence_tool = any(
            tool in trajectory.tool_names()
            for tool in ["paper_rag", "a2a", "anp"]
        )

        score = 0.0

        if used_evidence_tool:
            score += 0.6

        if matched_markers:
            score += 0.4

        return min(score, 1.0), {
            "is_evidence_task": True,
            "used_evidence_tool": used_evidence_tool,
            "matched_evidence_markers": matched_markers,
        }


class EfficiencyComponent(RewardComponent):
    """
    Reward solving the task without excessive tool steps.
    """

    name = "efficiency"

    def score_component(self, trajectory: AgentTrajectory) -> tuple[float, Dict[str, Any]]:
        step_count = len(trajectory.steps)

        if step_count == 0:
            score = 0.7
        elif step_count <= 3:
            score = 1.0
        elif step_count <= 6:
            score = 0.7
        elif step_count <= 10:
            score = 0.4
        else:
            score = 0.1

        return score, {
            "step_count": step_count,
        }


class CompositeAgentReward(BaseRewardFunction):
    """
    Weighted composite reward for Agent trajectories.
    """

    def __init__(self, components: List[RewardComponent] | None = None):
        self.components = components or [
            FinalAnswerQualityComponent(weight=0.20),
            NoObviousFailureComponent(weight=0.20),
            StructureComponent(weight=0.15),
            ToolExecutionComponent(weight=0.15),
            TaskToolMatchComponent(weight=0.15),
            EvidenceUseComponent(weight=0.10),
            EfficiencyComponent(weight=0.05),
        ]

    def score(self, trajectory: AgentTrajectory) -> RewardResult:
        total_score = 0.0
        details: Dict[str, Any] = {
            "components": {},
        }

        total_weight = sum(component.weight for component in self.components)

        for component in self.components:
            weighted_score, component_details = component.score_weighted(trajectory)
            total_score += weighted_score
            details["components"][component.name] = component_details

        if total_weight > 0:
            normalized_score = total_score / total_weight
        else:
            normalized_score = 0.0

        details["total_weight"] = total_weight
        details["raw_weighted_sum"] = total_score
        details["normalized_score"] = normalized_score

        return RewardResult(
            score=normalized_score,
            details=details,
        ).clip(0.0, 1.0)


class RuleBasedAgentReward(CompositeAgentReward):
    """
    Backward-compatible name for the default composite rule-based reward.

    Existing code that imports RuleBasedAgentReward will continue to work.
    """

    pass