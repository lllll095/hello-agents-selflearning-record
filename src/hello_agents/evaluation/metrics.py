"""
Evaluation metrics for HelloAgents.

This module defines local metrics for Agent evaluation.

Compared with simple answer-only evaluation, Agent evaluation also checks:
- tool use
- tool success
- protocol use
- RAG evidence usage
- trajectory efficiency
- reward threshold
- latency
- optional LLM-as-Judge evaluation
"""

from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional

from src.hello_agents.evaluation.data import EvalCase, MetricResult
from src.hello_agents.training.data import AgentTrajectory
from src.hello_agents.training.llm_judge import LLMJudgeConfig, LLMJudgeReward


class BaseMetric(ABC):
    """
    Base class for evaluation metrics.
    """

    name: str = "base_metric"

    @abstractmethod
    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        raise NotImplementedError


class AnswerLengthMetric(BaseMetric):
    """
    Check whether final answer is non-empty and reasonably informative.
    """

    name = "answer_length"

    def __init__(self, min_chars: int = 30):
        self.min_chars = min_chars

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        length = len((answer or "").strip())

        if length >= self.min_chars:
            score = 1.0
            passed = True
        else:
            score = length / self.min_chars if self.min_chars > 0 else 0.0
            passed = False

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "answer_length": length,
                "min_chars": self.min_chars,
            },
        )


class KeywordCoverageMetric(BaseMetric):
    """
    Check whether expected keywords appear in the final answer.
    """

    name = "keyword_coverage"

    def __init__(self, pass_threshold: float = 0.6):
        self.pass_threshold = pass_threshold

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        expected_keywords = case.expected_keywords

        if not expected_keywords:
            return MetricResult(
                metric_name=self.name,
                score=1.0,
                passed=True,
                details={
                    "note": "No expected keywords configured.",
                },
            )

        answer_lower = (answer or "").lower()

        matched = [
            keyword
            for keyword in expected_keywords
            if keyword.lower() in answer_lower
        ]

        score = len(matched) / len(expected_keywords)
        passed = score >= self.pass_threshold

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "expected_keywords": expected_keywords,
                "matched_keywords": matched,
                "pass_threshold": self.pass_threshold,
            },
        )


class RequiredToolUseMetric(BaseMetric):
    """
    Check whether required tools were used.
    """

    name = "required_tool_use"

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        required_tools = case.required_tools

        if not required_tools:
            return MetricResult(
                metric_name=self.name,
                score=1.0,
                passed=True,
                details={
                    "note": "No required tools configured.",
                },
            )

        if trajectory is None:
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={
                    "required_tools": required_tools,
                    "used_tools": [],
                    "note": "No trajectory available.",
                },
            )

        used_tools = trajectory.tool_names()

        matched = [
            tool
            for tool in required_tools
            if tool in used_tools
        ]

        score = len(matched) / len(required_tools)
        passed = score >= 1.0

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "required_tools": required_tools,
                "used_tools": used_tools,
                "matched_tools": matched,
            },
        )


class ToolCallSuccessMetric(BaseMetric):
    """
    Check whether parsed tool calls succeeded.

    This metric focuses on trajectory execution quality.
    """

    name = "tool_call_success"

    def __init__(self, pass_threshold: float = 0.8):
        self.pass_threshold = pass_threshold

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        if trajectory is None:
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={
                    "note": "No trajectory available.",
                },
            )

        steps = trajectory.steps

        if not steps:
            # Some tasks may not need tools. Give neutral-high score.
            return MetricResult(
                metric_name=self.name,
                score=0.8,
                passed=True,
                details={
                    "tool_step_count": 0,
                    "note": "No tool steps parsed. This may be fine for non-tool tasks.",
                },
            )

        successful_steps = [
            step for step in steps
            if step.success
        ]

        failed_steps = [
            step for step in steps
            if not step.success
        ]

        score = len(successful_steps) / len(steps)
        passed = score >= self.pass_threshold

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "tool_step_count": len(steps),
                "successful_step_count": len(successful_steps),
                "failed_step_count": len(failed_steps),
                "failed_actions": [step.action for step in failed_steps],
                "pass_threshold": self.pass_threshold,
            },
        )


class ProtocolUseMetric(BaseMetric):
    """
    Check whether protocol tools match the task.

    It uses case.metadata["expected_protocols"] if provided.
    Otherwise it infers expected protocols from task_type and task text.
    """

    name = "protocol_use"

    PROTOCOL_TOOLS = ["mcp", "a2a", "anp"]

    def _infer_expected_protocols(self, case: EvalCase) -> List[str]:
        expected = case.metadata.get("expected_protocols")

        if expected:
            return list(expected)

        task_type = (case.task_type or "").lower()
        task = (case.task or "").lower()

        inferred = []

        if "mcp" in task_type or "mcp" in task:
            inferred.append("mcp")

        if "a2a" in task_type or "a2a" in task:
            inferred.append("a2a")

        if "anp" in task_type or "anp" in task:
            inferred.append("anp")

        if "自动找" in task or "路由" in task or "agent 网络" in task:
            inferred.append("anp")

        if "专家 agent" in task or "另一个 agent" in task:
            inferred.append("a2a")

        return sorted(set(inferred))

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        expected_protocols = self._infer_expected_protocols(case)

        if not expected_protocols:
            return MetricResult(
                metric_name=self.name,
                score=1.0,
                passed=True,
                details={
                    "note": "No expected protocol configured or inferred.",
                },
            )

        if trajectory is None:
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={
                    "expected_protocols": expected_protocols,
                    "used_protocols": [],
                    "note": "No trajectory available.",
                },
            )

        used_tools = trajectory.tool_names()
        used_protocols = [
            tool for tool in used_tools
            if tool in self.PROTOCOL_TOOLS
        ]

        matched = [
            protocol for protocol in expected_protocols
            if protocol in used_protocols
        ]

        score = len(matched) / len(expected_protocols)
        passed = score >= 1.0

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "expected_protocols": expected_protocols,
                "used_protocols": used_protocols,
                "matched_protocols": matched,
                "used_tools": used_tools,
            },
        )


class RAGEvidenceMetric(BaseMetric):
    """
    Evaluate whether RAG / paper tasks show evidence awareness.

    This is not a strict factual correctness metric.
    It checks whether the agent used evidence-oriented tools and answer markers.
    """

    name = "rag_evidence"

    EVIDENCE_MARKERS = [
        "根据",
        "依据",
        "论文",
        "论文库",
        "检索",
        "片段",
        "source",
        "retrieved",
        "evidence",
        "DetectGPT",
        "watermark",
    ]

    def _is_rag_case(self, case: EvalCase) -> bool:
        task_type = (case.task_type or "").lower()
        task = (case.task or "").lower()

        return any(
            keyword in task_type or keyword in task
            for keyword in ["rag", "paper", "论文", "detectgpt", "ai-generated"]
        )

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        if not self._is_rag_case(case):
            return MetricResult(
                metric_name=self.name,
                score=1.0,
                passed=True,
                details={
                    "note": "Not a RAG or paper case.",
                },
            )

        answer_lower = (answer or "").lower()

        matched_markers = [
            marker
            for marker in self.EVIDENCE_MARKERS
            if marker.lower() in answer_lower
        ]

        used_tools = trajectory.tool_names() if trajectory else []

        used_evidence_tool = any(
            tool in used_tools
            for tool in ["paper_rag", "a2a", "anp"]
        )

        score = 0.0

        if used_evidence_tool:
            score += 0.6

        if matched_markers:
            score += 0.4

        passed = score >= 0.6

        return MetricResult(
            metric_name=self.name,
            score=min(score, 1.0),
            passed=passed,
            details={
                "used_evidence_tool": used_evidence_tool,
                "used_tools": used_tools,
                "matched_evidence_markers": matched_markers,
            },
        )


class TrajectoryEfficiencyMetric(BaseMetric):
    """
    Check whether the trajectory used a reasonable number of steps.
    """

    name = "trajectory_efficiency"

    def __init__(
        self,
        ideal_max_steps: int = 4,
        hard_max_steps: int = 8,
    ):
        self.ideal_max_steps = ideal_max_steps
        self.hard_max_steps = hard_max_steps

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        if trajectory is None:
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={
                    "note": "No trajectory available.",
                },
            )

        step_count = len(trajectory.steps)

        if step_count <= self.ideal_max_steps:
            score = 1.0
            passed = True
        elif step_count <= self.hard_max_steps:
            score = 0.6
            passed = True
        else:
            score = max(0.0, self.hard_max_steps / step_count)
            passed = False

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "step_count": step_count,
                "ideal_max_steps": self.ideal_max_steps,
                "hard_max_steps": self.hard_max_steps,
            },
        )


class RewardThresholdMetric(BaseMetric):
    """
    Check whether trajectory reward reaches a threshold.
    """

    name = "reward_threshold"

    def __init__(self, default_min_reward: float = 0.6):
        self.default_min_reward = default_min_reward

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        min_reward = (
            case.min_reward
            if case.min_reward is not None
            else self.default_min_reward
        )

        if trajectory is None or trajectory.reward is None:
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={
                    "min_reward": min_reward,
                    "reward": None,
                    "note": "No reward available.",
                },
            )

        reward = trajectory.reward
        score = min(1.0, reward / min_reward) if min_reward > 0 else reward
        passed = reward >= min_reward

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "min_reward": min_reward,
                "reward": reward,
            },
        )


class LatencyMetric(BaseMetric):
    """
    Check whether the agent response is within latency budget.
    """

    name = "latency"

    def __init__(self, default_max_latency_seconds: float = 120.0):
        self.default_max_latency_seconds = default_max_latency_seconds

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        max_latency = (
            case.max_latency_seconds
            if case.max_latency_seconds is not None
            else self.default_max_latency_seconds
        )

        if latency_seconds <= max_latency:
            score = 1.0
            passed = True
        else:
            score = max(0.0, max_latency / latency_seconds)
            passed = False

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "latency_seconds": latency_seconds,
                "max_latency_seconds": max_latency,
            },
        )


class LLMJudgeEvalMetric(BaseMetric):
    """
    Optional LLM-as-Judge evaluation metric.

    This is slower and costs API calls, so it is not included by default.
    """

    name = "llm_judge_eval"

    def __init__(
        self,
        pass_threshold: float = 0.65,
        judge_config: Optional[LLMJudgeConfig] = None,
    ):
        self.pass_threshold = pass_threshold
        self.judge = LLMJudgeReward(config=judge_config or LLMJudgeConfig())

    def evaluate(
        self,
        case: EvalCase,
        answer: str,
        trajectory: AgentTrajectory | None,
        latency_seconds: float,
    ) -> MetricResult:
        if trajectory is None:
            return MetricResult(
                metric_name=self.name,
                score=0.0,
                passed=False,
                details={
                    "note": "No trajectory available.",
                },
            )

        judge_result = self.judge.score(trajectory)
        score = judge_result.score
        passed = score >= self.pass_threshold

        return MetricResult(
            metric_name=self.name,
            score=score,
            passed=passed,
            details={
                "pass_threshold": self.pass_threshold,
                "judge_details": judge_result.details,
            },
        )


def default_metrics(
    include_llm_judge: bool = False,
) -> List[BaseMetric]:
    """
    Default metric set for local PaperResearchAgentApp evaluation.
    """
    metrics: List[BaseMetric] = [
        AnswerLengthMetric(min_chars=30),
        KeywordCoverageMetric(pass_threshold=0.6),
        RequiredToolUseMetric(),
        ToolCallSuccessMetric(pass_threshold=0.8),
        ProtocolUseMetric(),
        RAGEvidenceMetric(),
        TrajectoryEfficiencyMetric(
            ideal_max_steps=4,
            hard_max_steps=8,
        ),
        RewardThresholdMetric(default_min_reward=0.6),
        LatencyMetric(default_max_latency_seconds=120.0),
    ]

    if include_llm_judge:
        metrics.append(
            LLMJudgeEvalMetric(pass_threshold=0.65)
        )

    return metrics