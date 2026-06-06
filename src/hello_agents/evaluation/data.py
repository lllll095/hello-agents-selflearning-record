"""
Evaluation data structures for HelloAgents.

This module defines:
- EvalCase
- MetricResult
- EvalResult
- EvalSummary
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional
import uuid


@dataclass
class EvalCase:
    """
    One evaluation case.

    It describes a task and optional expectations.

    Examples:
    - expected_keywords:
        Words or phrases expected in the final answer.

    - required_tools:
        Tools expected to be used, such as paper_rag, mcp, anp.

    - task_type:
        A label such as paper_qa, mcp_config, memory_lookup.
    """

    task: str
    case_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    task_type: str = "general"

    expected_keywords: List[str] = field(default_factory=list)
    required_tools: List[str] = field(default_factory=list)

    min_reward: Optional[float] = None
    max_latency_seconds: Optional[float] = None

    metadata: Dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalCase":
        return cls(
            case_id=data.get("case_id", str(uuid.uuid4())),
            task=data.get("task", ""),
            task_type=data.get("task_type", "general"),
            expected_keywords=data.get("expected_keywords", []),
            required_tools=data.get("required_tools", []),
            min_reward=data.get("min_reward"),
            max_latency_seconds=data.get("max_latency_seconds"),
            metadata=data.get("metadata", {}),
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "task": self.task,
            "task_type": self.task_type,
            "expected_keywords": self.expected_keywords,
            "required_tools": self.required_tools,
            "min_reward": self.min_reward,
            "max_latency_seconds": self.max_latency_seconds,
            "metadata": self.metadata,
        }


@dataclass
class MetricResult:
    """
    One metric result for one evaluation case.
    """

    metric_name: str
    score: float
    passed: bool
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "score": self.score,
            "passed": self.passed,
            "details": self.details,
        }


@dataclass
class EvalResult:
    """
    Evaluation result for one case.
    """

    case: EvalCase
    answer: str
    metric_results: List[MetricResult]

    success: bool = True
    error: Optional[str] = None
    latency_seconds: float = 0.0

    trajectory_id: Optional[str] = None
    reward: Optional[float] = None
    used_tools: List[str] = field(default_factory=list)

    created_at: datetime = field(default_factory=datetime.now)

    @property
    def average_score(self) -> float:
        if not self.metric_results:
            return 0.0

        return sum(item.score for item in self.metric_results) / len(self.metric_results)

    @property
    def passed(self) -> bool:
        if not self.success:
            return False

        return all(item.passed for item in self.metric_results)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case": self.case.to_dict(),
            "answer": self.answer,
            "metric_results": [
                item.to_dict()
                for item in self.metric_results
            ],
            "success": self.success,
            "error": self.error,
            "latency_seconds": self.latency_seconds,
            "trajectory_id": self.trajectory_id,
            "reward": self.reward,
            "used_tools": self.used_tools,
            "average_score": self.average_score,
            "passed": self.passed,
            "created_at": self.created_at.isoformat(),
        }


@dataclass
class EvalSummary:
    """
    Summary of a full evaluation run.
    """

    results: List[EvalResult]
    run_id: str = field(default_factory=lambda: str(uuid.uuid4()))
    created_at: datetime = field(default_factory=datetime.now)
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def total_cases(self) -> int:
        return len(self.results)

    @property
    def passed_cases(self) -> int:
        return sum(1 for result in self.results if result.passed)

    @property
    def pass_rate(self) -> float:
        if self.total_cases == 0:
            return 0.0

        return self.passed_cases / self.total_cases

    @property
    def average_score(self) -> float:
        if not self.results:
            return 0.0

        return sum(result.average_score for result in self.results) / len(self.results)

    @property
    def average_latency(self) -> float:
        if not self.results:
            return 0.0

        return sum(result.latency_seconds for result in self.results) / len(self.results)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_id": self.run_id,
            "created_at": self.created_at.isoformat(),
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": self.pass_rate,
            "average_score": self.average_score,
            "average_latency": self.average_latency,
            "metadata": self.metadata,
            "results": [
                result.to_dict()
                for result in self.results
            ],
        }