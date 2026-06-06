"""
Evaluation runner for HelloAgents.

This module runs evaluation cases against an Agent application.
"""

import time
from typing import List

from src.hello_agents.evaluation.data import EvalCase, EvalResult, EvalSummary
from src.hello_agents.evaluation.metrics import BaseMetric, default_metrics


class EvaluationRunner:
    """
    Run evaluation cases against an app.

    The app is expected to expose:
    - ask(user_input: str) -> str
    - last_trajectory
    """

    def __init__(
        self,
        app,
        metrics: List[BaseMetric] | None = None,
    ):
        self.app = app
        self.metrics = metrics or default_metrics()

    def run_case(self, case: EvalCase) -> EvalResult:
        """
        Run one evaluation case.
        """
        start_time = time.time()

        try:
            answer = self.app.ask(case.task)
            latency_seconds = time.time() - start_time

            trajectory = getattr(self.app, "last_trajectory", None)

            metric_results = [
                metric.evaluate(
                    case=case,
                    answer=answer,
                    trajectory=trajectory,
                    latency_seconds=latency_seconds,
                )
                for metric in self.metrics
            ]

            trajectory_id = None
            reward = None
            used_tools = []

            if trajectory is not None:
                trajectory_id = trajectory.trajectory_id
                reward = trajectory.reward
                used_tools = trajectory.tool_names()

            return EvalResult(
                case=case,
                answer=answer,
                metric_results=metric_results,
                success=True,
                error=None,
                latency_seconds=latency_seconds,
                trajectory_id=trajectory_id,
                reward=reward,
                used_tools=used_tools,
            )

        except Exception as e:
            latency_seconds = time.time() - start_time

            return EvalResult(
                case=case,
                answer="",
                metric_results=[],
                success=False,
                error=str(e),
                latency_seconds=latency_seconds,
            )

    def run(self, cases: List[EvalCase]) -> EvalSummary:
        """
        Run all evaluation cases.
        """
        results = []

        for index, case in enumerate(cases, start=1):
            print("=" * 80)
            print(f"Eval case {index}/{len(cases)}")
            print("=" * 80)
            print(f"case_id: {case.case_id}")
            print(f"task_type: {case.task_type}")
            print(f"task: {case.task}")

            result = self.run_case(case)
            results.append(result)

            print(f"success: {result.success}")
            print(f"passed: {result.passed}")
            print(f"average_score: {result.average_score:.3f}")
            print(f"latency_seconds: {result.latency_seconds:.2f}")
            print(f"used_tools: {result.used_tools}")
            print(f"reward: {result.reward}")

        return EvalSummary(
            results=results,
            metadata={
                "app_class": self.app.__class__.__name__,
                "metric_names": [
                    metric.name
                    for metric in self.metrics
                ],
            },
        )