"""
Benchmark suite and run comparison utilities for HelloAgents.

This module helps manage:
- evaluation suites
- evaluation run summaries
- comparison across different runs

A run can be:
- different Agent version
- different temperature
- different prompt
- different tool policy
- different model backend
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional

from src.hello_agents.evaluation.data import EvalCase


@dataclass
class EvalSuite:
    """
    A named benchmark suite.

    A suite is a collection of EvalCase objects.
    """

    name: str
    description: str = ""
    cases: List[EvalCase] = field(default_factory=list)
    metadata: Dict[str, Any] = field(default_factory=dict)

    def add_case(self, case: EvalCase) -> None:
        """
        Add one eval case.
        """
        self.cases.append(case)

    def filter_by_task_type(self, task_type: str) -> "EvalSuite":
        """
        Return a new suite containing only one task_type.
        """
        filtered_cases = [
            case for case in self.cases
            if case.task_type == task_type
        ]

        return EvalSuite(
            name=f"{self.name}_{task_type}",
            description=f"Filtered from {self.name} by task_type={task_type}",
            cases=filtered_cases,
            metadata={
                **self.metadata,
                "filtered_task_type": task_type,
            },
        )

    def to_dict(self) -> Dict[str, Any]:
        """
        Convert suite to dictionary.
        """
        return {
            "name": self.name,
            "description": self.description,
            "metadata": self.metadata,
            "cases": [
                case.to_dict()
                for case in self.cases
            ],
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "EvalSuite":
        """
        Build suite from dictionary.
        """
        return cls(
            name=data.get("name", "unnamed_suite"),
            description=data.get("description", ""),
            metadata=data.get("metadata", {}),
            cases=[
                EvalCase.from_dict(item)
                for item in data.get("cases", [])
            ],
        )

    def save(self, path: str | Path) -> Path:
        """
        Save suite to JSON file.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)

        path.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return path

    @classmethod
    def load(cls, path: str | Path) -> "EvalSuite":
        """
        Load suite from JSON file.
        """
        path = Path(path)

        data = json.loads(
            path.read_text(encoding="utf-8")
        )

        # Backward compatibility:
        # Old eval_cases.json may be a plain list[case].
        if isinstance(data, list):
            return cls(
                name=path.stem,
                description="Loaded from legacy eval_cases list.",
                cases=[
                    EvalCase.from_dict(item)
                    for item in data
                ],
            )

        return cls.from_dict(data)


@dataclass
class EvalRunSummary:
    """
    Compact summary of one evaluation run.
    """

    run_name: str
    result_path: str

    total_cases: int
    passed_cases: int
    pass_rate: float
    average_score: float
    average_latency: float

    metric_average_scores: Dict[str, float] = field(default_factory=dict)
    metric_pass_rates: Dict[str, float] = field(default_factory=dict)
    task_type_pass_rates: Dict[str, float] = field(default_factory=dict)

    metadata: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "run_name": self.run_name,
            "result_path": self.result_path,
            "total_cases": self.total_cases,
            "passed_cases": self.passed_cases,
            "pass_rate": self.pass_rate,
            "average_score": self.average_score,
            "average_latency": self.average_latency,
            "metric_average_scores": self.metric_average_scores,
            "metric_pass_rates": self.metric_pass_rates,
            "task_type_pass_rates": self.task_type_pass_rates,
            "metadata": self.metadata,
        }


@dataclass
class EvalComparison:
    """
    Comparison across multiple evaluation runs.
    """

    runs: List[EvalRunSummary]
    baseline_run_name: Optional[str] = None

    def best_run_by_average_score(self) -> Optional[EvalRunSummary]:
        if not self.runs:
            return None

        return max(self.runs, key=lambda run: run.average_score)

    def best_run_by_pass_rate(self) -> Optional[EvalRunSummary]:
        if not self.runs:
            return None

        return max(self.runs, key=lambda run: run.pass_rate)

    def get_baseline(self) -> Optional[EvalRunSummary]:
        if not self.baseline_run_name:
            return self.runs[0] if self.runs else None

        for run in self.runs:
            if run.run_name == self.baseline_run_name:
                return run

        return None

    def to_dict(self) -> Dict[str, Any]:
        best_score_run = self.best_run_by_average_score()
        best_pass_run = self.best_run_by_pass_rate()
        baseline = self.get_baseline()

        return {
            "baseline_run_name": baseline.run_name if baseline else None,
            "best_run_by_average_score": best_score_run.run_name if best_score_run else None,
            "best_run_by_pass_rate": best_pass_run.run_name if best_pass_run else None,
            "runs": [
                run.to_dict()
                for run in self.runs
            ],
        }


def load_eval_results(path: str | Path) -> Dict[str, Any]:
    """
    Load eval_results.json.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Eval result file does not exist: {path}")

    return json.loads(
        path.read_text(encoding="utf-8")
    )


def _safe_average(values: List[float]) -> float:
    if not values:
        return 0.0

    return sum(values) / len(values)


def summarize_eval_run(
    result_path: str | Path,
    run_name: Optional[str] = None,
) -> EvalRunSummary:
    """
    Build compact summary from eval_results.json.
    """
    result_path = Path(result_path)
    data = load_eval_results(result_path)

    metadata = data.get("metadata", {})

    if run_name is None:
        run_name = metadata.get("run_name") or result_path.parent.name

    results = data.get("results", [])

    metric_scores: Dict[str, List[float]] = {}
    metric_passes: Dict[str, List[bool]] = {}
    task_type_passes: Dict[str, List[bool]] = {}

    for result in results:
        task_type = result.get("case", {}).get("task_type", "general")
        task_type_passes.setdefault(task_type, []).append(bool(result.get("passed", False)))

        for metric_result in result.get("metric_results", []):
            metric_name = metric_result.get("metric_name", "unknown_metric")
            metric_scores.setdefault(metric_name, []).append(float(metric_result.get("score", 0.0)))
            metric_passes.setdefault(metric_name, []).append(bool(metric_result.get("passed", False)))

    metric_average_scores = {
        metric_name: _safe_average(scores)
        for metric_name, scores in metric_scores.items()
    }

    metric_pass_rates = {
        metric_name: _safe_average([1.0 if item else 0.0 for item in passes])
        for metric_name, passes in metric_passes.items()
    }

    task_type_pass_rates = {
        task_type: _safe_average([1.0 if item else 0.0 for item in passes])
        for task_type, passes in task_type_passes.items()
    }

    return EvalRunSummary(
        run_name=run_name,
        result_path=str(result_path),
        total_cases=int(data.get("total_cases", len(results))),
        passed_cases=int(data.get("passed_cases", 0)),
        pass_rate=float(data.get("pass_rate", 0.0)),
        average_score=float(data.get("average_score", 0.0)),
        average_latency=float(data.get("average_latency", 0.0)),
        metric_average_scores=metric_average_scores,
        metric_pass_rates=metric_pass_rates,
        task_type_pass_rates=task_type_pass_rates,
        metadata=metadata,
    )


class EvalComparisonReporter:
    """
    Save comparison results as JSON and Markdown.
    """

    def __init__(
        self,
        output_dir: str | Path = "workspace/evaluation/comparison",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_json(
        self,
        comparison: EvalComparison,
        filename: str = "comparison_results.json",
    ) -> Path:
        path = self.output_dir / filename

        path.write_text(
            json.dumps(
                comparison.to_dict(),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return path

    def save_markdown(
        self,
        comparison: EvalComparison,
        filename: str = "comparison_report.md",
    ) -> Path:
        path = self.output_dir / filename

        path.write_text(
            self.to_markdown(comparison),
            encoding="utf-8",
        )

        return path

    def to_markdown(self, comparison: EvalComparison) -> str:
        lines = []

        best_score_run = comparison.best_run_by_average_score()
        best_pass_run = comparison.best_run_by_pass_rate()
        baseline = comparison.get_baseline()

        lines.append("# Evaluation Run Comparison")
        lines.append("")

        if baseline:
            lines.append(f"- baseline: `{baseline.run_name}`")

        if best_score_run:
            lines.append(f"- best average_score: `{best_score_run.run_name}` ({best_score_run.average_score:.3f})")

        if best_pass_run:
            lines.append(f"- best pass_rate: `{best_pass_run.run_name}` ({best_pass_run.pass_rate:.3f})")

        lines.append("")
        lines.append("## Overall Comparison")
        lines.append("")
        lines.append("| Run | Total | Passed | Pass Rate | Avg Score | Avg Latency |")
        lines.append("|---|---:|---:|---:|---:|---:|")

        for run in comparison.runs:
            lines.append(
                f"| {run.run_name} "
                f"| {run.total_cases} "
                f"| {run.passed_cases} "
                f"| {run.pass_rate:.3f} "
                f"| {run.average_score:.3f} "
                f"| {run.average_latency:.2f}s |"
            )

        lines.append("")
        lines.append("## Delta vs Baseline")
        lines.append("")

        if baseline:
            lines.append("| Run | Δ Pass Rate | Δ Avg Score | Δ Latency |")
            lines.append("|---|---:|---:|---:|")

            for run in comparison.runs:
                lines.append(
                    f"| {run.run_name} "
                    f"| {run.pass_rate - baseline.pass_rate:+.3f} "
                    f"| {run.average_score - baseline.average_score:+.3f} "
                    f"| {run.average_latency - baseline.average_latency:+.2f}s |"
                )
        else:
            lines.append("No baseline available.")

        lines.append("")
        lines.append("## Metric Average Scores")
        lines.append("")

        metric_names = sorted(
            {
                metric_name
                for run in comparison.runs
                for metric_name in run.metric_average_scores.keys()
            }
        )

        if metric_names:
            header = "| Run | " + " | ".join(metric_names) + " |"
            separator = "|---|" + "|".join(["---:" for _ in metric_names]) + "|"
            lines.append(header)
            lines.append(separator)

            for run in comparison.runs:
                row = [run.run_name]
                for metric_name in metric_names:
                    value = run.metric_average_scores.get(metric_name, 0.0)
                    row.append(f"{value:.3f}")

                lines.append("| " + " | ".join(row) + " |")
        else:
            lines.append("No metric scores found.")

        lines.append("")
        lines.append("## Metric Pass Rates")
        lines.append("")

        if metric_names:
            header = "| Run | " + " | ".join(metric_names) + " |"
            separator = "|---|" + "|".join(["---:" for _ in metric_names]) + "|"
            lines.append(header)
            lines.append(separator)

            for run in comparison.runs:
                row = [run.run_name]
                for metric_name in metric_names:
                    value = run.metric_pass_rates.get(metric_name, 0.0)
                    row.append(f"{value:.3f}")

                lines.append("| " + " | ".join(row) + " |")
        else:
            lines.append("No metric pass rates found.")

        lines.append("")
        lines.append("## Task Type Pass Rates")
        lines.append("")

        task_types = sorted(
            {
                task_type
                for run in comparison.runs
                for task_type in run.task_type_pass_rates.keys()
            }
        )

        if task_types:
            header = "| Run | " + " | ".join(task_types) + " |"
            separator = "|---|" + "|".join(["---:" for _ in task_types]) + "|"
            lines.append(header)
            lines.append(separator)

            for run in comparison.runs:
                row = [run.run_name]
                for task_type in task_types:
                    value = run.task_type_pass_rates.get(task_type, 0.0)
                    row.append(f"{value:.3f}")

                lines.append("| " + " | ".join(row) + " |")
        else:
            lines.append("No task type stats found.")

        lines.append("")
        lines.append("## Run Metadata")
        lines.append("")

        for run in comparison.runs:
            lines.append(f"### {run.run_name}")
            lines.append("")
            lines.append(f"- result_path: `{run.result_path}`")

            if run.metadata:
                for key, value in run.metadata.items():
                    lines.append(f"- {key}: {value}")
            else:
                lines.append("- No metadata.")

            lines.append("")

        return "\n".join(lines)