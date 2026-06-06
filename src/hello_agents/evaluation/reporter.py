"""
Evaluation report utilities for HelloAgents.
"""

import json
from pathlib import Path
from typing import List

from src.hello_agents.evaluation.data import EvalCase, EvalSummary


class EvaluationReporter:
    """
    Save evaluation results as JSON and Markdown.
    """

    def __init__(
        self,
        output_dir: str | Path = "workspace/evaluation",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_json(
        self,
        summary: EvalSummary,
        filename: str = "eval_results.json",
    ) -> Path:
        """
        Save full evaluation summary as JSON.
        """
        output_path = self.output_dir / filename

        output_path.write_text(
            json.dumps(
                summary.to_dict(),
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )

        return output_path

    def save_markdown(
        self,
        summary: EvalSummary,
        filename: str = "eval_report.md",
    ) -> Path:
        """
        Save evaluation report as Markdown.
        """
        output_path = self.output_dir / filename

        output_path.write_text(
            self.to_markdown(summary),
            encoding="utf-8",
        )

        return output_path

    def to_markdown(self, summary: EvalSummary) -> str:
        """
        Render evaluation summary as markdown.
        """
        lines = []

        lines.append("# HelloAgents Evaluation Report")
        lines.append("")
        lines.append(f"- run_id: `{summary.run_id}`")
        lines.append(f"- created_at: {summary.created_at.isoformat()}")
        lines.append(f"- total_cases: {summary.total_cases}")
        lines.append(f"- passed_cases: {summary.passed_cases}")
        lines.append(f"- pass_rate: {summary.pass_rate:.3f}")
        lines.append(f"- average_score: {summary.average_score:.3f}")
        lines.append(f"- average_latency: {summary.average_latency:.2f}s")

        lines.append("")
        lines.append("## Metadata")
        for key, value in summary.metadata.items():
            lines.append(f"- {key}: {value}")

        lines.append("")
        lines.append("## Case Results")

        for index, result in enumerate(summary.results, start=1):
            lines.append("")
            lines.append(f"### Case {index}: {result.case.case_id}")
            lines.append("")
            lines.append(f"- task_type: {result.case.task_type}")
            lines.append(f"- passed: {result.passed}")
            lines.append(f"- success: {result.success}")
            lines.append(f"- average_score: {result.average_score:.3f}")
            lines.append(f"- latency_seconds: {result.latency_seconds:.2f}")
            lines.append(f"- reward: {result.reward}")
            lines.append(f"- used_tools: {result.used_tools}")

            if result.error:
                lines.append(f"- error: {result.error}")

            lines.append("")
            lines.append("**Task**")
            lines.append("")
            lines.append("```text")
            lines.append(result.case.task)
            lines.append("```")

            lines.append("")
            lines.append("**Answer Preview**")
            lines.append("")
            lines.append("```text")
            lines.append((result.answer or "")[:1500])
            if len(result.answer or "") > 1500:
                lines.append("\n[Answer truncated.]")
            lines.append("```")

            lines.append("")
            lines.append("**Metrics**")
            lines.append("")
            lines.append("| Metric | Score | Passed | Details |")
            lines.append("|---|---:|:---:|---|")

            for metric_result in result.metric_results:
                details_preview = json.dumps(
                    metric_result.details,
                    ensure_ascii=False,
                )
                if len(details_preview) > 300:
                    details_preview = details_preview[:300] + "..."

                lines.append(
                    f"| {metric_result.metric_name} "
                    f"| {metric_result.score:.3f} "
                    f"| {metric_result.passed} "
                    f"| `{details_preview}` |"
                )

        return "\n".join(lines)


def save_eval_cases(
    cases: List[EvalCase],
    path: str | Path,
) -> Path:
    """
    Save evaluation cases to JSON.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    payload = [
        case.to_dict()
        for case in cases
    ]

    path.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    return path


def load_eval_cases(path: str | Path) -> List[EvalCase]:
    """
    Load evaluation cases from JSON.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"Eval cases file does not exist: {path}")

    data = json.loads(
        path.read_text(encoding="utf-8")
    )

    return [
        EvalCase.from_dict(item)
        for item in data
    ]