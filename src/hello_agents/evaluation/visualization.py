"""
Evaluation visualization utilities for HelloAgents.

This module creates static dashboard charts from:
- eval_results.json
- failure_analysis.json
- comparison_results.json

The charts are saved as PNG files.

We intentionally use matplotlib only, without seaborn, to keep dependencies small.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

import matplotlib.pyplot as plt


def load_json(path: str | Path) -> Dict[str, Any]:
    """
    Load a JSON file.
    """
    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(f"JSON file does not exist: {path}")

    return json.loads(path.read_text(encoding="utf-8"))


class EvaluationDashboard:
    """
    Create static dashboard charts for one evaluation result file.
    """

    def __init__(
        self,
        eval_result_path: str | Path,
        output_dir: str | Path = "workspace/evaluation/dashboard",
        failure_analysis_path: Optional[str | Path] = None,
        comparison_result_path: Optional[str | Path] = None,
    ):
        self.eval_result_path = Path(eval_result_path)
        self.output_dir = Path(output_dir)
        self.failure_analysis_path = Path(failure_analysis_path) if failure_analysis_path else None
        self.comparison_result_path = Path(comparison_result_path) if comparison_result_path else None

        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.eval_data = load_json(self.eval_result_path)

        self.failure_data = None
        if self.failure_analysis_path and self.failure_analysis_path.exists():
            self.failure_data = load_json(self.failure_analysis_path)

        self.comparison_data = None
        if self.comparison_result_path and self.comparison_result_path.exists():
            self.comparison_data = load_json(self.comparison_result_path)

        self.generated_files: List[Path] = []

    # ------------------------------------------------------------------
    # Data helpers
    # ------------------------------------------------------------------

    def _results(self) -> List[Dict[str, Any]]:
        return self.eval_data.get("results", [])

    def _metric_names(self) -> List[str]:
        names = set()

        for result in self._results():
            for metric_result in result.get("metric_results", []):
                names.add(metric_result.get("metric_name", "unknown_metric"))

        return sorted(names)

    def _metric_average_scores(self) -> Dict[str, float]:
        scores = {}

        for metric_name in self._metric_names():
            values = []

            for result in self._results():
                for metric_result in result.get("metric_results", []):
                    if metric_result.get("metric_name") == metric_name:
                        values.append(float(metric_result.get("score", 0.0)))

            scores[metric_name] = sum(values) / len(values) if values else 0.0

        return scores

    def _metric_pass_rates(self) -> Dict[str, float]:
        pass_rates = {}

        for metric_name in self._metric_names():
            values = []

            for result in self._results():
                for metric_result in result.get("metric_results", []):
                    if metric_result.get("metric_name") == metric_name:
                        values.append(1.0 if metric_result.get("passed", False) else 0.0)

            pass_rates[metric_name] = sum(values) / len(values) if values else 0.0

        return pass_rates

    def _case_labels(self) -> List[str]:
        labels = []

        for result in self._results():
            case = result.get("case", {})
            labels.append(case.get("case_id", "unknown_case"))

        return labels

    # ------------------------------------------------------------------
    # Plot helpers
    # ------------------------------------------------------------------

    def _save_current_figure(self, filename: str) -> Path:
        """
        Save current matplotlib figure.
        """
        path = self.output_dir / filename
        plt.tight_layout()
        plt.savefig(path, dpi=160)
        plt.close()
        self.generated_files.append(path)
        return path

    def plot_overall_summary(self) -> Path:
        """
        Plot pass rate, average score, and average latency.
        """
        total_cases = float(self.eval_data.get("total_cases", 0))
        passed_cases = float(self.eval_data.get("passed_cases", 0))
        pass_rate = float(self.eval_data.get("pass_rate", 0.0))
        average_score = float(self.eval_data.get("average_score", 0.0))
        average_latency = float(self.eval_data.get("average_latency", 0.0))

        labels = [
            "pass_rate",
            "average_score",
            "normalized_latency",
        ]

        # Lower latency is better. We normalize it for visual display only.
        normalized_latency = 1.0 / (1.0 + average_latency / 120.0)

        values = [
            pass_rate,
            average_score,
            normalized_latency,
        ]

        plt.figure(figsize=(8, 5))
        plt.bar(labels, values)
        plt.ylim(0, 1)
        plt.title("Overall Evaluation Summary")
        plt.ylabel("Score")

        text = (
            f"total_cases={int(total_cases)}\n"
            f"passed_cases={int(passed_cases)}\n"
            f"average_latency={average_latency:.2f}s"
        )

        plt.text(
            0.02,
            0.95,
            text,
            transform=plt.gca().transAxes,
            verticalalignment="top",
        )

        return self._save_current_figure("overall_summary.png")

    def plot_metric_scores(self) -> Path:
        """
        Plot average score for each metric.
        """
        scores = self._metric_average_scores()

        metric_names = list(scores.keys())
        values = [scores[name] for name in metric_names]

        plt.figure(figsize=(max(8, len(metric_names) * 0.8), 5))
        plt.bar(metric_names, values)
        plt.ylim(0, 1)
        plt.title("Metric Average Scores")
        plt.ylabel("Average Score")
        plt.xticks(rotation=45, ha="right")

        return self._save_current_figure("metric_scores.png")

    def plot_metric_pass_rates(self) -> Path:
        """
        Plot pass rate for each metric.
        """
        pass_rates = self._metric_pass_rates()

        metric_names = list(pass_rates.keys())
        values = [pass_rates[name] for name in metric_names]

        plt.figure(figsize=(max(8, len(metric_names) * 0.8), 5))
        plt.bar(metric_names, values)
        plt.ylim(0, 1)
        plt.title("Metric Pass Rates")
        plt.ylabel("Pass Rate")
        plt.xticks(rotation=45, ha="right")

        return self._save_current_figure("metric_pass_rates.png")

    def plot_case_scores(self) -> Path:
        """
        Plot average score by case.
        """
        labels = self._case_labels()
        values = [
            float(result.get("average_score", 0.0))
            for result in self._results()
        ]

        plt.figure(figsize=(max(8, len(labels) * 0.9), 5))
        plt.bar(labels, values)
        plt.ylim(0, 1)
        plt.title("Average Score by Case")
        plt.ylabel("Average Score")
        plt.xticks(rotation=45, ha="right")

        return self._save_current_figure("case_scores.png")

    def plot_latency_by_case(self) -> Path:
        """
        Plot latency by case.
        """
        labels = self._case_labels()
        values = [
            float(result.get("latency_seconds", 0.0))
            for result in self._results()
        ]

        plt.figure(figsize=(max(8, len(labels) * 0.9), 5))
        plt.bar(labels, values)
        plt.title("Latency by Case")
        plt.ylabel("Latency Seconds")
        plt.xticks(rotation=45, ha="right")

        return self._save_current_figure("latency_by_case.png")

    def plot_failure_modes(self) -> Optional[Path]:
        """
        Plot failure mode counts if failure analysis data is available.
        """
        if not self.failure_data:
            return None

        modes = self.failure_data.get("common_failure_modes", {})

        if not modes:
            return None

        labels = list(modes.keys())
        values = [int(modes[label]) for label in labels]

        plt.figure(figsize=(max(8, len(labels) * 0.9), 5))
        plt.bar(labels, values)
        plt.title("Common Failure Modes")
        plt.ylabel("Count")
        plt.xticks(rotation=45, ha="right")

        return self._save_current_figure("failure_modes.png")

    def plot_run_comparison(self) -> Optional[Path]:
        """
        Plot run comparison if comparison data is available.
        """
        if not self.comparison_data:
            return None

        runs = self.comparison_data.get("runs", [])

        if not runs:
            return None

        labels = [run.get("run_name", "unknown_run") for run in runs]
        pass_rates = [float(run.get("pass_rate", 0.0)) for run in runs]
        average_scores = [float(run.get("average_score", 0.0)) for run in runs]

        x_positions = list(range(len(labels)))
        width = 0.35

        plt.figure(figsize=(max(8, len(labels) * 1.0), 5))

        left_positions = [x - width / 2 for x in x_positions]
        right_positions = [x + width / 2 for x in x_positions]

        plt.bar(left_positions, pass_rates, width=width, label="Pass Rate")
        plt.bar(right_positions, average_scores, width=width, label="Average Score")

        plt.ylim(0, 1)
        plt.title("Evaluation Run Comparison")
        plt.ylabel("Score")
        plt.xticks(x_positions, labels, rotation=45, ha="right")
        plt.legend()

        return self._save_current_figure("run_comparison.png")

    # ------------------------------------------------------------------
    # Report
    # ------------------------------------------------------------------

    def generate(self) -> List[Path]:
        """
        Generate all dashboard charts.
        """
        self.generated_files = []

        self.plot_overall_summary()
        self.plot_metric_scores()
        self.plot_metric_pass_rates()
        self.plot_case_scores()
        self.plot_latency_by_case()
        self.plot_failure_modes()
        self.plot_run_comparison()
        self.save_dashboard_report()

        return self.generated_files

    def save_dashboard_report(self) -> Path:
        """
        Save a dashboard markdown report that links generated images.
        """
        path = self.output_dir / "dashboard_report.md"

        lines = []
        lines.append("# Evaluation Dashboard")
        lines.append("")
        lines.append(f"- eval_result_path: `{self.eval_result_path}`")

        if self.failure_analysis_path:
            lines.append(f"- failure_analysis_path: `{self.failure_analysis_path}`")

        if self.comparison_result_path:
            lines.append(f"- comparison_result_path: `{self.comparison_result_path}`")

        lines.append("")
        lines.append("## Summary")
        lines.append("")
        lines.append(f"- total_cases: {self.eval_data.get('total_cases', 0)}")
        lines.append(f"- passed_cases: {self.eval_data.get('passed_cases', 0)}")
        lines.append(f"- pass_rate: {float(self.eval_data.get('pass_rate', 0.0)):.3f}")
        lines.append(f"- average_score: {float(self.eval_data.get('average_score', 0.0)):.3f}")
        lines.append(f"- average_latency: {float(self.eval_data.get('average_latency', 0.0)):.2f}s")

        lines.append("")
        lines.append("## Charts")
        lines.append("")

        for image_path in self.generated_files:
            if image_path.name == "dashboard_report.md":
                continue

            relative_path = image_path.name
            lines.append(f"### {image_path.stem}")
            lines.append("")
            lines.append(f"![{image_path.stem}]({relative_path})")
            lines.append("")

        path.write_text(
            "\n".join(lines),
            encoding="utf-8",
        )

        self.generated_files.append(path)
        return path