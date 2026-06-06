"""
Failure analysis utilities for HelloAgents evaluation.

This module analyzes eval_results.json and answers:

- Which cases failed?
- Which metrics failed most often?
- Which task types are weakest?
- Are failures caused by tool use, protocol use, reward, latency, or answer quality?
- What should we improve next?
"""

import json
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional


@dataclass
class FailedMetricInfo:
    """
    One failed metric inside one failed eval case.
    """

    metric_name: str
    score: float
    details: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "metric_name": self.metric_name,
            "score": self.score,
            "details": self.details,
        }


@dataclass
class FailedCaseInfo:
    """
    Failure information for one eval case.
    """

    case_id: str
    task: str
    task_type: str
    average_score: float
    latency_seconds: float
    reward: Optional[float]
    used_tools: List[str]
    answer_preview: str
    failed_metrics: List[FailedMetricInfo] = field(default_factory=list)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "case_id": self.case_id,
            "task": self.task,
            "task_type": self.task_type,
            "average_score": self.average_score,
            "latency_seconds": self.latency_seconds,
            "reward": self.reward,
            "used_tools": self.used_tools,
            "answer_preview": self.answer_preview,
            "failed_metrics": [
                metric.to_dict()
                for metric in self.failed_metrics
            ],
            "error": self.error,
        }


@dataclass
class FailureAnalysisReport:
    """
    Structured failure analysis report.
    """

    result_path: str
    total_cases: int
    failed_case_count: int
    pass_rate: float
    average_score: float

    failed_cases: List[FailedCaseInfo]

    failed_metric_counts: Dict[str, int] = field(default_factory=dict)
    task_type_failure_counts: Dict[str, int] = field(default_factory=dict)
    task_type_failure_rates: Dict[str, float] = field(default_factory=dict)
    tool_usage_in_failures: Dict[str, int] = field(default_factory=dict)

    common_missing_keywords: Dict[str, int] = field(default_factory=dict)
    common_failure_modes: Dict[str, int] = field(default_factory=dict)
    improvement_suggestions: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "result_path": self.result_path,
            "total_cases": self.total_cases,
            "failed_case_count": self.failed_case_count,
            "pass_rate": self.pass_rate,
            "average_score": self.average_score,
            "failed_metric_counts": self.failed_metric_counts,
            "task_type_failure_counts": self.task_type_failure_counts,
            "task_type_failure_rates": self.task_type_failure_rates,
            "tool_usage_in_failures": self.tool_usage_in_failures,
            "common_missing_keywords": self.common_missing_keywords,
            "common_failure_modes": self.common_failure_modes,
            "improvement_suggestions": self.improvement_suggestions,
            "failed_cases": [
                case.to_dict()
                for case in self.failed_cases
            ],
        }

    def to_markdown(self) -> str:
        """
        Render failure analysis as Markdown.
        """
        lines = []

        lines.append("# Failure Analysis Report")
        lines.append("")
        lines.append(f"- result_path: `{self.result_path}`")
        lines.append(f"- total_cases: {self.total_cases}")
        lines.append(f"- failed_case_count: {self.failed_case_count}")
        lines.append(f"- pass_rate: {self.pass_rate:.3f}")
        lines.append(f"- average_score: {self.average_score:.3f}")

        lines.append("")
        lines.append("## Failed Metric Counts")
        if self.failed_metric_counts:
            lines.append("")
            lines.append("| Metric | Failed Count |")
            lines.append("|---|---:|")
            for metric_name, count in sorted(
                self.failed_metric_counts.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                lines.append(f"| {metric_name} | {count} |")
        else:
            lines.append("")
            lines.append("No failed metrics.")

        lines.append("")
        lines.append("## Task Type Failure Rates")
        if self.task_type_failure_rates:
            lines.append("")
            lines.append("| Task Type | Failed Count | Failure Rate |")
            lines.append("|---|---:|---:|")
            for task_type, rate in sorted(
                self.task_type_failure_rates.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                count = self.task_type_failure_counts.get(task_type, 0)
                lines.append(f"| {task_type} | {count} | {rate:.3f} |")
        else:
            lines.append("")
            lines.append("No task type failure statistics.")

        lines.append("")
        lines.append("## Tool Usage in Failed Cases")
        if self.tool_usage_in_failures:
            lines.append("")
            lines.append("| Tool | Count in Failed Cases |")
            lines.append("|---|---:|")
            for tool_name, count in sorted(
                self.tool_usage_in_failures.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                lines.append(f"| {tool_name} | {count} |")
        else:
            lines.append("")
            lines.append("No tool usage found in failed cases.")

        lines.append("")
        lines.append("## Common Missing Keywords")
        if self.common_missing_keywords:
            lines.append("")
            lines.append("| Keyword | Missing Count |")
            lines.append("|---|---:|")
            for keyword, count in sorted(
                self.common_missing_keywords.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                lines.append(f"| {keyword} | {count} |")
        else:
            lines.append("")
            lines.append("No missing keyword statistics.")

        lines.append("")
        lines.append("## Common Failure Modes")
        if self.common_failure_modes:
            lines.append("")
            lines.append("| Failure Mode | Count |")
            lines.append("|---|---:|")
            for mode, count in sorted(
                self.common_failure_modes.items(),
                key=lambda item: item[1],
                reverse=True,
            ):
                lines.append(f"| {mode} | {count} |")
        else:
            lines.append("")
            lines.append("No failure modes detected.")

        lines.append("")
        lines.append("## Improvement Suggestions")
        if self.improvement_suggestions:
            for suggestion in self.improvement_suggestions:
                lines.append(f"- {suggestion}")
        else:
            lines.append("- No specific suggestions. Current failures may require manual inspection.")

        lines.append("")
        lines.append("## Failed Cases")

        if not self.failed_cases:
            lines.append("")
            lines.append("No failed cases. Great!")
            return "\n".join(lines)

        for index, case in enumerate(self.failed_cases, start=1):
            lines.append("")
            lines.append(f"### Failed Case {index}: {case.case_id}")
            lines.append("")
            lines.append(f"- task_type: {case.task_type}")
            lines.append(f"- average_score: {case.average_score:.3f}")
            lines.append(f"- latency_seconds: {case.latency_seconds:.2f}")
            lines.append(f"- reward: {case.reward}")
            lines.append(f"- used_tools: {case.used_tools}")

            if case.error:
                lines.append(f"- error: `{case.error}`")

            lines.append("")
            lines.append("**Task**")
            lines.append("")
            lines.append("```text")
            lines.append(case.task)
            lines.append("```")

            lines.append("")
            lines.append("**Answer Preview**")
            lines.append("")
            lines.append("```text")
            lines.append(case.answer_preview)
            lines.append("```")

            lines.append("")
            lines.append("**Failed Metrics**")
            if not case.failed_metrics:
                lines.append("")
                lines.append("- No failed metric details. The case may have failed due to runtime error.")
            else:
                lines.append("")
                lines.append("| Metric | Score | Details |")
                lines.append("|---|---:|---|")
                for metric in case.failed_metrics:
                    details_text = json.dumps(metric.details, ensure_ascii=False)
                    if len(details_text) > 500:
                        details_text = details_text[:500] + "..."
                    lines.append(
                        f"| {metric.metric_name} | {metric.score:.3f} | `{details_text}` |"
                    )

        return "\n".join(lines)


class FailureAnalyzer:
    """
    Analyze evaluation failures from eval_results.json.
    """

    def __init__(
        self,
        result_path: str | Path,
    ):
        self.result_path = Path(result_path)

        if not self.result_path.exists():
            raise FileNotFoundError(f"Eval result file does not exist: {self.result_path}")

        self.data = json.loads(
            self.result_path.read_text(encoding="utf-8")
        )

    def analyze(self) -> FailureAnalysisReport:
        """
        Run failure analysis.
        """
        results = self.data.get("results", [])
        total_cases = int(self.data.get("total_cases", len(results)))
        pass_rate = float(self.data.get("pass_rate", 0.0))
        average_score = float(self.data.get("average_score", 0.0))

        failed_cases: List[FailedCaseInfo] = []

        failed_metric_counter = Counter()
        task_type_failure_counter = Counter()
        task_type_total_counter = Counter()
        tool_counter = Counter()
        missing_keyword_counter = Counter()
        failure_mode_counter = Counter()

        for result in results:
            case = result.get("case", {})
            task_type = case.get("task_type", "general")
            task_type_total_counter[task_type] += 1

            if bool(result.get("passed", False)):
                continue

            task_type_failure_counter[task_type] += 1

            used_tools = result.get("used_tools", []) or []
            for tool in used_tools:
                tool_counter[tool] += 1

            failed_metrics = []

            for metric_result in result.get("metric_results", []):
                if bool(metric_result.get("passed", False)):
                    continue

                metric_name = metric_result.get("metric_name", "unknown_metric")
                score = float(metric_result.get("score", 0.0))
                details = metric_result.get("details", {}) or {}

                failed_metric_counter[metric_name] += 1

                failed_metrics.append(
                    FailedMetricInfo(
                        metric_name=metric_name,
                        score=score,
                        details=details,
                    )
                )

                self._update_failure_mode_counter(
                    metric_name=metric_name,
                    details=details,
                    failure_mode_counter=failure_mode_counter,
                    missing_keyword_counter=missing_keyword_counter,
                )

            if result.get("error"):
                failure_mode_counter["runtime_error"] += 1

            failed_cases.append(
                FailedCaseInfo(
                    case_id=case.get("case_id", "unknown_case"),
                    task=case.get("task", ""),
                    task_type=task_type,
                    average_score=float(result.get("average_score", 0.0)),
                    latency_seconds=float(result.get("latency_seconds", 0.0)),
                    reward=result.get("reward"),
                    used_tools=used_tools,
                    answer_preview=(result.get("answer", "") or "")[:1500],
                    failed_metrics=failed_metrics,
                    error=result.get("error"),
                )
            )

        task_type_failure_rates = {}

        for task_type, total_count in task_type_total_counter.items():
            failed_count = task_type_failure_counter.get(task_type, 0)
            task_type_failure_rates[task_type] = (
                failed_count / total_count
                if total_count > 0
                else 0.0
            )

        report = FailureAnalysisReport(
            result_path=str(self.result_path),
            total_cases=total_cases,
            failed_case_count=len(failed_cases),
            pass_rate=pass_rate,
            average_score=average_score,
            failed_cases=failed_cases,
            failed_metric_counts=dict(failed_metric_counter),
            task_type_failure_counts=dict(task_type_failure_counter),
            task_type_failure_rates=task_type_failure_rates,
            tool_usage_in_failures=dict(tool_counter),
            common_missing_keywords=dict(missing_keyword_counter),
            common_failure_modes=dict(failure_mode_counter),
            improvement_suggestions=[],
        )

        report.improvement_suggestions = self._build_suggestions(report)

        return report

    def _update_failure_mode_counter(
        self,
        metric_name: str,
        details: Dict[str, Any],
        failure_mode_counter: Counter,
        missing_keyword_counter: Counter,
    ) -> None:
        """
        Convert metric failures into higher-level failure modes.
        """
        if metric_name == "keyword_coverage":
            expected = details.get("expected_keywords", []) or []
            matched = details.get("matched_keywords", []) or []
            missing = [
                keyword
                for keyword in expected
                if keyword not in matched
            ]

            for keyword in missing:
                missing_keyword_counter[keyword] += 1

            failure_mode_counter["answer_missing_expected_keywords"] += 1

        elif metric_name == "required_tool_use":
            failure_mode_counter["required_tool_not_used"] += 1

        elif metric_name == "tool_call_success":
            failure_mode_counter["tool_call_failed_or_unstable"] += 1

        elif metric_name == "protocol_use":
            failure_mode_counter["wrong_or_missing_protocol"] += 1

        elif metric_name == "rag_evidence":
            failure_mode_counter["insufficient_rag_evidence"] += 1

        elif metric_name == "trajectory_efficiency":
            failure_mode_counter["too_many_agent_steps"] += 1

        elif metric_name == "reward_threshold":
            failure_mode_counter["low_trajectory_reward"] += 1

        elif metric_name == "latency":
            failure_mode_counter["latency_too_high"] += 1

        elif metric_name == "answer_length":
            failure_mode_counter["answer_too_short"] += 1

        elif metric_name == "llm_judge_eval":
            failure_mode_counter["llm_judge_low_score"] += 1

        else:
            failure_mode_counter[f"metric_failed:{metric_name}"] += 1

    def _build_suggestions(
        self,
        report: FailureAnalysisReport,
    ) -> List[str]:
        """
        Build improvement suggestions from aggregated failure modes.
        """
        suggestions = []

        mode_counts = report.common_failure_modes
        metric_counts = report.failed_metric_counts

        if mode_counts.get("required_tool_not_used", 0) > 0:
            suggestions.append(
                "有 case 没有调用 required_tools。优先检查 system prompt 中的工具选择规则，"
                "以及 ReActAgent 是否正确解析 Action。"
            )

        if mode_counts.get("wrong_or_missing_protocol", 0) > 0:
            suggestions.append(
                "存在 MCP/A2A/ANP 协议使用不正确的问题。建议强化 system prompt 中关于 "
                "MCP=工具资源、A2A=指定 Agent、ANP=自动发现路由 的规则。"
            )

        if mode_counts.get("tool_call_failed_or_unstable", 0) > 0:
            suggestions.append(
                "存在工具调用失败或不稳定。建议查看 failed_actions 和 observation，优先修复工具参数格式、"
                "JSON 解析、路径配置等工程问题。"
            )

        if mode_counts.get("insufficient_rag_evidence", 0) > 0:
            suggestions.append(
                "RAG 类任务证据意识不足。建议让 paper_rag 或 ANP 专家返回更明确的来源信息，"
                "并要求最终回答引用检索依据。"
            )

        if mode_counts.get("answer_missing_expected_keywords", 0) > 0:
            suggestions.append(
                "部分答案缺少预期关键词。可以检查 eval case 的 expected_keywords 是否过严，"
                "也可以强化回答模板，让 Agent 覆盖关键术语。"
            )

        if mode_counts.get("too_many_agent_steps", 0) > 0:
            suggestions.append(
                "部分轨迹步骤过多。建议降低 max_steps，或在 system prompt 中要求先判断是否已有足够信息，"
                "避免重复调用工具。"
            )

        if mode_counts.get("latency_too_high", 0) > 0:
            suggestions.append(
                "部分 case 延迟过高。建议减少 RAG chunk 数、降低 max_steps、减少 LLM Judge 或长上下文调用。"
            )

        if mode_counts.get("low_trajectory_reward", 0) > 0:
            suggestions.append(
                "部分轨迹 reward 低。建议查看 reward_details，判断是答案结构、工具匹配、证据使用还是错误信息导致低分。"
            )

        if metric_counts.get("keyword_coverage", 0) > 0 and not suggestions:
            suggestions.append(
                "主要失败来自关键词覆盖。建议人工检查 case 设计，确认 expected_keywords 是否合理。"
            )

        if not suggestions and report.failed_case_count > 0:
            suggestions.append(
                "存在失败 case，但没有明显单一 failure mode。建议逐个查看 Failed Cases 部分进行人工诊断。"
            )

        if report.failed_case_count == 0:
            suggestions.append(
                "当前评估没有失败 case。下一步可以增加更难的 benchmark cases，避免测试集过简单。"
            )

        return suggestions


class FailureAnalysisReporter:
    """
    Save failure analysis report.
    """

    def __init__(
        self,
        output_dir: str | Path = "workspace/evaluation/failure_analysis",
    ):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

    def save_json(
        self,
        report: FailureAnalysisReport,
        filename: str = "failure_analysis.json",
    ) -> Path:
        output_path = self.output_dir / filename

        output_path.write_text(
            json.dumps(report.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return output_path

    def save_markdown(
        self,
        report: FailureAnalysisReport,
        filename: str = "failure_analysis.md",
    ) -> Path:
        output_path = self.output_dir / filename

        output_path.write_text(
            report.to_markdown(),
            encoding="utf-8",
        )

        return output_path