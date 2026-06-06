"""
Context debugging utilities for HelloAgents.

This module helps inspect the quality of built context.

It answers questions such as:
- How many context items were selected?
- How many were dropped?
- Which sources contributed to the final context?
- Is the context close to the token budget?
- Are there obvious quality warnings?
"""

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

from src.hello_agents.context.builder import BuiltContext
from src.hello_agents.context.item import ContextItem


@dataclass
class ContextWarning:
    """
    One context quality warning.
    """

    level: str
    message: str


@dataclass
class ContextDebugReport:
    """
    A structured debug report for one built context.
    """

    created_at: datetime
    estimated_tokens: int
    max_context_tokens: int
    selected_count: int
    dropped_count: int
    section_counts: Dict[str, int]
    selected_items: List[ContextItem]
    dropped_items: List[ContextItem]
    warnings: List[ContextWarning] = field(default_factory=list)

    def to_markdown(self) -> str:
        """
        Render the report as markdown text.
        """
        lines = []

        lines.append("# Context Debug Report")
        lines.append("")
        lines.append(f"- created_at: {self.created_at.isoformat()}")
        lines.append(f"- estimated_tokens: {self.estimated_tokens}")
        lines.append(f"- max_context_tokens: {self.max_context_tokens}")
        lines.append(f"- selected_count: {self.selected_count}")
        lines.append(f"- dropped_count: {self.dropped_count}")

        lines.append("")
        lines.append("## Section Counts")
        if self.section_counts:
            for source, count in self.section_counts.items():
                lines.append(f"- {source}: {count}")
        else:
            lines.append("- No sections.")

        lines.append("")
        lines.append("## Warnings")
        if self.warnings:
            for warning in self.warnings:
                lines.append(f"- [{warning.level}] {warning.message}")
        else:
            lines.append("- No warnings.")

        lines.append("")
        lines.append("## Selected Items")
        if self.selected_items:
            for index, item in enumerate(self.selected_items, start=1):
                lines.append("")
                lines.append(f"### Selected {index}")
                lines.append(f"- id: {item.id}")
                lines.append(f"- source: {item.source}")
                lines.append(f"- priority: {item.priority:.2f}")
                lines.append(f"- approx_tokens: {item.approximate_tokens()}")
                lines.append("")
                lines.append("```text")
                lines.append(item.content[:1200])
                if len(item.content) > 1200:
                    lines.append("\n[Item preview truncated.]")
                lines.append("```")
        else:
            lines.append("- No selected items.")

        lines.append("")
        lines.append("## Dropped Items")
        if self.dropped_items:
            for index, item in enumerate(self.dropped_items, start=1):
                lines.append("")
                lines.append(f"### Dropped {index}")
                lines.append(f"- id: {item.id}")
                lines.append(f"- source: {item.source}")
                lines.append(f"- priority: {item.priority:.2f}")
                lines.append(f"- approx_tokens: {item.approximate_tokens()}")
                lines.append("")
                lines.append("```text")
                lines.append(item.content[:800])
                if len(item.content) > 800:
                    lines.append("\n[Item preview truncated.]")
                lines.append("```")
        else:
            lines.append("- No dropped items.")

        return "\n".join(lines)


class ContextDebugger:
    """
    Build debug reports for BuiltContext objects.
    """

    def __init__(
        self,
        max_context_tokens: int = 3000,
        warning_ratio: float = 0.85,
    ):
        self.max_context_tokens = max_context_tokens
        self.warning_ratio = warning_ratio

    def analyze(self, built_context: BuiltContext) -> ContextDebugReport:
        """
        Analyze one BuiltContext and return a structured report.
        """
        warnings = self._build_warnings(built_context)

        return ContextDebugReport(
            created_at=datetime.now(),
            estimated_tokens=built_context.estimated_tokens,
            max_context_tokens=self.max_context_tokens,
            selected_count=len(built_context.selected_items),
            dropped_count=len(built_context.dropped_items),
            section_counts=built_context.section_counts,
            selected_items=built_context.selected_items,
            dropped_items=built_context.dropped_items,
            warnings=warnings,
        )

    def _build_warnings(self, built_context: BuiltContext) -> List[ContextWarning]:
        """
        Build context quality warnings.
        """
        warnings: List[ContextWarning] = []

        if not built_context.selected_items:
            warnings.append(
                ContextWarning(
                    level="high",
                    message="No context items were selected. The model may lack task context.",
                )
            )

        if built_context.estimated_tokens >= self.max_context_tokens * self.warning_ratio:
            warnings.append(
                ContextWarning(
                    level="medium",
                    message=(
                        "The context is close to the token budget. "
                        "Consider stronger compression or lower retrieval limits."
                    ),
                )
            )

        if built_context.dropped_items:
            warnings.append(
                ContextWarning(
                    level="medium",
                    message=(
                        f"{len(built_context.dropped_items)} context item(s) were dropped "
                        "because of the token budget."
                    ),
                )
            )

        source_counts = built_context.section_counts

        if "user_input" not in source_counts:
            warnings.append(
                ContextWarning(
                    level="high",
                    message="User input is missing from the structured context.",
                )
            )

        if len(source_counts) == 1 and "user_input" in source_counts:
            warnings.append(
                ContextWarning(
                    level="low",
                    message=(
                        "Only user input was included. No memory, notes, or retrieved "
                        "knowledge were added."
                    ),
                )
            )

        for item in built_context.selected_items:
            if item.approximate_tokens() > self.max_context_tokens * 0.5:
                warnings.append(
                    ContextWarning(
                        level="medium",
                        message=(
                            f"A single item from source '{item.source}' takes more than "
                            "half of the context budget."
                        ),
                    )
                )

        return warnings

    def save_report(
        self,
        report: ContextDebugReport,
        output_dir: str | Path = "workspace/context_reports",
        filename: Optional[str] = None,
    ) -> Path:
        """
        Save debug report as a markdown file.
        """
        output_dir = Path(output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        if filename is None:
            timestamp = report.created_at.strftime("%Y%m%d_%H%M%S")
            filename = f"context_report_{timestamp}.md"

        output_path = output_dir / filename
        output_path.write_text(report.to_markdown(), encoding="utf-8")

        return output_path