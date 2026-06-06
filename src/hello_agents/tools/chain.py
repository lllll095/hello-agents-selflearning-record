"""
Tool chain support for HelloAgents.

A ToolChain executes multiple tools sequentially.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List

from src.hello_agents.tools.base import ToolResult
from src.hello_agents.tools.registry import ToolRegistry


@dataclass
class ToolChainStep:
    """
    One step in a tool chain.
    """

    tool_name: str
    arguments: Dict[str, Any]


@dataclass
class ToolChainResult:
    """
    Result of executing a tool chain.
    """

    success: bool
    steps: List[Dict[str, Any]] = field(default_factory=list)
    final_content: str = ""
    error: str | None = None


class ToolChain:
    """
    Execute a sequence of tool calls.

    This is useful for deterministic workflows where the tool sequence
    is known in advance.
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry
        self.steps: List[ToolChainStep] = []

    def add_step(self, tool_name: str, arguments: Dict[str, Any]) -> "ToolChain":
        """
        Add one tool call step.
        """
        self.steps.append(
            ToolChainStep(
                tool_name=tool_name,
                arguments=arguments,
            )
        )
        return self

    def run(self) -> ToolChainResult:
        """
        Run all tool steps in order.
        """
        records: List[Dict[str, Any]] = []
        final_content = ""

        for index, step in enumerate(self.steps, start=1):
            result: ToolResult = self.registry.run_tool(
                name=step.tool_name,
                arguments=step.arguments,
            )

            record = {
                "step_index": index,
                "tool_name": step.tool_name,
                "arguments": step.arguments,
                "success": result.success,
                "content": result.content,
                "error": result.error,
                "metadata": result.metadata,
            }

            records.append(record)
            final_content = result.content

            if not result.success:
                return ToolChainResult(
                    success=False,
                    steps=records,
                    final_content=final_content,
                    error=result.error,
                )

        return ToolChainResult(
            success=True,
            steps=records,
            final_content=final_content,
        )