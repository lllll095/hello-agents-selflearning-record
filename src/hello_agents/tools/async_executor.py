"""
Asynchronous tool executor for HelloAgents.

This module provides a simple async wrapper for running tools concurrently.
"""

import asyncio
from typing import Any, Dict, List

from src.hello_agents.tools.base import ToolResult
from src.hello_agents.tools.registry import ToolRegistry


class AsyncToolExecutor:
    """
    Execute tools asynchronously.

    This is useful when tools are slow, such as:
    - web search
    - database query
    - API calls
    """

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    async def run_tool(
        self,
        name: str,
        arguments: Dict[str, Any],
    ) -> ToolResult:
        """
        Run one tool asynchronously.

        For normal sync tools, we use asyncio.to_thread().
        """
        return await asyncio.to_thread(
            self.registry.run_tool,
            name,
            arguments,
        )

    async def run_many(
        self,
        calls: List[Dict[str, Any]],
    ) -> List[ToolResult]:
        """
        Run many tool calls concurrently.

        Each call should have:
        {
            "name": "tool_name",
            "arguments": {...}
        }
        """
        tasks = []

        for call in calls:
            tasks.append(
                self.run_tool(
                    name=call["name"],
                    arguments=call.get("arguments", {}),
                )
            )

        return await asyncio.gather(*tasks)