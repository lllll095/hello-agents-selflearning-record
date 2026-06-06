"""
Tool registry for HelloAgents.

ToolRegistry manages all available tools for an agent.
"""

from typing import Any, Dict, List

from src.hello_agents.tools.base import BaseTool, ToolResult


class ToolRegistry:
    """
    Registry for tools.

    Responsibilities:
    1. Register tools.
    2. Look up tools by name.
    3. Execute tools.
    4. Render tool descriptions for prompts.
    5. Export tool schemas for function calling.
    """

    def __init__(self):
        self._tools: Dict[str, BaseTool] = {}

    def register(self, tool: BaseTool) -> None:
        """
        Register a tool.

        Tool names must be unique.
        """
        if tool.name in self._tools:
            raise ValueError(f"Tool '{tool.name}' is already registered.")

        self._tools[tool.name] = tool

    def unregister(self, name: str) -> None:
        """
        Remove a tool from the registry.
        """
        if name in self._tools:
            del self._tools[name]

    def get(self, name: str) -> BaseTool:
        """
        Get a registered tool by name.
        """
        if name not in self._tools:
            raise KeyError(f"Tool '{name}' is not registered.")

        return self._tools[name]

    def has_tool(self, name: str) -> bool:
        """
        Check whether a tool is registered.
        """
        return name in self._tools

    def list_tool_names(self) -> List[str]:
        """
        Return all registered tool names.
        """
        return list(self._tools.keys())

    def list_tools(self) -> List[BaseTool]:
        """
        Return all registered tool objects.
        """
        return list(self._tools.values())

    def run_tool(self, name: str, arguments: Dict[str, Any]) -> ToolResult:
        """
        Run a tool with structured arguments.
        """
        if name not in self._tools:
            return ToolResult(
                content=f"Unknown tool: {name}",
                success=False,
                error=f"Unknown tool: {name}",
            )

        tool = self._tools[name]
        return tool.run(arguments)

    def run_tool_from_text(self, name: str, text: str) -> ToolResult:
        """
        Run a tool with plain text input.

        Useful for ReAct-style Action Input.
        """
        if name not in self._tools:
            return ToolResult(
                content=f"Unknown tool: {name}",
                success=False,
                error=f"Unknown tool: {name}",
            )

        tool = self._tools[name]
        return tool.run_from_text(text)

    def render_tool_descriptions(self) -> str:
        """
        Render all registered tool descriptions for system prompts.
        """
        if not self._tools:
            return "No tools are available."

        return "\n\n".join(
            tool.render_description()
            for tool in self._tools.values()
        )

    def to_openai_tool_schemas(self) -> List[Dict[str, Any]]:
        """
        Export registered tools as OpenAI-compatible tool schemas.
        """
        return [
            tool.to_openai_tool_schema()
            for tool in self._tools.values()
        ]