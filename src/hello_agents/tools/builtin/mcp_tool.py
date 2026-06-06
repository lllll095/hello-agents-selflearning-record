"""
MCPTool for HelloAgents.

This tool exposes a local MCP-style client to ReActAgent.

Supported actions:
- list_tools
- call_tool
- list_resources
- read_resource
- list_prompts
- get_prompt
- history
"""

import json
from typing import Any, Dict

from src.hello_agents.protocols import LocalMCPClient
from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class MCPTool(BaseTool):
    """
    Tool wrapper around LocalMCPClient.

    MCPTool lets the main Agent access tools, resources, and prompts
    through a standardized protocol layer.
    """

    def __init__(self, client: LocalMCPClient):
        super().__init__(
            name="mcp",
            description=(
                "本地 MCP 风格通信工具。可以列出 MCP 工具、调用 MCP 工具、"
                "读取 MCP 资源、获取 MCP prompt，并查看 MCP 调用历史。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description=(
                        "操作类型：list_tools/call_tool/list_resources/read_resource/"
                        "list_prompts/get_prompt/history。"
                    ),
                    required=True,
                ),
                ToolParameter(
                    name="tool_name",
                    type="string",
                    description="要调用的 MCP 工具名，用于 call_tool。",
                    required=False,
                ),
                ToolParameter(
                    name="arguments",
                    type="string",
                    description="调用 MCP 工具时的 JSON 参数。",
                    required=False,
                ),
                ToolParameter(
                    name="uri",
                    type="string",
                    description="资源 URI，用于 read_resource。",
                    required=False,
                ),
                ToolParameter(
                    name="prompt_name",
                    type="string",
                    description="Prompt 名称，用于 get_prompt。",
                    required=False,
                ),
                ToolParameter(
                    name="limit",
                    type="number",
                    description="历史记录数量，用于 history。",
                    required=False,
                ),
            ],
        )

        self.client = client

    def _parse_arguments(self, value: Any) -> Dict[str, Any]:
        """
        Parse tool arguments.

        The value can be:
        - dict
        - JSON string
        - empty
        """
        if value is None or value == "":
            return {}

        if isinstance(value, dict):
            return value

        if isinstance(value, str):
            try:
                parsed = json.loads(value)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError:
                return {"input": value}

        return {"input": value}

    def _list_tools(self) -> ToolResult:
        tools = self.client.list_tools()

        if not tools:
            return ToolResult(
                content="MCP server 当前没有暴露任何工具。",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"MCP server 暴露了 {len(tools)} 个工具："]

        for index, tool in enumerate(tools, start=1):
            lines.append("")
            lines.append(f"{index}. {tool['name']}")
            lines.append(f"   description: {tool['description']}")
            lines.append("   parameters:")

            for param in tool["parameters"]:
                required_text = "required" if param["required"] else "optional"
                lines.append(
                    f"   - {param['name']} ({param['type']}, {required_text}): "
                    f"{param['description']}"
                )

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={"count": len(tools), "tools": tools},
        )

    def _call_tool(self, arguments: Dict[str, Any]) -> ToolResult:
        tool_name = arguments.get("tool_name", "")
        raw_tool_arguments = arguments.get("arguments", {})

        if not tool_name:
            return ToolResult(
                content="MCP call_tool 失败：tool_name 不能为空。",
                success=False,
                error="Missing tool_name",
            )

        tool_arguments = self._parse_arguments(raw_tool_arguments)

        result = self.client.call_tool(
            tool_name=tool_name,
            arguments=tool_arguments,
        )

        return ToolResult(
            content=result.content,
            success=result.success,
            error=result.error,
            metadata={
                "mcp_tool_name": tool_name,
                "mcp_arguments": tool_arguments,
                **result.metadata,
            },
        )

    def _list_resources(self) -> ToolResult:
        resources = self.client.list_resources()

        if not resources:
            return ToolResult(
                content="MCP server 当前没有暴露任何资源。",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"MCP server 暴露了 {len(resources)} 个资源："]

        for index, resource in enumerate(resources, start=1):
            lines.append("")
            lines.append(f"{index}. {resource['uri']}")
            lines.append(f"   name: {resource['name']}")
            lines.append(f"   description: {resource['description']}")
            lines.append(f"   mime_type: {resource['mime_type']}")

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={"count": len(resources), "resources": resources},
        )

    def _read_resource(self, arguments: Dict[str, Any]) -> ToolResult:
        uri = arguments.get("uri", "")

        if not uri:
            return ToolResult(
                content="MCP read_resource 失败：uri 不能为空。",
                success=False,
                error="Missing uri",
            )

        return self.client.read_resource(uri)

    def _list_prompts(self) -> ToolResult:
        prompts = self.client.list_prompts()

        if not prompts:
            return ToolResult(
                content="MCP server 当前没有暴露任何 prompt。",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"MCP server 暴露了 {len(prompts)} 个 prompt："]

        for index, prompt in enumerate(prompts, start=1):
            lines.append("")
            lines.append(f"{index}. {prompt['name']}")
            lines.append(f"   description: {prompt['description']}")

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={"count": len(prompts), "prompts": prompts},
        )

    def _get_prompt(self, arguments: Dict[str, Any]) -> ToolResult:
        prompt_name = arguments.get("prompt_name", "")

        if not prompt_name:
            return ToolResult(
                content="MCP get_prompt 失败：prompt_name 不能为空。",
                success=False,
                error="Missing prompt_name",
            )

        return self.client.get_prompt(prompt_name)

    def _history(self, arguments: Dict[str, Any]) -> ToolResult:
        limit = int(arguments.get("limit", 20))
        text = self.client.get_call_history_text(limit=limit)

        return ToolResult(
            content=text,
            success=True,
            metadata={"limit": limit},
        )

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        action = arguments.get("action", "")

        try:
            if action == "list_tools":
                return self._list_tools()

            if action == "call_tool":
                return self._call_tool(arguments)

            if action == "list_resources":
                return self._list_resources()

            if action == "read_resource":
                return self._read_resource(arguments)

            if action == "list_prompts":
                return self._list_prompts()

            if action == "get_prompt":
                return self._get_prompt(arguments)

            if action == "history":
                return self._history(arguments)

            return ToolResult(
                content=f"未知 MCP 操作：{action}",
                success=False,
                error=f"Unknown MCP action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"MCP 操作失败：{e}",
                success=False,
                error=str(e),
            )