"""
Local MCP-style protocol implementation for HelloAgents.

This is a lightweight in-process MCP-style server/client.

It is not a full official MCP implementation.
It is designed to teach the core ideas:

- standardized tool listing
- standardized tool calling
- standardized resource listing / reading
- standardized prompt listing / reading

MCP conceptually connects an Agent to tools, resources, and prompts.
"""

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from src.hello_agents.tools.base import BaseTool, ToolResult


@dataclass
class MCPResource:
    """
    One MCP-style resource.

    A resource is readable context, such as:
    - project summary
    - config
    - file content
    - database schema
    """

    uri: str
    name: str
    description: str
    content: str
    mime_type: str = "text/plain"
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPPrompt:
    """
    One MCP-style prompt template.
    """

    name: str
    description: str
    template: str
    metadata: Dict[str, Any] = field(default_factory=dict)


@dataclass
class MCPToolCallRecord:
    """
    One MCP tool call record.
    """

    tool_name: str
    arguments: Dict[str, Any]
    success: bool
    content: str
    error: Optional[str] = None
    created_at: datetime = field(default_factory=datetime.now)


ResourceProvider = Callable[[], MCPResource]


class LocalMCPServer:
    """
    A local MCP-style server.

    Responsibilities:
    - expose tools
    - expose resources
    - expose prompts
    - record tool calls
    """

    def __init__(self, server_name: str = "local_mcp_server"):
        self.server_name = server_name

        self.tools: Dict[str, BaseTool] = {}
        self.resources: Dict[str, MCPResource | ResourceProvider] = {}
        self.prompts: Dict[str, MCPPrompt] = {}
        self.call_history: List[MCPToolCallRecord] = []

    # ------------------------------------------------------------------
    # Tool operations
    # ------------------------------------------------------------------

    def register_tool(self, tool: BaseTool) -> None:
        """
        Register one tool.
        """
        if tool.name in self.tools:
            raise ValueError(f"MCP tool already registered: {tool.name}")

        self.tools[tool.name] = tool

    def list_tools(self) -> List[Dict[str, Any]]:
        """
        List exposed tools.
        """
        return [
            {
                "name": tool.name,
                "description": tool.description,
                "parameters": [
                    {
                        "name": param.name,
                        "type": param.type,
                        "description": param.description,
                        "required": param.required,
                    }
                    for param in tool.parameters
                ],
            }
            for tool in self.tools.values()
        ]

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        """
        Call one exposed tool.
        """
        if tool_name not in self.tools:
            result = ToolResult(
                content=f"MCP tool not found: {tool_name}",
                success=False,
                error="Tool not found",
            )

            self.call_history.append(
                MCPToolCallRecord(
                    tool_name=tool_name,
                    arguments=arguments,
                    success=False,
                    content=result.content,
                    error=result.error,
                )
            )

            return result

        tool = self.tools[tool_name]
        result = tool.run(arguments)

        self.call_history.append(
            MCPToolCallRecord(
                tool_name=tool_name,
                arguments=arguments,
                success=result.success,
                content=result.content,
                error=result.error,
            )
        )

        return result

    # ------------------------------------------------------------------
    # Resource operations
    # ------------------------------------------------------------------

    def register_resource(self, resource: MCPResource) -> None:
        """
        Register a static resource.
        """
        if resource.uri in self.resources:
            raise ValueError(f"MCP resource already registered: {resource.uri}")

        self.resources[resource.uri] = resource

    def register_resource_provider(
        self,
        uri: str,
        provider: ResourceProvider,
    ) -> None:
        """
        Register a dynamic resource provider.
        """
        if uri in self.resources:
            raise ValueError(f"MCP resource already registered: {uri}")

        self.resources[uri] = provider

    def _resolve_resource(self, uri: str) -> Optional[MCPResource]:
        """
        Resolve static or dynamic resource.
        """
        value = self.resources.get(uri)

        if value is None:
            return None

        if callable(value):
            return value()

        return value

    def list_resources(self) -> List[Dict[str, Any]]:
        """
        List exposed resources.
        """
        result = []

        for uri in self.resources:
            resource = self._resolve_resource(uri)

            if resource is None:
                continue

            result.append(
                {
                    "uri": resource.uri,
                    "name": resource.name,
                    "description": resource.description,
                    "mime_type": resource.mime_type,
                    "metadata": resource.metadata,
                }
            )

        return result

    def read_resource(self, uri: str) -> ToolResult:
        """
        Read one resource.
        """
        resource = self._resolve_resource(uri)

        if resource is None:
            return ToolResult(
                content=f"MCP resource not found: {uri}",
                success=False,
                error="Resource not found",
            )

        return ToolResult(
            content=resource.content,
            success=True,
            metadata={
                "uri": resource.uri,
                "name": resource.name,
                "mime_type": resource.mime_type,
                **resource.metadata,
            },
        )

    # ------------------------------------------------------------------
    # Prompt operations
    # ------------------------------------------------------------------

    def register_prompt(self, prompt: MCPPrompt) -> None:
        """
        Register one prompt template.
        """
        if prompt.name in self.prompts:
            raise ValueError(f"MCP prompt already registered: {prompt.name}")

        self.prompts[prompt.name] = prompt

    def list_prompts(self) -> List[Dict[str, Any]]:
        """
        List exposed prompts.
        """
        return [
            {
                "name": prompt.name,
                "description": prompt.description,
                "metadata": prompt.metadata,
            }
            for prompt in self.prompts.values()
        ]

    def get_prompt(self, name: str) -> ToolResult:
        """
        Get one prompt template.
        """
        if name not in self.prompts:
            return ToolResult(
                content=f"MCP prompt not found: {name}",
                success=False,
                error="Prompt not found",
            )

        prompt = self.prompts[name]

        return ToolResult(
            content=prompt.template,
            success=True,
            metadata={
                "name": prompt.name,
                "description": prompt.description,
                **prompt.metadata,
            },
        )

    # ------------------------------------------------------------------
    # History
    # ------------------------------------------------------------------

    def get_call_history_text(self, limit: int = 20) -> str:
        """
        Render recent MCP tool call history.
        """
        records = self.call_history[-limit:]

        if not records:
            return "No MCP tool calls yet."

        lines = []

        for index, record in enumerate(records, start=1):
            lines.append(
                f"{index}. tool={record.tool_name}, "
                f"success={record.success}, "
                f"error={record.error}, "
                f"time={record.created_at.isoformat()}"
            )
            lines.append(f"   arguments={record.arguments}")
            lines.append(f"   content_preview={record.content[:200]}")

        return "\n".join(lines)


class LocalMCPClient:
    """
    Local MCP-style client.

    It talks to LocalMCPServer in-process.
    In a real MCP setup, this client could talk to an external MCP server.
    """

    def __init__(self, server: LocalMCPServer):
        self.server = server

    def list_tools(self) -> List[Dict[str, Any]]:
        return self.server.list_tools()

    def call_tool(self, tool_name: str, arguments: Dict[str, Any]) -> ToolResult:
        return self.server.call_tool(tool_name, arguments)

    def list_resources(self) -> List[Dict[str, Any]]:
        return self.server.list_resources()

    def read_resource(self, uri: str) -> ToolResult:
        return self.server.read_resource(uri)

    def list_prompts(self) -> List[Dict[str, Any]]:
        return self.server.list_prompts()

    def get_prompt(self, name: str) -> ToolResult:
        return self.server.get_prompt(name)

    def get_call_history_text(self, limit: int = 20) -> str:
        return self.server.get_call_history_text(limit=limit)