"""
Base tool abstractions for HelloAgents.

This module defines:
- ToolParameter
- ToolResult
- BaseTool
- FunctionTool

The goal is to make all tools share the same interface.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Optional


@dataclass
class ToolParameter:
    """
    Description of one tool parameter.

    Attributes
    ----------
    name:
        Parameter name.

    type:
        Parameter type description, such as "string", "number", "boolean".

    description:
        Human-readable explanation of the parameter.

    required:
        Whether this parameter is required.
    """

    name: str
    type: str
    description: str
    required: bool = True


@dataclass
class ToolResult:
    """
    Standard result returned by every tool.

    Attributes
    ----------
    content:
        Text observation returned to the Agent.

    success:
        Whether the tool call succeeded.

    error:
        Error message if the tool failed.

    metadata:
        Additional structured information.
    """

    content: str
    success: bool = True
    error: Optional[str] = None
    metadata: Dict[str, Any] = field(default_factory=dict)


class BaseTool(ABC):
    """
    Abstract base class for all HelloAgents tools.

    Every tool should have:
    - name
    - description
    - parameters
    - run(arguments)
    """

    name: str
    description: str
    parameters: List[ToolParameter]

    def __init__(
        self,
        name: str,
        description: str,
        parameters: Optional[List[ToolParameter]] = None,
    ):
        self.name = name
        self.description = description
        self.parameters = parameters or []

    @abstractmethod
    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute the tool with structured arguments.
        """
        raise NotImplementedError

    def run_from_text(self, text: str) -> ToolResult:
        """
        Execute the tool from a single text input.

        This method supports two common cases:

        1. ReAct-style plain text input:
        Action Input: 2 * 5

        If the tool has exactly one required parameter, the text will be
        mapped to that parameter.

        2. ReAct-style JSON input:
        Action Input: {"action": "add", "content": "remember this"}

        If the text is valid JSON object, it will be parsed and passed
        directly to run(arguments).

        This makes ReActAgent compatible with tools that have multiple
        parameters, such as MemoryTool.
        """
        import json

        text = text.strip()

        # Case 1: the action input is a JSON object.
        if text.startswith("{") and text.endswith("}"):
            try:
                arguments = json.loads(text)
                if isinstance(arguments, dict):
                    return self.run(arguments)
            except json.JSONDecodeError:
                pass

        # Case 2: the action input is plain text.
        required_params = [p for p in self.parameters if p.required]

        if len(required_params) == 1:
            param_name = required_params[0].name
            return self.run({param_name: text})
        
        return self.run({"input": text})

    def render_description(self) -> str:
        """
        Render tool description for system prompts.
        """
        if not self.parameters:
            parameters_text = "    - None"
        else:
            parameter_lines = []
            for param in self.parameters:
                required_text = "required" if param.required else "optional"
                parameter_lines.append(
                    f"    - {param.name} ({param.type}, {required_text}): {param.description}"
                )
            parameters_text = "\n".join(parameter_lines)

        return (
            f"Tool name: {self.name}\n"
            f"Description: {self.description}\n"
            f"Parameters:\n{parameters_text}"
        )

    def to_openai_tool_schema(self) -> Dict[str, Any]:
        """
        Convert this tool to an OpenAI-compatible tool schema.

        This will be useful when we implement FunctionCallAgent.
        """
        properties = {}
        required = []

        for param in self.parameters:
            properties[param.name] = {
                "type": param.type,
                "description": param.description,
            }

            if param.required:
                required.append(param.name)

        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": properties,
                    "required": required,
                },
            },
        }


class FunctionTool(BaseTool):
    """
    Wrap a normal Python function as a HelloAgents tool.
    """

    def __init__(
        self,
        name: str,
        description: str,
        parameters: List[ToolParameter],
        func: Callable[..., Any],
    ):
        super().__init__(
            name=name,
            description=description,
            parameters=parameters,
        )
        self.func = func

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        """
        Execute the wrapped Python function.
        """
        try:
            result = self.func(**arguments)
            return ToolResult(content=str(result), success=True)

        except Exception as e:
            return ToolResult(
                content=f"Tool execution failed: {e}",
                success=False,
                error=str(e),
            )