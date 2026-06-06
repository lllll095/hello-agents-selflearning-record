"""
Message system for HelloAgents.

This module defines the unified message format used inside the framework.
All agents and LLM clients should communicate through Message objects.
"""

from datetime import datetime
from typing import Any, Dict, Literal, Optional

from pydantic import BaseModel, Field


MessageRole = Literal["system", "user", "assistant", "tool"]


class Message(BaseModel):
    """
    A unified message object.

    Parameters
    ----------
    content:
        Message content.

    role:
        Message role:
        - system
        - user
        - assistant
        - tool

    timestamp:
        Creation time of the message.

    metadata:
        Optional extra information.

        For tool calling, metadata may include:
        - tool_calls
        - tool_call_id
        - tool_name
    """

    content: str
    role: MessageRole
    timestamp: datetime = Field(default_factory=datetime.now)
    metadata: Optional[Dict[str, Any]] = None

    @classmethod
    def system(cls, content: str, metadata: Optional[Dict[str, Any]] = None) -> "Message":
        return cls(role="system", content=content, metadata=metadata)

    @classmethod
    def user(cls, content: str, metadata: Optional[Dict[str, Any]] = None) -> "Message":
        return cls(role="user", content=content, metadata=metadata)

    @classmethod
    def assistant(cls, content: str, metadata: Optional[Dict[str, Any]] = None) -> "Message":
        return cls(role="assistant", content=content, metadata=metadata)

    @classmethod
    def tool(
        cls,
        content: str,
        tool_call_id: Optional[str] = None,
        tool_name: Optional[str] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> "Message":
        """
        Create a tool message.

        tool_call_id is needed by OpenAI-compatible tool calling APIs
        to connect the tool result with the assistant tool call.
        """
        final_metadata = metadata.copy() if metadata else {}

        if tool_call_id is not None:
            final_metadata["tool_call_id"] = tool_call_id

        if tool_name is not None:
            final_metadata["tool_name"] = tool_name

        return cls(role="tool", content=content, metadata=final_metadata)

    def to_openai_message(self) -> Dict[str, Any]:
        """
        Convert the Message object to OpenAI-compatible message format.

        Basic example:
        {
            "role": "user",
            "content": "Hello"
        }

        Tool calling examples may include:
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [...]
        }

        or:

        {
            "role": "tool",
            "content": "...",
            "tool_call_id": "call_xxx"
        }
        """
        data: Dict[str, Any] = {
            "role": self.role,
            "content": self.content,
        }

        if self.metadata:
            if "tool_calls" in self.metadata:
                data["tool_calls"] = self.metadata["tool_calls"]

            if "tool_call_id" in self.metadata:
                data["tool_call_id"] = self.metadata["tool_call_id"]

            if "name" in self.metadata:
                data["name"] = self.metadata["name"]

        return data