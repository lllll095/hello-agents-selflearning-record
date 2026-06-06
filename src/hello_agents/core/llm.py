"""
HelloAgents LLM module.

This module defines HelloAgentsLLM, the central interface between
agents and large language models.
"""

from typing import Any, Dict, List, Optional

from openai import OpenAI

from src.hello_agents.core.config import LLMConfig
from src.hello_agents.core.exceptions import LLMError
from src.hello_agents.core.message import Message


class HelloAgentsLLM:
    """
    Central LLM client for HelloAgents.

    It accepts framework-level Message objects and sends them to
    an OpenAI-compatible chat completion API.
    """

    def __init__(self, config: Optional[LLMConfig] = None):
        self.config = config or LLMConfig.from_env()

        client_kwargs = {
            "api_key": self.config.api_key,
            "timeout": self.config.timeout,
            "max_retries": self.config.max_retries,
        }

        if self.config.base_url:
            client_kwargs["base_url"] = self.config.base_url

        self.client = OpenAI(**client_kwargs)

    def chat(
        self,
        messages: List[Message],
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Message:
        """
        Send messages to the LLM and return an assistant Message.
        """
        request_kwargs = {
            "model": self.config.model,
            "messages": [message.to_openai_message() for message in messages],
            "temperature": self.config.temperature if temperature is None else temperature,
        }

        final_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens

        if final_max_tokens is not None:
            request_kwargs["max_tokens"] = final_max_tokens

        try:
            response = self.client.chat.completions.create(**request_kwargs)
            content = response.choices[0].message.content or ""

            return Message.assistant(
                content=content,
                metadata={
                    "model": self.config.model,
                    "provider": self.config.provider,
                },
            )

        except Exception as e:
            raise LLMError(f"LLM call failed: {e}") from e

    def chat_with_tools(
        self,
        messages: List[Message],
        tools: List[Dict[str, Any]],
        tool_choice: str | Dict[str, Any] = "auto",
        temperature: Optional[float] = None,
        max_tokens: Optional[int] = None,
    ) -> Message:
        """
        Send messages and tool schemas to the LLM.

        If the model decides to call a tool, the returned assistant Message
        will contain tool call information in metadata["tool_calls"].

        Parameters
        ----------
        messages:
            Framework-level messages.

        tools:
            OpenAI-compatible tool schemas.

        tool_choice:
            Usually "auto". It lets the model decide whether to call tools.

        Returns
        -------
        Message
            Assistant message with optional tool_calls metadata.
        """
        request_kwargs = {
            "model": self.config.model,
            "messages": [message.to_openai_message() for message in messages],
            "tools": tools,
            "tool_choice": tool_choice,
            "temperature": self.config.temperature if temperature is None else temperature,
        }

        final_max_tokens = self.config.max_tokens if max_tokens is None else max_tokens

        if final_max_tokens is not None:
            request_kwargs["max_tokens"] = final_max_tokens

        try:
            response = self.client.chat.completions.create(**request_kwargs)
            raw_message = response.choices[0].message

            content = raw_message.content or ""

            tool_calls = []

            if raw_message.tool_calls:
                for tool_call in raw_message.tool_calls:
                    tool_calls.append(
                        {
                            "id": tool_call.id,
                            "type": tool_call.type,
                            "function": {
                                "name": tool_call.function.name,
                                "arguments": tool_call.function.arguments,
                            },
                        }
                    )

            metadata = {
                "model": self.config.model,
                "provider": self.config.provider,
            }

            if tool_calls:
                metadata["tool_calls"] = tool_calls

            return Message.assistant(
                content=content,
                metadata=metadata,
            )

        except Exception as e:
            raise LLMError(f"LLM tool call failed: {e}") from e

    def generate(
        self,
        user_message: str,
        system_message: str = "You are a helpful assistant.",
        temperature: Optional[float] = None,
    ) -> str:
        """
        Convenience method for simple one-turn generation.
        """
        messages = [
            Message.system(system_message),
            Message.user(user_message),
        ]

        assistant_message = self.chat(
            messages=messages,
            temperature=temperature,
        )

        return assistant_message.content