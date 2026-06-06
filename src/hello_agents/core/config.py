"""
Configuration system for HelloAgents.

This module centralizes model and agent configuration.
"""

import os
from typing import Optional

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from src.hello_agents.core.exceptions import ConfigError


class LLMConfig(BaseModel):
    """
    Configuration for LLM calling.

    This class is designed for OpenAI-compatible APIs first.
    It can work with:
    - OpenAI
    - DashScope OpenAI-compatible endpoint
    - DeepSeek OpenAI-compatible endpoint
    - AIHubMix OpenAI-compatible endpoint
    - local OpenAI-compatible servers
    """

    provider: str = "openai_compatible"
    model: str
    api_key: str
    base_url: Optional[str] = None

    temperature: float = 0.0
    max_tokens: Optional[int] = None
    timeout: float = 60.0
    max_retries: int = 3

    @classmethod
    def from_env(cls) -> "LLMConfig":
        """
        Build LLMConfig from environment variables.

        Required:
        - OPENAI_API_KEY
        - OPENAI_MODEL

        Optional:
        - OPENAI_BASE_URL
        - OPENAI_PROVIDER
        - OPENAI_TEMPERATURE
        - OPENAI_MAX_TOKENS
        """
        load_dotenv()

        api_key = os.getenv("OPENAI_API_KEY")
        model = os.getenv("OPENAI_MODEL")
        base_url = os.getenv("OPENAI_BASE_URL")
        provider = os.getenv("OPENAI_PROVIDER", "openai_compatible")

        if not api_key:
            raise ConfigError("OPENAI_API_KEY is missing.")

        if not model:
            raise ConfigError("OPENAI_MODEL is missing.")

        temperature = float(os.getenv("OPENAI_TEMPERATURE", "0.0"))

        max_tokens_text = os.getenv("OPENAI_MAX_TOKENS")
        max_tokens = int(max_tokens_text) if max_tokens_text else None

        return cls(
            provider=provider,
            model=model,
            api_key=api_key,
            base_url=base_url or None,
            temperature=temperature,
            max_tokens=max_tokens,
        )


class AgentConfig(BaseModel):
    """
    General configuration for agents.
    """

    name: str = "hello_agent"
    description: str = "A HelloAgents framework agent."

    system_prompt: str = "You are a helpful AI agent."
    max_steps: int = 6
    verbose: bool = True

    temperature: float = 0.0

    stop_on_error: bool = True