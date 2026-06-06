"""
Custom exceptions for HelloAgents.

A framework should define its own exception hierarchy so that
upper-level applications can catch and handle errors consistently.
"""


class HelloAgentsError(Exception):
    """Base exception for all HelloAgents errors."""


class ConfigError(HelloAgentsError):
    """Raised when configuration is invalid or incomplete."""


class LLMError(HelloAgentsError):
    """Raised when LLM calling fails."""


class AgentError(HelloAgentsError):
    """Raised when an Agent fails during execution."""


class MessageError(HelloAgentsError):
    """Raised when message construction or conversion fails."""


class ToolError(HelloAgentsError):
    """Raised when tool execution fails."""