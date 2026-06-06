"""
Conversation summarizer for HelloAgents.

This module provides lightweight context compression.

Goal:
- Keep recent interaction details in memory.
- Compress older interaction turns into a running summary.
- Inject the running summary into ContextBuilder instead of passing all history.
"""

from dataclasses import dataclass
from datetime import datetime
from typing import List, Optional

from src.hello_agents.core.llm import HelloAgentsLLM


@dataclass
class ConversationTurn:
    """
    One user-agent interaction turn.
    """

    user_input: str
    agent_answer: str
    created_at: datetime

    def to_text(self) -> str:
        """
        Render this turn as text.
        """
        return (
            f"[Turn at {self.created_at.isoformat()}]\n"
            f"User: {self.user_input}\n"
            f"Agent: {self.agent_answer}"
        )


class ConversationSummarizer:
    """
    Maintain a compressed running summary of a conversation.

    It stores recent turns temporarily. When the number of recent turns exceeds
    a threshold, it summarizes them into a running summary and clears the buffer.
    """

    def __init__(
        self,
        llm: Optional[HelloAgentsLLM] = None,
        max_recent_turns: int = 4,
        max_summary_chars: int = 3000,
    ):
        self.llm = llm or HelloAgentsLLM()
        self.max_recent_turns = max_recent_turns
        self.max_summary_chars = max_summary_chars

        self.running_summary: str = ""
        self.recent_turns: List[ConversationTurn] = []

    def add_turn(self, user_input: str, agent_answer: str) -> None:
        """
        Add one conversation turn.
        """
        self.recent_turns.append(
            ConversationTurn(
                user_input=user_input,
                agent_answer=agent_answer,
                created_at=datetime.now(),
            )
        )

    def should_summarize(self) -> bool:
        """
        Decide whether recent turns should be compressed.
        """
        return len(self.recent_turns) >= self.max_recent_turns

    def _fallback_summarize(self) -> str:
        """
        Fallback summarization if LLM summarization fails.
        """
        recent_text = "\n\n".join(turn.to_text() for turn in self.recent_turns)

        combined = (
            f"{self.running_summary}\n\n"
            f"Recent interaction summary fallback:\n"
            f"{recent_text}"
        ).strip()

        if len(combined) > self.max_summary_chars:
            combined = combined[-self.max_summary_chars :]

        return combined

    def summarize_now(self) -> str:
        """
        Summarize recent turns into running_summary.
        """
        if not self.recent_turns:
            return self.running_summary

        recent_text = "\n\n".join(turn.to_text() for turn in self.recent_turns)

        system_message = """
你是一个上下文压缩器。

你的任务是把多轮 Agent 对话压缩成简洁、准确、可继续使用的会话摘要。

要求：
- 用中文输出。
- 保留用户长期偏好。
- 保留当前任务目标和进度。
- 保留已经形成的重要结论。
- 保留尚未完成的 TODO。
- 删除重复寒暄和无关细节。
- 不要编造原文中没有的信息。
"""

        user_message = f"""
已有会话摘要：

{self.running_summary if self.running_summary else "暂无。"}

最近对话：

{recent_text}

请生成更新后的会话摘要。
"""

        try:
            summary = self.llm.generate(
                user_message=user_message,
                system_message=system_message,
                temperature=0.0,
            )
        except Exception:
            summary = self._fallback_summarize()

        if len(summary) > self.max_summary_chars:
            summary = summary[: self.max_summary_chars]

        self.running_summary = summary
        self.recent_turns = []

        return self.running_summary

    def get_context_text(self) -> str:
        """
        Return current summary plus recent unsummarized turns.
        """
        parts = []

        if self.running_summary:
            parts.append("## Running Summary\n" + self.running_summary)

        if self.recent_turns:
            recent_text = "\n\n".join(turn.to_text() for turn in self.recent_turns)
            parts.append("## Recent Turns\n" + recent_text)

        return "\n\n".join(parts).strip()

    def clear(self) -> None:
        """
        Clear summary and recent turns.
        """
        self.running_summary = ""
        self.recent_turns = []