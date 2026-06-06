"""
A2ATool for HelloAgents.

This tool exposes local Agent-to-Agent communication to ReActAgent.

Supported actions:
- list_agents
- get_agent_card
- find_agents
- send_message
"""

from typing import Any, Dict, Optional

from src.hello_agents.protocols import LocalA2ANetwork
from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class A2ATool(BaseTool):
    """
    Tool wrapper for local A2A communication.
    """

    def __init__(
        self,
        network: LocalA2ANetwork,
        local_agent_id: str = "main_agent",
    ):
        super().__init__(
            name="a2a",
            description=(
                "本地 Agent-to-Agent 通信工具。可以发现其他 Agent，查看 AgentCard，"
                "并向专业 Agent 发送任务消息。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="操作类型：list_agents/get_agent_card/find_agents/send_message。",
                    required=True,
                ),
                ToolParameter(
                    name="target_agent_id",
                    type="string",
                    description="目标 Agent ID，用于 get_agent_card 或 send_message。",
                    required=False,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="用于 find_agents 的搜索关键词。",
                    required=False,
                ),
                ToolParameter(
                    name="message",
                    type="string",
                    description="要发送给目标 Agent 的任务消息。",
                    required=False,
                ),
                ToolParameter(
                    name="task_type",
                    type="string",
                    description="任务类型，例如 paper_qa、memory_search、note_search。",
                    required=False,
                ),
            ],
        )

        self.network = network
        self.local_agent_id = local_agent_id

    def _list_agents(self) -> ToolResult:
        cards = self.network.list_cards()

        if not cards:
            return ToolResult(
                content="当前没有注册任何可通信 Agent。",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"当前共有 {len(cards)} 个可通信 Agent："]

        for index, card in enumerate(cards, start=1):
            lines.append("")
            lines.append(f"{index}. {card.agent_id}")
            lines.append(f"   name: {card.name}")
            lines.append(f"   description: {card.description}")

            if card.skills:
                lines.append("   skills:")
                for skill in card.skills:
                    lines.append(f"   - {skill.name}: {skill.description}")

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(cards),
                "agent_ids": [card.agent_id for card in cards],
            },
        )

    def _get_agent_card(self, arguments: Dict[str, Any]) -> ToolResult:
        target_agent_id = arguments.get("target_agent_id", "")

        if not target_agent_id:
            return ToolResult(
                content="获取 AgentCard 失败：target_agent_id 不能为空。",
                success=False,
                error="Missing target_agent_id",
            )

        card = self.network.get_card(target_agent_id)

        if card is None:
            return ToolResult(
                content=f"未找到 Agent：{target_agent_id}",
                success=False,
                error="Agent not found",
            )

        return ToolResult(
            content=card.render_text(),
            success=True,
            metadata={
                "agent_id": card.agent_id,
                "name": card.name,
            },
        )

    def _find_agents(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")

        if not query:
            return ToolResult(
                content="搜索 Agent 失败：query 不能为空。",
                success=False,
                error="Missing query",
            )

        cards = self.network.find_agents(query)

        if not cards:
            return ToolResult(
                content=f"没有找到匹配的 Agent：{query}",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"找到 {len(cards)} 个匹配 Agent："]

        for index, card in enumerate(cards, start=1):
            lines.append("")
            lines.append(f"{index}. {card.agent_id}")
            lines.append(f"   name: {card.name}")
            lines.append(f"   description: {card.description}")

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(cards),
                "agent_ids": [card.agent_id for card in cards],
            },
        )

    def _send_message(self, arguments: Dict[str, Any]) -> ToolResult:
        target_agent_id = arguments.get("target_agent_id", "")
        message = arguments.get("message", "")
        task_type = arguments.get("task_type", "general")

        if not target_agent_id:
            return ToolResult(
                content="发送消息失败：target_agent_id 不能为空。",
                success=False,
                error="Missing target_agent_id",
            )

        if not message:
            return ToolResult(
                content="发送消息失败：message 不能为空。",
                success=False,
                error="Missing message",
            )

        response = self.network.send_message(
            sender_agent_id=self.local_agent_id,
            target_agent_id=target_agent_id,
            content=message,
            task_type=task_type,
        )

        return ToolResult(
            content=response.content,
            success=response.success,
            error=response.error,
            metadata={
                "source_agent_id": response.source_agent_id,
                "target_agent_id": response.target_agent_id,
                "task_type": task_type,
                "response_id": response.id,
                **response.metadata,
            },
        )

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        action = arguments.get("action", "")

        try:
            if action == "list_agents":
                return self._list_agents()

            if action == "get_agent_card":
                return self._get_agent_card(arguments)

            if action == "find_agents":
                return self._find_agents(arguments)

            if action == "send_message":
                return self._send_message(arguments)

            return ToolResult(
                content=f"未知 A2A 操作：{action}",
                success=False,
                error=f"Unknown A2A action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"A2A 操作失败：{e}",
                success=False,
                error=str(e),
            )