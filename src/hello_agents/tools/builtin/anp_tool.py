"""
ANPTool for HelloAgents.

This tool exposes local ANP-style discovery and routing to ReActAgent.

Supported actions:
- list_agents
- discover_agents
- route_task
- send_task
"""

from typing import Any, Dict, Optional

from src.hello_agents.protocols import LocalANPDirectory, LocalANPRouter
from src.hello_agents.tools.base import BaseTool, ToolParameter, ToolResult


class ANPTool(BaseTool):
    """
    Tool wrapper for local ANP-style agent discovery and routing.
    """

    def __init__(
        self,
        directory: LocalANPDirectory,
        router: LocalANPRouter,
        local_agent_id: str = "main_agent",
    ):
        super().__init__(
            name="anp",
            description=(
                "本地 ANP 风格 Agent 网络工具。可以列出 Agent、发现合适 Agent、"
                "根据任务路由 Agent，并通过 A2A 发送任务。"
            ),
            parameters=[
                ToolParameter(
                    name="action",
                    type="string",
                    description="操作类型：list_agents/discover_agents/route_task/send_task。",
                    required=True,
                ),
                ToolParameter(
                    name="query",
                    type="string",
                    description="发现 Agent 时的查询词，用于 discover_agents。",
                    required=False,
                ),
                ToolParameter(
                    name="task",
                    type="string",
                    description="要路由或发送的任务内容。",
                    required=False,
                ),
                ToolParameter(
                    name="required_skill",
                    type="string",
                    description="需要的技能名称或描述，用于路由。",
                    required=False,
                ),
                ToolParameter(
                    name="target_agent_id",
                    type="string",
                    description="目标 Agent ID。提供时直接发送；不提供时自动路由。",
                    required=False,
                ),
                ToolParameter(
                    name="task_type",
                    type="string",
                    description="任务类型，例如 paper_qa、memory_search、note_search。",
                    required=False,
                ),
                ToolParameter(
                    name="limit",
                    type="number",
                    description="发现结果数量限制。",
                    required=False,
                ),
            ],
        )

        self.directory = directory
        self.router = router
        self.local_agent_id = local_agent_id

    def _list_agents(self) -> ToolResult:
        records = self.directory.list_records()

        if not records:
            return ToolResult(
                content="ANP 目录中暂无 Agent。",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"ANP 目录中共有 {len(records)} 个 Agent："]

        for index, record in enumerate(records, start=1):
            lines.append("")
            lines.append(f"{index}. {record.card.agent_id}")
            lines.append(f"   name: {record.card.name}")
            lines.append(f"   endpoint: {record.endpoint_type}:{record.endpoint_id}")
            lines.append(f"   tags: {', '.join(record.tags) if record.tags else 'None'}")
            lines.append(f"   description: {record.card.description}")

            if record.card.skills:
                lines.append("   skills:")
                for skill in record.card.skills:
                    lines.append(f"   - {skill.name}: {skill.description}")

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(records),
                "agent_ids": [record.card.agent_id for record in records],
            },
        )

    def _discover_agents(self, arguments: Dict[str, Any]) -> ToolResult:
        query = arguments.get("query", "")
        required_skill = arguments.get("required_skill")
        limit = int(arguments.get("limit", 5))

        if not query and not required_skill:
            return ToolResult(
                content="发现 Agent 失败：query 或 required_skill 至少提供一个。",
                success=False,
                error="Missing query or required_skill",
            )

        results = self.directory.discover(
            query=query or required_skill,
            required_skill=required_skill,
            limit=limit,
        )

        if not results:
            return ToolResult(
                content="没有发现匹配的 Agent。",
                success=True,
                metadata={"count": 0},
            )

        lines = [f"发现 {len(results)} 个候选 Agent："]

        for index, result in enumerate(results, start=1):
            record = result.record
            lines.append("")
            lines.append(f"{index}. {record.card.agent_id}")
            lines.append(f"   name: {record.card.name}")
            lines.append(f"   score: {result.score:.2f}")
            lines.append(f"   reason: {result.reason}")
            lines.append(f"   description: {record.card.description}")

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "count": len(results),
                "agent_ids": [result.record.card.agent_id for result in results],
                "scores": [result.score for result in results],
            },
        )

    def _route_task(self, arguments: Dict[str, Any]) -> ToolResult:
        task = arguments.get("task", "")
        required_skill = arguments.get("required_skill")

        if not task:
            return ToolResult(
                content="路由任务失败：task 不能为空。",
                success=False,
                error="Missing task",
            )

        route_result = self.directory.route(
            task=task,
            required_skill=required_skill,
        )

        if route_result.selected_agent_id is None:
            return ToolResult(
                content=f"路由失败：{route_result.reason}",
                success=False,
                error="Routing failed",
                metadata={
                    "task": task,
                    "reason": route_result.reason,
                },
            )

        lines = []
        lines.append("ANP 路由结果：")
        lines.append(f"- selected_agent_id: {route_result.selected_agent_id}")
        lines.append(f"- score: {route_result.score:.2f}")
        lines.append(f"- reason: {route_result.reason}")

        if route_result.candidates:
            lines.append("")
            lines.append("候选 Agent：")
            for index, candidate in enumerate(route_result.candidates, start=1):
                lines.append(
                    f"{index}. {candidate.record.card.agent_id} "
                    f"score={candidate.score:.2f} reason={candidate.reason}"
                )

        return ToolResult(
            content="\n".join(lines),
            success=True,
            metadata={
                "selected_agent_id": route_result.selected_agent_id,
                "score": route_result.score,
                "reason": route_result.reason,
            },
        )

    def _send_task(self, arguments: Dict[str, Any]) -> ToolResult:
        task = arguments.get("task", "")
        target_agent_id = arguments.get("target_agent_id")
        required_skill = arguments.get("required_skill")
        task_type = arguments.get("task_type", "general")

        if not task:
            return ToolResult(
                content="发送任务失败：task 不能为空。",
                success=False,
                error="Missing task",
            )

        response, route_result = self.router.send_task(
            sender_agent_id=self.local_agent_id,
            task=task,
            target_agent_id=target_agent_id,
            required_skill=required_skill,
            task_type=task_type,
        )

        content = (
            f"[ANP Route]\n"
            f"selected_agent_id={route_result.selected_agent_id}\n"
            f"score={route_result.score:.2f}\n"
            f"reason={route_result.reason}\n\n"
            f"[Agent Response]\n"
            f"{response.content}"
        )

        return ToolResult(
            content=content,
            success=response.success,
            error=response.error,
            metadata={
                "selected_agent_id": route_result.selected_agent_id,
                "route_score": route_result.score,
                "route_reason": route_result.reason,
                "source_agent_id": response.source_agent_id,
                "target_agent_id": response.target_agent_id,
                "task_type": task_type,
                **response.metadata,
            },
        )

    def run(self, arguments: Dict[str, Any]) -> ToolResult:
        action = arguments.get("action", "")

        try:
            if action == "list_agents":
                return self._list_agents()

            if action == "discover_agents":
                return self._discover_agents(arguments)

            if action == "route_task":
                return self._route_task(arguments)

            if action == "send_task":
                return self._send_task(arguments)

            return ToolResult(
                content=f"未知 ANP 操作：{action}",
                success=False,
                error=f"Unknown ANP action: {action}",
            )

        except Exception as e:
            return ToolResult(
                content=f"ANP 操作失败：{e}",
                success=False,
                error=str(e),
            )