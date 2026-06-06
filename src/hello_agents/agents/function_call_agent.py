"""
FunctionCallAgent implementation.

FunctionCallAgent uses native model tool calling.

Compared with ReActAgent:
- ReActAgent parses text like "Action: calculator".
- FunctionCallAgent uses structured tool calls returned by the model.
"""

import json
from typing import Any, Dict, Optional

from src.hello_agents.core.agent import Agent
from src.hello_agents.core.config import AgentConfig
from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.core.message import Message
from src.hello_agents.tools.registry import ToolRegistry


class FunctionCallAgent(Agent):
    """
    Agent that uses native tool calling.

    Pipeline:
    1. Send user message and tool schemas to the model.
    2. If the model returns tool calls, execute them.
    3. Send tool results back to the model.
    4. Repeat until the model returns a final answer.
    """

    def __init__(
        self,
        tool_registry: ToolRegistry,
        llm: Optional[HelloAgentsLLM] = None,
        config: Optional[AgentConfig] = None,
    ):
        self.tool_registry = tool_registry

        if config is None:
            config = AgentConfig(
                name="function_call_agent",
                description="An agent using native model function calling.",
                system_prompt=(
                "你是一个使用工具完成任务的 AI Agent。"
                "当需要事实查询或数学计算时，请调用可用工具。"
                "当用户要求记住信息、查询过去偏好或学习进度时，请使用 memory 工具。"
                "当问题需要基于外部文档、教程内容或知识库回答时，请使用 rag 工具。"
                "当已经获得足够信息时，请直接给出最终答案。"
                ),
                max_steps=6,
                verbose=True,
            )

        super().__init__(llm=llm, config=config)

    def _parse_arguments(self, arguments_text: str) -> Dict[str, Any]:
        """
        Parse tool call arguments from JSON string.
        """
        if not arguments_text:
            return {}

        try:
            return json.loads(arguments_text)
        except json.JSONDecodeError:
            return {
                "input": arguments_text,
            }

    def run(self, user_input: str) -> str:
        """
        Run the function-calling loop.
        """
        messages = [
            Message.system(self.config.system_prompt),
            Message.user(user_input),
        ]

        tools = self.tool_registry.to_openai_tool_schemas()

        for step in range(1, self.config.max_steps + 1):
            if self.config.verbose:
                print(f"\n========== FunctionCallAgent Step {step} ==========")

            assistant_message = self.llm.chat_with_tools(
                messages=messages,
                tools=tools,
                tool_choice="auto",
                temperature=0.0,
            )

            tool_calls = []
            if assistant_message.metadata:
                tool_calls = assistant_message.metadata.get("tool_calls", [])

            if self.config.verbose:
                print("\n[Assistant Message]")
                print(assistant_message.content)
                print("\n[Tool Calls]")
                print(json.dumps(tool_calls, ensure_ascii=False, indent=2))

            messages.append(assistant_message)

            if not tool_calls:
                final_answer = assistant_message.content

                self.add_message(Message.user(user_input))
                self.add_message(
                    Message.assistant(
                        final_answer,
                        metadata={
                            "agent": self.name,
                            "mode": "function_call",
                        },
                    )
                )

                if self.config.verbose:
                    print("\n[Final Answer]")
                    print(final_answer)

                return final_answer

            for tool_call in tool_calls:
                tool_call_id = tool_call["id"]
                function = tool_call["function"]
                tool_name = function["name"]
                arguments_text = function.get("arguments", "{}")

                arguments = self._parse_arguments(arguments_text)

                if self.config.verbose:
                    print("\n[Executing Tool]")
                    print(f"tool_call_id: {tool_call_id}")
                    print(f"tool_name   : {tool_name}")
                    print(f"arguments   : {arguments}")

                tool_result = self.tool_registry.run_tool(
                    name=tool_name,
                    arguments=arguments,
                )

                if self.config.verbose:
                    print("\n[Tool Result]")
                    print(tool_result.content)

                tool_message = Message.tool(
                    content=tool_result.content,
                    tool_call_id=tool_call_id,
                    tool_name=tool_name,
                    metadata={
                        "success": tool_result.success,
                        "error": tool_result.error,
                        "tool_name": tool_name,
                    },
                )

                messages.append(tool_message)

        final_answer = (
            "FunctionCallAgent stopped because it reached the maximum number of steps."
        )

        self.add_message(Message.user(user_input))
        self.add_message(
            Message.assistant(
                final_answer,
                metadata={
                    "agent": self.name,
                    "mode": "function_call",
                    "stopped_reason": "max_steps",
                },
            )
        )

        return final_answer