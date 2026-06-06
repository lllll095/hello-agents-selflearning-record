"""
ReActAgent implementation.

ReActAgent follows the pattern:

Thought -> Action -> Observation -> Thought -> ... -> Final Answer

This version uses the formal HelloAgents ToolRegistry.
"""

import re
from typing import Optional, Tuple

from src.hello_agents.core.agent import Agent
from src.hello_agents.core.config import AgentConfig
from src.hello_agents.core.llm import HelloAgentsLLM
from src.hello_agents.core.message import Message
from src.hello_agents.tools.registry import ToolRegistry


class ReActAgent(Agent):
    """
    A ReAct-style agent using ToolRegistry.

    The agent alternates between:
    - reasoning
    - selecting an action
    - executing a tool
    - observing the result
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
                name="react_agent",
                description="A ReAct-style agent with ToolRegistry.",
                system_prompt=self._build_react_system_prompt(),
                max_steps=6,
                verbose=True,
            )

        super().__init__(llm=llm, config=config)

    def _build_react_system_prompt(self) -> str:
        """
        Build the ReAct system prompt from the registered tools.
        """
        tools_text = self.tool_registry.render_tool_descriptions()
        tool_names = ", ".join(self.tool_registry.list_tool_names())

        return f"""
你是一个 ReAct Agent。

你需要通过 Thought、Action、Action Input、Observation 的循环解决问题。

你可以使用以下工具：

{tools_text}

当你需要调用工具时，必须输出：

Thought: 说明你下一步需要做什么。
Action: 工具名，只能是 {tool_names}
Action Input: 工具输入。

当你已经可以回答用户时，必须输出：

Thought: 我已经获得足够信息，可以回答用户。
Final Answer: 最终答案。

注意：
- 如果你不需要继续调用工具，必须输出 Final Answer。
- 禁止只输出 Thought。
- 禁止在没有 Action / Final Answer 的情况下结束。

工具使用规则：
- 每次只能调用一个工具。
- 不要编造 Observation。
- 必须等待工具返回 Observation 后，才能继续推理。
- 如果需要事实信息，调用 search_knowledge。
- 如果需要数学计算，调用 calculator。
- 如果用户要求你“记住”“保存”“以后记得”，调用 memory 工具，action 使用 add。
- 如果用户询问过去告诉过你的信息、偏好、学习进度，调用 memory 工具，action 使用 search。
- 如果问题需要基于外部文档、教程内容、知识库内容回答，调用 rag 工具。
- 如果只是想检索相关片段，rag 的 action 使用 search。
- 如果需要基于知识库直接生成答案，rag 的 action 使用 answer。
- 调用 memory 或 rag 这类多参数工具时，Action Input 必须是 JSON 字符串。
- 如果问题需要基于用户之前的论文库、旧 Paper RAG 项目、论文 PDF 内容回答，调用 paper_rag 工具。
- paper_rag 工具用于调用用户之前已经完成的 EngineeredRAG 项目。
- 调用 paper_rag 时，Action Input 可以是 JSON，也可以直接是问题文本。

memory 工具调用示例：

Action: memory
Action Input: {{"action": "add", "content": "用户喜欢循序渐进的中文讲解", "memory_type": "working", "importance": 0.8}}

Action: memory
Action Input: {{"action": "search", "query": "用户偏好", "limit": 5}}

rag 工具调用示例：

Action: rag
Action Input: {{"action": "search", "query": "Memory 和 RAG 的区别", "top_k": 3}}

Action: rag
Action Input: {{"action": "answer", "query": "Memory 和 RAG 在 Agent 中分别解决什么问题？", "top_k": 4}}

paper_rag 工具调用示例：

Action: paper_rag
Action Input: {"action": "ask", "query": "What AI-generated text detection methods are discussed in these papers?", "chunk_k": 8}

Action: paper_rag
Action Input: 请总结论文库中关于 AI-generated text detection 的主要方法。

不要输出 Markdown。
"""

    def parse_react_output(self, text: str) -> Tuple[str, Optional[str], str]:
        """
        Parse ReAct output.

        Supports:
        1. Tool call:
           Thought: ...
           Action: ...
           Action Input: ...

        2. Final answer:
           Thought: ...
           Final Answer: ...

        3. Fallback:
           If the model only outputs Thought, treat it as final answer.
        """
        text = text.strip()

        final_match = re.search(r"Final Answer:\s*(.*)", text, re.DOTALL)
        if final_match:
            return "finish", None, final_match.group(1).strip()

        action_match = re.search(r"Action:\s*(.*)", text)
        input_match = re.search(r"Action Input:\s*(.*)", text, re.DOTALL)

        if action_match and input_match:
            action_name = action_match.group(1).strip()
            action_input = input_match.group(1).strip()
            return "action", action_name, action_input

        thought_match = re.search(r"Thought:\s*(.*)", text, re.DOTALL)
        if thought_match:
            fallback_answer = thought_match.group(1).strip()

            if fallback_answer:
                return "finish", None, fallback_answer

        if text:
            return "finish", None, text

        raise ValueError("Cannot parse empty ReAct output.")

    def run(self, user_input: str) -> str:
        """
        Run the ReAct loop.
        """
        scratchpad = f"Question: {user_input}"

        for step in range(1, self.config.max_steps + 1):
            if self.config.verbose:
                print(f"\n========== ReActAgent Step {step} ==========")

            messages = [
                Message.system(self.config.system_prompt),
                Message.user(scratchpad),
            ]

            assistant_message = self.llm.chat(
                messages=messages,
                temperature=self.config.temperature,
            )

            llm_output = assistant_message.content

            if self.config.verbose:
                print("\n[LLM Output]")
                print(llm_output)

            kind, action_name, content = self.parse_react_output(llm_output)

            if kind == "finish":
                final_answer = content

                self.add_message(Message.user(user_input))
                self.add_message(
                    Message.assistant(
                        final_answer,
                        metadata={
                            "agent": self.name,
                            "scratchpad": scratchpad,
                        },
                    )
                )

                if self.config.verbose:
                    print("\n[Final Answer]")
                    print(final_answer)

                return final_answer

            tool_result = self.tool_registry.run_tool_from_text(
                name=action_name,
                text=content,
            )

            observation = tool_result.content

            if self.config.verbose:
                print("\n[Action]")
                print(action_name)
                print("\n[Action Input]")
                print(content)
                print("\n[Observation]")
                print(observation)

            scratchpad += "\n\n"
            scratchpad += llm_output
            scratchpad += "\nObservation: "
            scratchpad += observation

        final_answer = "Agent stopped because it reached the maximum number of steps."

        self.add_message(Message.user(user_input))
        self.add_message(
            Message.assistant(
                final_answer,
                metadata={
                    "agent": self.name,
                    "scratchpad": scratchpad,
                },
            )
        )

        return final_answer