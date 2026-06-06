"""
Paper Research Agent application.

This is a usable Agent application, not a demo.

It integrates:
- ReActAgent
- ToolRegistry
- PaperRAGTool
- MemoryTool
- NoteTool
- CalculatorTool
- KnowledgeSearchTool
- ContextBuilder
"""

import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

from src.hello_agents.agents import ReActAgent
from src.hello_agents.context import (
    ContextBuilder,
    ContextBuilderConfig,
    ContextDebugger,
    ConversationSummarizer,
)
from src.hello_agents.core.config import AgentConfig
from src.hello_agents.tools import (
    A2ATool,
    ANPTool,
    CalculatorTool,
    KnowledgeSearchTool,
    MCPTool,
    MemoryTool,
    NoteTool,
    PaperRAGTool,
    TerminalTool,
    ToolRegistry,
)
from src.hello_agents.protocols import (
    AgentCard,
    AgentSkill,
    LocalA2ANetwork,
    LocalANPDirectory,
    LocalANPRouter,
    LocalMCPClient,
    LocalMCPServer,
    MCPPrompt,
    MCPResource,
)
from src.hello_agents.training import (
    AgentStep,
    AgentTrajectory,
    GRPODatasetBuilder,
    GRPODatasetConfig,
    RuleBasedAgentReward,
    SFTDatasetBuilder,
    SFTDatasetConfig,
    TrajectoryCollector,
    build_grpo_groups_by_task,
)


class PaperResearchAgentApp:
    """
    A complete terminal-based Paper Research Agent.

    Main responsibilities:
    1. Build tools.
    2. Build a specialized ReActAgent.
    3. Build task-specific context before each user request.
    4. Provide an interactive CLI loop.
    5. Store useful interaction summaries into memory and notes.
    """

    def __init__(
        self,
        user_id: str = "student_001",
        verbose: bool = True,
        agent_temperature: float = 0.0,
    ):
        load_dotenv()

        self.user_id = user_id
        self.verbose = verbose
        self.agent_temperature = agent_temperature

        self.registry = self._build_registry()
        self.agent = self._build_agent()

        self.summarizer = ConversationSummarizer(
            max_recent_turns=4,
            max_summary_chars=3000,
        )

        self.context_debugger = ContextDebugger(
            max_context_tokens=3000,
            warning_ratio=0.85,
        )

        self.last_built_context = None
        self.last_context_report = None

        self.trajectory_collector = TrajectoryCollector(
            output_path="workspace/training/trajectories.jsonl",
        )
        self.reward_function = RuleBasedAgentReward()
        self.last_trajectory = None

    # ------------------------------------------------------------------
    # Tool and Agent construction
    # ------------------------------------------------------------------

    def _build_registry(self) -> ToolRegistry:
        """
        Build the tool registry for the application.
        """
        registry = ToolRegistry()

        paper_rag_tool = PaperRAGTool()
        memory_tool = MemoryTool(user_id=self.user_id)
        note_tool = NoteTool()
        terminal_tool = TerminalTool(workspace_dir=str(Path.cwd()))
        knowledge_tool = KnowledgeSearchTool()
        calculator_tool = CalculatorTool()

        registry.register(paper_rag_tool)
        registry.register(memory_tool)
        registry.register(note_tool)
        registry.register(terminal_tool)
        registry.register(knowledge_tool)
        registry.register(calculator_tool)

        # A2A: direct Agent-to-Agent communication.
        a2a_network = self._build_a2a_network(registry)
        registry.register(
            A2ATool(
                network=a2a_network,
                local_agent_id="paper_research_agent",
            )
        )

        # MCP: standardized tool/resource/prompt access.
        mcp_server = self._build_mcp_server(
            note_tool=note_tool,
            terminal_tool=terminal_tool,
            knowledge_tool=knowledge_tool,
            calculator_tool=calculator_tool,
        )
        mcp_client = LocalMCPClient(server=mcp_server)
        registry.register(MCPTool(client=mcp_client))

        # ANP: discovery and routing over the local Agent network.
        anp_directory = self._build_anp_directory(a2a_network)
        anp_router = LocalANPRouter(
            directory=anp_directory,
            a2a_network=a2a_network,
        )
        registry.register(
            ANPTool(
                directory=anp_directory,
                router=anp_router,
                local_agent_id="paper_research_agent",
            )
        )

        return registry
    
    def _build_a2a_network(self, registry: ToolRegistry) -> LocalA2ANetwork:
        """
        Build a local A2A network with specialist agents.

        These are in-process specialist services.
        They simulate Agent-to-Agent delegation without starting external servers.
        """
        network = LocalA2ANetwork()

        def paper_rag_specialist_handler(message):
            result = registry.run_tool(
                name="paper_rag",
                arguments={
                    "action": "ask",
                    "query": message.content,
                    "chunk_k": message.metadata.get("chunk_k", 8),
                    "show_debug": False,
                },
            )

            return result.content

        paper_rag_card = AgentCard(
            agent_id="paper_rag_specialist",
            name="Paper RAG Specialist",
            description=(
                "A specialist agent that answers questions using the user's "
                "previous EngineeredRAG paper library."
            ),
            skills=[
                AgentSkill(
                    name="paper_question_answering",
                    description="Answer questions based on the paper RAG library.",
                ),
                AgentSkill(
                    name="paper_method_summary",
                    description="Summarize methods, evidence, and sources from papers.",
                ),
            ],
        )

        network.register_agent(
            card=paper_rag_card,
            handler=paper_rag_specialist_handler,
        )

        def memory_specialist_handler(message):
            result = registry.run_tool(
                name="memory",
                arguments={
                    "action": "search",
                    "query": message.content,
                    "memory_type": "semantic",
                    "limit": 5,
                },
            )

            return result.content

        memory_card = AgentCard(
            agent_id="memory_specialist",
            name="Memory Specialist",
            description=(
                "A specialist agent that searches persistent memory for user "
                "preferences, learning progress, and long-term state."
            ),
            skills=[
                AgentSkill(
                    name="memory_search",
                    description="Search user memory and learning progress.",
                ),
                AgentSkill(
                    name="preference_lookup",
                    description="Find user preferences from persistent memory.",
                ),
            ],
        )

        network.register_agent(
            card=memory_card,
            handler=memory_specialist_handler,
        )

        def note_specialist_handler(message):
            result = registry.run_tool(
                name="note",
                arguments={
                    "action": "search",
                    "query": message.content,
                },
            )

            return result.content

        note_card = AgentCard(
            agent_id="note_specialist",
            name="Note Specialist",
            description=(
                "A specialist agent that searches persistent markdown notes."
            ),
            skills=[
                AgentSkill(
                    name="note_search",
                    description="Search project notes and research summaries.",
                ),
                AgentSkill(
                    name="research_note_lookup",
                    description="Find previous saved research notes.",
                ),
            ],
        )

        network.register_agent(
            card=note_card,
            handler=note_specialist_handler,
        )

        return network

    def _build_mcp_server(
        self,
        note_tool,
        terminal_tool,
        knowledge_tool,
        calculator_tool,
    ) -> LocalMCPServer:
        """
        Build a local MCP-style server.

        This server exposes selected tools, resources, and prompts.

        We intentionally do not expose paper_rag, a2a, or mcp itself here,
        to avoid recursive tool calls.
        """
        server = LocalMCPServer(server_name="paper_research_mcp_server")

        # Expose selected tools through MCP.
        server.register_tool(calculator_tool)
        server.register_tool(knowledge_tool)
        server.register_tool(note_tool)
        server.register_tool(terminal_tool)

        # Static resource: project summary.
        server.register_resource(
            MCPResource(
                uri="hello_agents://project/summary",
                name="HelloAgents Project Summary",
                description="Summary of the current HelloAgents learning project.",
                content=(
                    "This project is a learning implementation of HelloAgents. "
                    "It currently includes core Agent abstractions, tool systems, "
                    "memory, RAG, context engineering, A2A communication, and "
                    "MCP-style local communication."
                ),
                mime_type="text/plain",
            )
        )

        # Dynamic resource: workspace info.
        def workspace_info_provider() -> MCPResource:
            workspace = os.getenv("HELLO_AGENTS_WORKSPACE", "workspace")
            terminal_root = os.getenv("HELLO_AGENTS_TERMINAL_ROOT", str(Path.cwd()))
            paper_rag_root = os.getenv("PAPER_RAG_PROJECT_ROOT", "")

            return MCPResource(
                uri="hello_agents://runtime/workspace_info",
                name="Runtime Workspace Info",
                description="Runtime workspace and project path configuration.",
                content=(
                    f"HELLO_AGENTS_WORKSPACE={workspace}\n"
                    f"HELLO_AGENTS_TERMINAL_ROOT={terminal_root}\n"
                    f"PAPER_RAG_PROJECT_ROOT={paper_rag_root}\n"
                    f"current_cwd={Path.cwd()}"
                ),
                mime_type="text/plain",
            )

        server.register_resource_provider(
            uri="hello_agents://runtime/workspace_info",
            provider=workspace_info_provider,
        )

        # Dynamic resource: Paper RAG config.
        def paper_rag_config_provider() -> MCPResource:
            project_root = os.getenv("PAPER_RAG_PROJECT_ROOT", "")
            engine_path = os.getenv("PAPER_RAG_ENGINE_RELATIVE_PATH", "src\\rag_engineered.py")
            engine_class = os.getenv("PAPER_RAG_ENGINE_CLASS", "EngineeredRAG")

            return MCPResource(
                uri="hello_agents://paper_rag/config",
                name="Paper RAG Config",
                description="Configuration of the external Paper RAG integration.",
                content=(
                    f"PAPER_RAG_PROJECT_ROOT={project_root}\n"
                    f"PAPER_RAG_ENGINE_RELATIVE_PATH={engine_path}\n"
                    f"PAPER_RAG_ENGINE_CLASS={engine_class}"
                ),
                mime_type="text/plain",
            )

        server.register_resource_provider(
            uri="hello_agents://paper_rag/config",
            provider=paper_rag_config_provider,
        )

        # Prompt templates.
        server.register_prompt(
            MCPPrompt(
                name="paper_review_prompt",
                description="Prompt template for reviewing a paper based on retrieved evidence.",
                template=(
                    "你是一个严谨的论文阅读助手。\n"
                    "请基于给定论文片段，从以下方面总结：\n"
                    "1. Problem\n"
                    "2. Related Work\n"
                    "3. Method\n"
                    "4. Experiments\n"
                    "5. Limitations\n"
                    "要求不要编造证据。"
                ),
            )
        )

        server.register_prompt(
            MCPPrompt(
                name="method_summary_prompt",
                description="Prompt template for summarizing methods across papers.",
                template=(
                    "请比较多篇论文中的方法，重点说明：\n"
                    "1. 每个方法的核心思想\n"
                    "2. 它们使用的信息来源\n"
                    "3. 是否需要训练数据\n"
                    "4. 是否有统计保证\n"
                    "5. 方法之间的区别与联系"
                ),
            )
        )

        return server

    def _build_anp_directory(self, a2a_network: LocalA2ANetwork) -> LocalANPDirectory:
        """
        Build a local ANP directory from the A2A network.

        A2A provides direct communication.
        ANP adds discovery and routing on top of A2A.
        """
        directory = LocalANPDirectory()

        for card in a2a_network.list_cards():
            if card.agent_id == "paper_rag_specialist":
                tags = [
                    "paper",
                    "rag",
                    "research",
                    "literature",
                    "论文",
                    "论文库",
                    "AI-generated text detection",
                ]
                metadata = {
                    "preferred_task_types": ["paper_qa", "method_summary", "literature_review"],
                }

            elif card.agent_id == "memory_specialist":
                tags = [
                    "memory",
                    "preference",
                    "learning progress",
                    "用户偏好",
                    "学习进度",
                    "记忆",
                ]
                metadata = {
                    "preferred_task_types": ["memory_search", "preference_lookup"],
                }

            elif card.agent_id == "note_specialist":
                tags = [
                    "note",
                    "markdown",
                    "research notes",
                    "笔记",
                    "总结",
                    "记录",
                ]
                metadata = {
                    "preferred_task_types": ["note_search", "research_note_lookup"],
                }

            else:
                tags = []
                metadata = {}

            directory.register_card(
                card=card,
                endpoint_type="local_a2a",
                endpoint_id=card.agent_id,
                tags=tags,
                metadata=metadata,
            )

        return directory

    def _build_system_prompt(self) -> str:
        """
        Build a specialized system prompt for paper research tasks.
        """
        tools_text = self.registry.render_tool_descriptions()
        tool_names = ", ".join(self.registry.list_tool_names())

        return f"""
你是一个面向统计学博士生和大模型学习者的 Paper Research Agent。

你的核心能力：
1. 调用 paper_rag 工具，基于用户之前完成的 EngineeredRAG 论文库回答论文问题。
2. 调用 memory 工具，记住和查询用户的学习偏好、学习进度、长期任务状态。
3. 调用 note 工具，创建、读取、追加、搜索持久化 Markdown 笔记。
4. 调用 terminal 工具，安全地查看项目目录、读取文件、搜索代码或日志。
5. 调用 calculator 工具完成简单数学计算。
6. 调用 search_knowledge 工具查询少量内置 Agent 概念知识。
7. 调用 a2a 工具，与本地专业 Agent 通信，把任务委派给 paper_rag_specialist、memory_specialist 或 note_specialist。
8. 调用 mcp 工具，通过 MCP 风格协议访问标准化工具、资源和 prompt。
9. 调用 anp 工具，在本地 Agent 网络中发现合适的专业 Agent，并把任务自动路由过去。

你可以使用以下工具：

{tools_text}

你必须使用 ReAct 格式工作。

当你需要调用工具时，必须输出：

Thought: 说明你为什么需要调用工具。
Action: 工具名，只能是 {tool_names}
Action Input: 工具输入。

当你已经可以回答用户时，必须输出：

Thought: 我已经获得足够信息，可以回答用户。
Final Answer: 最终答案。

严格规则：
- 不要只输出 Thought。
- 如果不需要继续调用工具，必须输出 Final Answer。
- 不要编造 Observation。
- 必须等待工具返回 Observation 后，再继续推理。
- 如果问题涉及论文库、paper-rag-week1、论文 PDF、论文方法总结、论文证据、论文 source，优先调用 paper_rag。
- 如果用户问“我之前说过什么”“我喜欢什么”“我学到哪里了”，调用 memory。
- 如果用户要求你记住某个偏好、进度或长期信息，调用 memory 的 add。
- 如果用户要求保存研究结论、整理项目笔记、记录阶段性总结，调用 note。
- 如果用户要求查看、搜索、追加已有笔记，调用 note。
- 如果是简单 Agent 概念问题，可以调用 search_knowledge，也可以直接回答。
- 如果是数学计算，调用 calculator。
- 调用多参数工具时，Action Input 使用 JSON 字符串。
- 最终回答要清楚、结构化、适合学习。
- 如果 paper_rag 返回上下文不足，要明确说明，不要乱编。
- 如果用户询问“你有哪些工具”“当前有哪些工具”“工具列表”，直接根据系统提示中的工具列表回答，不要调用 terminal。
- terminal 只用于查看真实文件、目录、代码和日志，不用于查询你已经知道的工具列表。
- 如果用户问项目结构，可以调用 terminal 的 tree。
- 如果用户问某个代码定义在哪里，可以调用 terminal 的 search。
- 如果用户明确要求“让另一个 Agent”“委派给专家 Agent”“多智能体协作”，调用 a2a。
- 如果任务适合交给论文专家 Agent，调用 a2a 的 paper_rag_specialist。
- 如果任务适合查询长期记忆，调用 a2a 的 memory_specialist。
- 如果任务适合查询持久化笔记，调用 a2a 的 note_specialist。
- 如果用户询问 MCP 暴露了哪些工具、资源或 prompt，调用 mcp。
- 如果用户要求通过标准协议访问工具或资源，调用 mcp。
- 如果用户要求查看项目运行配置、workspace 信息或 Paper RAG 配置，可以调用 mcp 的 read_resource。
- 如果用户要求获取论文阅读 prompt 或方法总结 prompt，可以调用 mcp 的 get_prompt。
- 如果用户说“自动找一个合适的 Agent”“根据任务选择专家”“通过 Agent 网络路由”，调用 anp。
- 如果用户明确指定目标 Agent，可以用 a2a。
- 如果用户没有指定目标 Agent，但任务需要专业 Agent 协作，优先用 anp 自动发现和路由。
- ANP 用于发现和路由；A2A 用于直接通信。


paper_rag 工具调用示例：

Action: paper_rag
Action Input: {{"action": "ask", "query": "What AI-generated text detection methods are discussed in these papers?", "chunk_k": 8, "show_debug": false}}

memory 工具调用示例：

Action: memory
Action Input: {{"action": "add", "content": "用户喜欢循序渐进的中文讲解，并希望代码配详细解释。", "memory_type": "semantic", "importance": 0.9}}

note 工具调用示例：

Action: note
Action Input: {{"action": "create", "title": "AI-generated text detection methods", "content": "这里记录论文库中的方法总结。"}}

Action: note
Action Input: {{"action": "search", "query": "DetectGPT"}}

terminal 工具调用示例：

Action: terminal
Action Input: {{"action": "tree", "path": ".", "max_depth": 2}}

Action: terminal
Action Input: {{"action": "search", "path": ".", "query": "EngineeredRAG", "max_lines": 20}}

Action: terminal
Action Input: {{"action": "read", "path": "README.md"}}

a2a 工具调用示例：

Action: a2a
Action Input: {{"action": "list_agents"}}

Action: a2a
Action Input: {{"action": "send_message", "target_agent_id": "paper_rag_specialist", "message": "请总结论文库中 AI-generated text detection 的主要方法。", "task_type": "paper_qa"}}

Action: a2a
Action Input: {{"action": "send_message", "target_agent_id": "memory_specialist", "message": "用户学习偏好是什么？", "task_type": "memory_search"}}

mcp 工具调用示例：

Action: mcp
Action Input: {{"action": "list_tools"}}

Action: mcp
Action Input: {{"action": "list_resources"}}

Action: mcp
Action Input: {{"action": "read_resource", "uri": "hello_agents://paper_rag/config"}}

Action: mcp
Action Input: {{"action": "get_prompt", "prompt_name": "method_summary_prompt"}}

Action: mcp
Action Input: {{"action": "call_tool", "tool_name": "calculator", "arguments": {{"expression": "2 * 5"}}}}

anp 工具调用示例：

Action: anp
Action Input: {{"action": "list_agents"}}

Action: anp
Action Input: {{"action": "discover_agents", "query": "AI-generated text detection papers", "required_skill": "paper_question_answering", "limit": 3}}

Action: anp
Action Input: {{"action": "route_task", "task": "请总结论文库中 AI-generated text detection 的主要方法。", "required_skill": "paper_question_answering"}}

Action: anp
Action Input: {{"action": "send_task", "task": "请总结论文库中 AI-generated text detection 的主要方法。", "required_skill": "paper_question_answering", "task_type": "paper_qa"}}

不要输出 Markdown 代码块。
"""

    def _build_agent(self) -> ReActAgent:
        """
        Build the ReActAgent with an application-specific config.
        """
        config = AgentConfig(
            name="paper_research_agent",
            description=(
                "A usable paper research agent integrated with the user's "
                "previous EngineeredRAG project and context engineering."
            ),
            system_prompt=self._build_system_prompt(),
            max_steps=8,
            verbose=self.verbose,
            temperature=self.agent_temperature,
        )

        return ReActAgent(
            tool_registry=self.registry,
            config=config,
        )

    # ------------------------------------------------------------------
    # Context Engineering
    # ------------------------------------------------------------------

    def _search_memory_for_context(self, user_input: str) -> str:
        """
        Search memory and return relevant memory text.
        """
        result = self.registry.run_tool(
            name="memory",
            arguments={
                "action": "search",
                "query": user_input,
                "memory_type": "semantic",
                "limit": 5,
            },
        )

        if result.success:
            return result.content

        return ""

    def _search_notes_for_context(self, user_input: str) -> str:
        """
        Search notes and return relevant note text.
        """
        result = self.registry.run_tool(
            name="note",
            arguments={
                "action": "search",
                "query": user_input,
            },
        )

        if result.success:
            return result.content

        return ""

    def build_contextual_input(self, user_input: str) -> str:
        """
        Build a structured context-enhanced input for ReActAgent.

        This is the application-level Context Engineering entry.
        """
        builder = ContextBuilder(
            config=ContextBuilderConfig(
                max_context_tokens=3000,
                max_item_tokens=900,
                include_metadata=False,
            )
        )

        builder.add_item(
            content=(
                "当前任务：回答用户的问题。必要时调用 paper_rag、memory、note、"
                "calculator 或 search_knowledge。请优先基于可靠工具结果回答。"
            ),
            source="task",
            priority=1.0,
        )

        builder.add_item(
            content=user_input,
            source="user_input",
            priority=1.0,
        )

        session_context = self.summarizer.get_context_text()
        if session_context:
            builder.add_item(
                content=session_context,
                source="memory",
                priority=0.75,
                metadata={"kind": "conversation_summary"},
            )

        memory_context = self._search_memory_for_context(user_input)
        if memory_context and "没有找到相关记忆" not in memory_context:
            builder.add_item(
                content=memory_context,
                source="memory",
                priority=0.8,
            )

        note_context = self._search_notes_for_context(user_input)
        if note_context and "没有找到相关笔记" not in note_context:
            builder.add_item(
                content=note_context,
                source="note",
                priority=0.7,
            )

        built_context = builder.build()
        self.last_built_context = built_context
        self.last_context_report = self.context_debugger.analyze(built_context)

        return (
            "下面是本轮任务的结构化上下文。请基于这些上下文和可用工具完成任务。\n\n"
            f"{built_context.text}\n\n"
            "请注意：如果上下文不足，请调用合适的工具，不要直接编造。"
        )

    # ------------------------------------------------------------------
    # Application utilities
    # ------------------------------------------------------------------

    def check_environment(self) -> str:
        """
        Check whether the Paper RAG integration environment looks valid.

        This check does not load the heavy RAG model.
        It only checks paths and env variables.
        """
        project_root = os.getenv("PAPER_RAG_PROJECT_ROOT", "").strip().strip('"')
        relative_path = os.getenv(
            "PAPER_RAG_ENGINE_RELATIVE_PATH",
            "src\\rag_engineered.py",
        )

        messages = []

        if not project_root:
            messages.append("❌ PAPER_RAG_PROJECT_ROOT is not set.")
        else:
            root_path = Path(project_root)
            if root_path.exists():
                messages.append(f"✅ PAPER_RAG_PROJECT_ROOT exists: {root_path}")
            else:
                messages.append(f"❌ PAPER_RAG_PROJECT_ROOT does not exist: {root_path}")

            engine_path = root_path / relative_path
            if engine_path.exists():
                messages.append(f"✅ RAG engine file exists: {engine_path}")
            else:
                messages.append(f"❌ RAG engine file does not exist: {engine_path}")

        engine_class = os.getenv("PAPER_RAG_ENGINE_CLASS", "EngineeredRAG")
        messages.append(f"ℹ️ PAPER_RAG_ENGINE_CLASS={engine_class}")

        workspace = os.getenv("HELLO_AGENTS_WORKSPACE", "workspace")
        messages.append(f"ℹ️ HELLO_AGENTS_WORKSPACE={workspace}")

        return "\n".join(messages)

    def save_interaction_memory(self, user_input: str, answer: str) -> None:
        """
        Save a lightweight interaction summary into semantic memory.
        """
        content = (
            "用户和 Paper Research Agent 进行了一次交互。\n"
            f"用户问题：{user_input}\n"
            f"Agent 回答摘要：{answer[:500]}"
        )

        self.registry.run_tool(
            name="memory",
            arguments={
                "action": "add",
                "content": content,
                "memory_type": "semantic",
                "importance": 0.6,
            },
        )

    def _build_trajectory_from_agent_run(
        self,
        user_input: str,
        final_answer: str,
    ) -> AgentTrajectory:
        """
        Build a trajectory from the latest ReActAgent run.

        Current ReActAgent stores scratchpad in the last assistant message metadata.
        We parse the scratchpad into a lightweight trajectory.
        """
        trajectory = AgentTrajectory(
            task=user_input,
            final_answer=final_answer,
            agent_name=self.agent.name,
            metadata={
                "app": "PaperResearchAgentApp",
            },
        )

        history = self.agent.get_history()

        if not history:
            return trajectory

        last_message = history[-1]
        scratchpad = None

        if last_message.metadata:
            scratchpad = last_message.metadata.get("scratchpad")

        if not scratchpad:
            return trajectory

        # Lightweight parser for ReAct scratchpad.
        blocks = scratchpad.split("Observation:")

        for block_index, block in enumerate(blocks[:-1]):
            observation = blocks[block_index + 1].split("\n\n")[0].strip()

            thought = ""
            action = ""
            action_input = ""

            for line in block.splitlines():
                line = line.strip()

                if line.startswith("Thought:"):
                    thought = line[len("Thought:"):].strip()

                elif line.startswith("Action:"):
                    action = line[len("Action:"):].strip()

                elif line.startswith("Action Input:"):
                    action_input = line[len("Action Input:"):].strip()

            if action or observation:
                trajectory.add_step(
                    AgentStep(
                        thought=thought,
                        action=action,
                        action_input=action_input,
                        observation=observation,
                        success=not any(
                            keyword in observation.lower()
                            for keyword in ["失败", "error", "failed", "traceback"]
                        ),
                    )
                )

        reward_result = self.reward_function.score(trajectory)

        trajectory.reward = reward_result.score
        trajectory.reward_details = reward_result.details

        return trajectory
    
    def ask(self, user_input: str) -> str:
        """
        Ask the Agent one question.

        This method performs context engineering before calling the Agent,
        updates the conversation summary after the answer,
        and records a training trajectory.
        """
        contextual_input = self.build_contextual_input(user_input)

        answer = self.agent.run(contextual_input)

        self.save_interaction_memory(
            user_input=user_input,
            answer=answer,
        )

        self.summarizer.add_turn(
            user_input=user_input,
            agent_answer=answer,
        )

        if self.summarizer.should_summarize():
            summary = self.summarizer.summarize_now()

            self.registry.run_tool(
                name="memory",
                arguments={
                    "action": "add",
                    "content": f"当前会话压缩摘要：\n{summary}",
                    "memory_type": "semantic",
                    "importance": 0.8,
                },
            )

        trajectory = self._build_trajectory_from_agent_run(
            user_input=user_input,
            final_answer=answer,
        )

        self.last_trajectory = trajectory
        self.trajectory_collector.save(trajectory)

        return answer
    
    def show_memory_summary(self) -> str:
        """
        Show current memory summary.
        """
        result = self.registry.run_tool(
            name="memory",
            arguments={
                "action": "summary",
            },
        )

        return result.content

    def clear_memory(self) -> str:
        """
        Clear current in-process memory.
        """
        result = self.registry.run_tool(
            name="memory",
            arguments={
                "action": "clear_all",
            },
        )

        return result.content

    def list_notes(self) -> str:
        """
        List persistent notes.
        """
        result = self.registry.run_tool(
            name="note",
            arguments={
                "action": "list",
            },
        )

        return result.content
    
    def terminal_pwd(self) -> str:
        """
        Show terminal tool workspace.
        """
        result = self.registry.run_tool(
            name="terminal",
            arguments={
                "action": "pwd",
            },
        )
        return result.content

    def terminal_tree(self, path: str = ".", max_depth: int = 2) -> str:
        """
        Show a tree view through TerminalTool.
        """
        result = self.registry.run_tool(
            name="terminal",
            arguments={
                "action": "tree",
                "path": path,
                "max_depth": max_depth,
            },
        )
        return result.content

    def terminal_search(self, query: str, path: str = ".", max_lines: int = 30) -> str:
        """
        Search text through TerminalTool.
        """
        result = self.registry.run_tool(
            name="terminal",
            arguments={
                "action": "search",
                "path": path,
                "query": query,
                "max_lines": max_lines,
            },
        )
        return result.content

    def show_last_context(self) -> str:
        """
        Show the last built context.
        """
        if self.last_built_context is None:
            return "暂无已构建的上下文。"

        return (
            f"Estimated tokens: {self.last_built_context.estimated_tokens}\n"
            f"Section counts: {self.last_built_context.section_counts}\n\n"
            f"{self.last_built_context.text}"
        )
    
    def show_last_context_report(self) -> str:
        """
        Show the last context debug report.
        """
        if self.last_context_report is None:
            return "暂无上下文调试报告。"

        return self.last_context_report.to_markdown()
    
    def save_last_context_report(self) -> str:
        """
        Save the last context debug report to workspace/context_reports.
        """
        if self.last_context_report is None:
            return "暂无上下文调试报告，无法保存。"

        output_path = self.context_debugger.save_report(
            self.last_context_report,
            output_dir="workspace/context_reports",
        )

        return f"✅ 上下文调试报告已保存：{output_path}"
    
    def show_context_items(self) -> str:
        """
        Show selected and dropped context items in a compact format.
        """
        if self.last_built_context is None:
            return "暂无已构建的上下文。"

        lines = []

        lines.append("Selected context items:")
        if self.last_built_context.selected_items:
            for index, item in enumerate(self.last_built_context.selected_items, start=1):
                preview = item.content.replace("\n", " ")[:160]
                lines.append(
                    f"{index}. source={item.source}, "
                    f"priority={item.priority:.2f}, "
                    f"tokens≈{item.approximate_tokens()}, "
                    f"preview={preview}"
                )
        else:
            lines.append("- None")

        lines.append("")
        lines.append("Dropped context items:")
        if self.last_built_context.dropped_items:
            for index, item in enumerate(self.last_built_context.dropped_items, start=1):
                preview = item.content.replace("\n", " ")[:160]
                lines.append(
                    f"{index}. source={item.source}, "
                    f"priority={item.priority:.2f}, "
                    f"tokens≈{item.approximate_tokens()}, "
                    f"preview={preview}"
                )
        else:
            lines.append("- None")

        return "\n".join(lines)
    
    def show_session_summary(self) -> str:
        """
        Show current compressed session summary.
        """
        text = self.summarizer.get_context_text()

        if not text:
            return "暂无会话摘要。"

        return text

    def show_mcp_overview(self) -> str:
        """
        Show MCP tools, resources, and prompts.
        """
        sections = []

        tools_result = self.registry.run_tool(
            name="mcp",
            arguments={"action": "list_tools"},
        )
        sections.append("## MCP Tools")
        sections.append(tools_result.content)

        resources_result = self.registry.run_tool(
            name="mcp",
            arguments={"action": "list_resources"},
        )
        sections.append("\n## MCP Resources")
        sections.append(resources_result.content)

        prompts_result = self.registry.run_tool(
            name="mcp",
            arguments={"action": "list_prompts"},
        )
        sections.append("\n## MCP Prompts")
        sections.append(prompts_result.content)

        return "\n".join(sections)

    def show_anp_overview(self) -> str:
        """
        Show ANP directory overview.
        """
        result = self.registry.run_tool(
            name="anp",
            arguments={
                "action": "list_agents",
            },
        )

        return result.content

    def show_last_trajectory(self) -> str:
        """
        Show the last saved trajectory.
        """
        if self.last_trajectory is None:
            return "暂无 trajectory。"

        traj = self.last_trajectory

        lines = []
        lines.append(f"trajectory_id: {traj.trajectory_id}")
        lines.append(f"agent_name: {traj.agent_name}")
        lines.append(f"reward: {traj.reward}")
        lines.append(f"reward_details: {traj.reward_details}")
        lines.append("")
        lines.append(f"task: {traj.task}")
        lines.append("")
        lines.append("steps:")

        if not traj.steps:
            lines.append("- No parsed steps.")
        else:
            for index, step in enumerate(traj.steps, start=1):
                lines.append(f"\nStep {index}")
                lines.append(f"  thought: {step.thought}")
                lines.append(f"  action: {step.action}")
                lines.append(f"  action_input: {step.action_input}")
                lines.append(f"  success: {step.success}")
                lines.append(f"  observation_preview: {step.observation[:300]}")

        lines.append("")
        lines.append(f"final_answer_preview: {traj.final_answer[:500]}")

        return "\n".join(lines)


    def show_training_stats(self) -> str:
        """
        Show trajectory collection statistics.
        """
        trajectories = self.trajectory_collector.load_all()

        if not trajectories:
            return "暂无训练轨迹。"

        rewards = [
            traj.reward
            for traj in trajectories
            if traj.reward is not None
        ]

        avg_reward = sum(rewards) / len(rewards) if rewards else 0.0

        tool_counts = {}

        for traj in trajectories:
            for tool_name in traj.tool_names():
                tool_counts[tool_name] = tool_counts.get(tool_name, 0) + 1

        lines = []
        lines.append(f"trajectory_count: {len(trajectories)}")
        lines.append(f"reward_count: {len(rewards)}")
        lines.append(f"average_reward: {avg_reward:.3f}")
        lines.append("")
        lines.append("tool_counts:")

        if tool_counts:
            for tool_name, count in sorted(tool_counts.items()):
                lines.append(f"- {tool_name}: {count}")
        else:
            lines.append("- No tool calls parsed.")

        lines.append("")
        lines.append(f"trajectory_file: {self.trajectory_collector.output_path}")

        return "\n".join(lines)

    def export_sft_data(self) -> str:
        """
        Export high-quality trajectories to SFT dataset files.
        """
        builder = SFTDatasetBuilder(
            SFTDatasetConfig(
                trajectory_path=str(self.trajectory_collector.output_path),
                output_dir="workspace/training/sft",
                min_reward=0.7,
                include_react_trace=True,
                include_system_prompt=True,
                deduplicate=True,
            )
        )

        report = builder.export()

        return report.to_markdown()

    def export_grpo_data(self) -> str:
        """
        Export trajectories to GRPO-style group dataset.
        """
        builder = GRPODatasetBuilder(
            GRPODatasetConfig(
                trajectory_path=str(self.trajectory_collector.output_path),
                output_dir="workspace/training/grpo",
                min_group_size=2,
                min_reward=0.0,
                build_preference_pairs=True,
            )
        )

        report = builder.export()

        return report.to_markdown()

    def show_grpo_groups(self) -> str:
        """
        Show GRPO-style groups built from collected trajectories.
        """
        trajectories = self.trajectory_collector.load_all()
        groups = build_grpo_groups_by_task(trajectories)

        if not groups:
            return (
                "暂无可用 GRPO groups。\n"
                "需要对同一个 task 收集至少 2 条不同 trajectory。"
            )

        lines = []
        lines.append(f"grpo_group_count: {len(groups)}")

        for index, group in enumerate(groups, start=1):
            lines.append("")
            lines.append(f"Group {index}: {group.group_id}")
            lines.append(f"task: {group.task}")
            lines.append(f"candidate_count: {len(group.trajectories)}")

            for traj in group.sorted_by_reward():
                lines.append(
                    f"- trajectory_id={traj.trajectory_id}, reward={traj.reward}"
                )

        return "\n".join(lines)

    def clear_session_summary(self) -> str:
        """
        Clear current compressed session summary.
        """
        self.summarizer.clear()
        return "✅ 会话摘要已清空。"
    
    def list_a2a_agents(self) -> str:
        """
        List local A2A specialist agents.
        """
        result = self.registry.run_tool(
            name="a2a",
            arguments={
            "action": "list_agents",
            },
        )

        return result.content

    # ------------------------------------------------------------------
    # CLI
    # ------------------------------------------------------------------

    def print_help(self) -> None:
        """
        Print available commands.
        """
        print(
            """
可用命令：

/help
    查看帮助。

/check
    检查 Paper RAG 路径配置是否正确。

/memory
    查看当前 Agent 记忆摘要。

/clear_memory
    清空当前进程中的 memory。

/notes
    查看持久化笔记列表。

/context
    查看上一次模型调用前构建的结构化上下文。

/terminal_pwd
    查看 TerminalTool 当前工作区。

/tree
    查看工作区目录树。

/search <keyword>
    在工作区中搜索关键词。

/summary
    查看当前会话压缩摘要。

/clear_summary
    清空当前会话压缩摘要。

/context_report
    查看上一次上下文构建的质量评估报告。

/save_context_report
    保存上一次上下文调试报告到 workspace/context_reports。

/context_items
    简要查看哪些上下文 item 被选中或丢弃。

/agents
    查看当前可通过 A2A 调用的专业 Agent。

/mcp
    查看 MCP 暴露的工具、资源和 prompt。

/anp
    查看 ANP 目录中的 Agent 网络。

/trajectory
    查看上一轮 Agent 运行轨迹。

/training_stats
    查看已收集的训练轨迹统计。

/export_sft
    将高质量轨迹导出成 SFT 数据。

/grpo_groups
    查看是否有可用于 GRPO 的同任务多候选轨迹组。   
    
/export_grpo
    将同任务多候选轨迹导出成 GRPO-style group 数据。 

/exit
    退出。

直接输入问题：
    Agent 会自动决定是否调用 paper_rag / memory / note / calculator / search_knowledge。

推荐问题示例：

1. 请基于论文库总结这些论文讨论了哪些 AI-generated text detection 方法。
2. How does AdaDetectGPT work?
3. Which methods provide statistical guarantees?
4. 请比较 DetectGPT 和 AdaDetectGPT 的区别。
5. 请记住：我喜欢循序渐进的中文解释，并且希望代码配详细讲解。
6. 我现在的学习偏好是什么？
7. 请把刚才关于 DetectGPT 的总结保存成一条笔记。
8. 搜索我的笔记里和 DetectGPT 有关的内容。
"""
        )

    def run_cli(self) -> None:
        """
        Run an interactive terminal application.
        """
        print("=" * 80)
        print("Paper Research Agent with Context Engineering")
        print("=" * 80)
        print("输入 /help 查看命令，输入 /exit 退出。")
        print("第一次调用 paper_rag 可能会加载 embedding / reranker，速度会比较慢。")
        print("=" * 80)

        while True:
            try:
                user_input = input("\nYou> ").strip()

                if not user_input:
                    continue

                if user_input == "/exit":
                    print("Bye.")
                    break

                if user_input == "/help":
                    self.print_help()
                    continue

                if user_input == "/check":
                    print(self.check_environment())
                    continue

                if user_input == "/memory":
                    print(self.show_memory_summary())
                    continue

                if user_input == "/clear_memory":
                    print(self.clear_memory())
                    continue

                if user_input == "/notes":
                    print(self.list_notes())
                    continue

                if user_input == "/context":
                    print(self.show_last_context())
                    continue

                if user_input == "/terminal_pwd":
                    print(self.terminal_pwd())
                    continue

                if user_input == "/tree":
                    print(self.terminal_tree(path=".", max_depth=2))
                    continue

                if user_input == "/summary":
                    print(self.show_session_summary())
                    continue

                if user_input == "/clear_summary":
                    print(self.clear_session_summary())
                    continue

                if user_input == "/context_report":
                    print(self.show_last_context_report())
                    continue

                if user_input == "/save_context_report":
                    print(self.save_last_context_report())
                    continue

                if user_input == "/context_items":
                    print(self.show_context_items())
                    continue

                if user_input == "/agents":
                    print(self.list_a2a_agents())
                    continue

                if user_input == "/mcp":
                    print(self.show_mcp_overview())
                    continue

                if user_input == "/anp":
                    print(self.show_anp_overview())
                    continue

                if user_input == "/trajectory":
                    print(self.show_last_trajectory())
                    continue

                if user_input == "/training_stats":
                    print(self.show_training_stats())
                    continue

                if user_input == "/export_sft":
                    print(self.export_sft_data())
                    continue

                if user_input == "/grpo_groups":
                    print(self.show_grpo_groups())
                    continue

                if user_input == "/export_grpo":
                    print(self.export_grpo_data())
                    continue

                if user_input.startswith("/search "):
                    query = user_input[len("/search "):].strip()
                    if not query:
                        print("请提供搜索关键词，例如：/search EngineeredRAG")
                    else:
                        print(self.terminal_search(query=query, path="."))
                    continue

                print("\nAgent is thinking...\n")
                self.ask(user_input)

            except KeyboardInterrupt:
                print("\nBye.")
                break

            except Exception as e:
                print("\n[Application Error]")
                print(e)