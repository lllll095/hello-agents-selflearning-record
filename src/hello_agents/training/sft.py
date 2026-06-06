"""
SFT dataset builder for HelloAgents Agentic-RL.

This module converts collected AgentTrajectory data into supervised
fine-tuning datasets.

Outputs:
- sft_messages.jsonl
    Chat-style messages format.

- sft_text.jsonl
    Text format with a "text" field, suitable for many SFT trainers.

- sft_report.md
    Dataset quality report.
"""

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.hello_agents.training.collector import TrajectoryCollector
from src.hello_agents.training.converters import trajectory_to_sft_example
from src.hello_agents.training.data import AgentTrajectory, SFTExample


DEFAULT_SFT_SYSTEM_PROMPT = """
你是一个会使用工具的 ReAct Agent。

你需要根据用户任务，决定是否调用工具，并按照以下格式输出：

Thought: 说明你下一步要做什么。
Action: 工具名。
Action Input: 工具输入。
Observation: 工具返回结果。

当你已经可以回答用户时，输出：

Final Answer: 最终答案。

要求：
- 工具调用要合理。
- 不要编造 Observation。
- 最终回答要清楚、结构化、适合学习。
""".strip()


@dataclass
class SFTDatasetConfig:
    """
    Configuration for SFT dataset building.
    """

    trajectory_path: str = "workspace/training/trajectories.jsonl"
    output_dir: str = "workspace/training/sft"

    min_reward: float = 0.7
    include_react_trace: bool = True
    include_system_prompt: bool = True
    system_prompt: str = DEFAULT_SFT_SYSTEM_PROMPT

    deduplicate: bool = True
    max_examples: Optional[int] = None

    min_answer_chars: int = 30


@dataclass
class SFTDatasetReport:
    """
    Report for generated SFT dataset.
    """

    trajectory_path: str
    output_dir: str

    total_trajectories: int
    reward_filtered_count: int
    final_example_count: int

    min_reward: float
    average_reward: float

    skipped_no_reward: int = 0
    skipped_low_reward: int = 0
    skipped_short_answer: int = 0
    skipped_duplicate: int = 0

    tool_counts: Dict[str, int] = field(default_factory=dict)

    message_output_path: str = ""
    text_output_path: str = ""
    report_output_path: str = ""

    def to_markdown(self) -> str:
        """
        Render report as markdown.
        """
        lines = []

        lines.append("# SFT Dataset Report")
        lines.append("")
        lines.append(f"- trajectory_path: `{self.trajectory_path}`")
        lines.append(f"- output_dir: `{self.output_dir}`")
        lines.append(f"- total_trajectories: {self.total_trajectories}")
        lines.append(f"- reward_filtered_count: {self.reward_filtered_count}")
        lines.append(f"- final_example_count: {self.final_example_count}")
        lines.append(f"- min_reward: {self.min_reward}")
        lines.append(f"- average_reward: {self.average_reward:.4f}")

        lines.append("")
        lines.append("## Skipped")
        lines.append(f"- skipped_no_reward: {self.skipped_no_reward}")
        lines.append(f"- skipped_low_reward: {self.skipped_low_reward}")
        lines.append(f"- skipped_short_answer: {self.skipped_short_answer}")
        lines.append(f"- skipped_duplicate: {self.skipped_duplicate}")

        lines.append("")
        lines.append("## Tool Counts")
        if self.tool_counts:
            for tool_name, count in sorted(self.tool_counts.items()):
                lines.append(f"- {tool_name}: {count}")
        else:
            lines.append("- No tool calls found.")

        lines.append("")
        lines.append("## Outputs")
        lines.append(f"- messages: `{self.message_output_path}`")
        lines.append(f"- text: `{self.text_output_path}`")
        lines.append(f"- report: `{self.report_output_path}`")

        return "\n".join(lines)


class SFTDatasetBuilder:
    """
    Build SFT datasets from saved trajectories.
    """

    def __init__(self, config: Optional[SFTDatasetConfig] = None):
        self.config = config or SFTDatasetConfig()
        self.collector = TrajectoryCollector(self.config.trajectory_path)

    @staticmethod
    def _hash_example(example: SFTExample) -> str:
        """
        Hash example content for deduplication.
        """
        payload = json.dumps(
            example.to_dict(),
            ensure_ascii=False,
            sort_keys=True,
        )

        return hashlib.md5(payload.encode("utf-8")).hexdigest()

    def _inject_system_prompt(self, example: SFTExample) -> SFTExample:
        """
        Add a system message to an SFT example.
        """
        if not self.config.include_system_prompt:
            return example

        messages = example.messages

        if messages and messages[0].get("role") == "system":
            return example

        return SFTExample(
            messages=[
                {
                    "role": "system",
                    "content": self.config.system_prompt,
                }
            ]
            + messages,
            source_trajectory_id=example.source_trajectory_id,
            metadata=example.metadata,
        )

    @staticmethod
    def messages_to_training_text(messages: List[Dict[str, str]]) -> str:
        """
        Convert chat messages into a plain text training string.

        This is intentionally model-agnostic.
        Later, a tokenizer-specific chat template can replace this.
        """
        parts = []

        for message in messages:
            role = message.get("role", "unknown")
            content = message.get("content", "")

            parts.append(f"<|{role}|>\n{content}")

        parts.append("<|end|>")

        return "\n\n".join(parts)

    def _is_valid_trajectory(self, trajectory: AgentTrajectory, report: SFTDatasetReport) -> bool:
        """
        Check whether a trajectory should be used for SFT.
        """
        if trajectory.reward is None:
            report.skipped_no_reward += 1
            return False

        if trajectory.reward < self.config.min_reward:
            report.skipped_low_reward += 1
            return False

        if len((trajectory.final_answer or "").strip()) < self.config.min_answer_chars:
            report.skipped_short_answer += 1
            return False

        return True

    def build_examples(self) -> tuple[List[SFTExample], SFTDatasetReport]:
        """
        Build SFT examples and report.
        """
        trajectories = self.collector.load_all()

        rewards = [
            trajectory.reward
            for trajectory in trajectories
            if trajectory.reward is not None
        ]

        average_reward = sum(rewards) / len(rewards) if rewards else 0.0

        report = SFTDatasetReport(
            trajectory_path=self.config.trajectory_path,
            output_dir=self.config.output_dir,
            total_trajectories=len(trajectories),
            reward_filtered_count=0,
            final_example_count=0,
            min_reward=self.config.min_reward,
            average_reward=average_reward,
        )

        examples: List[SFTExample] = []
        seen_hashes = set()

        for trajectory in trajectories:
            for tool_name in trajectory.tool_names():
                report.tool_counts[tool_name] = report.tool_counts.get(tool_name, 0) + 1

            if not self._is_valid_trajectory(trajectory, report):
                continue

            report.reward_filtered_count += 1

            example = trajectory_to_sft_example(
                trajectory,
                include_react_trace=self.config.include_react_trace,
            )
            example = self._inject_system_prompt(example)

            if self.config.deduplicate:
                example_hash = self._hash_example(example)

                if example_hash in seen_hashes:
                    report.skipped_duplicate += 1
                    continue

                seen_hashes.add(example_hash)

            examples.append(example)

            if self.config.max_examples is not None and len(examples) >= self.config.max_examples:
                break

        report.final_example_count = len(examples)

        return examples, report

    def export(self) -> SFTDatasetReport:
        """
        Build and export SFT datasets.
        """
        examples, report = self.build_examples()

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        message_output_path = output_dir / "sft_messages.jsonl"
        text_output_path = output_dir / "sft_text.jsonl"
        report_output_path = output_dir / "sft_report.md"

        with message_output_path.open("w", encoding="utf-8") as f:
            for example in examples:
                f.write(
                    json.dumps(example.to_dict(), ensure_ascii=False)
                    + "\n"
                )

        with text_output_path.open("w", encoding="utf-8") as f:
            for example in examples:
                text = self.messages_to_training_text(example.messages)

                payload = {
                    "text": text,
                    "source_trajectory_id": example.source_trajectory_id,
                    "reward": example.metadata.get("reward"),
                    "agent_name": example.metadata.get("agent_name"),
                }

                f.write(
                    json.dumps(payload, ensure_ascii=False)
                    + "\n"
                )

        report.message_output_path = str(message_output_path)
        report.text_output_path = str(text_output_path)
        report.report_output_path = str(report_output_path)

        report_output_path.write_text(
            report.to_markdown(),
            encoding="utf-8",
        )

        return report