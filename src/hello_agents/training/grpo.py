"""
GRPO-style dataset builder for HelloAgents Agentic-RL.

This module builds offline GRPO-style groups from collected trajectories.

Important:
- Real GRPO training usually generates multiple completions online for each prompt
  and computes rewards during training.
- Here we prepare an offline group dataset to understand the structure:
      same task -> multiple trajectories -> relative rewards.
"""

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional

from src.hello_agents.training.collector import TrajectoryCollector
from src.hello_agents.training.data import AgentTrajectory, GRPOGroup


@dataclass
class GRPODatasetConfig:
    """
    Configuration for building GRPO-style datasets.
    """

    trajectory_path: str = "workspace/training/trajectories.jsonl"
    output_dir: str = "workspace/training/grpo"

    min_group_size: int = 2
    min_reward: float = 0.0
    max_groups: Optional[int] = None

    include_full_trajectory: bool = True
    build_preference_pairs: bool = True


@dataclass
class GRPOCandidate:
    """
    One candidate trajectory inside a GRPO group.
    """

    trajectory_id: str
    final_answer: str
    reward: float
    normalized_reward: float
    advantage: float
    tool_names: List[str] = field(default_factory=list)

    def to_dict(self) -> Dict:
        return {
            "trajectory_id": self.trajectory_id,
            "final_answer": self.final_answer,
            "reward": self.reward,
            "normalized_reward": self.normalized_reward,
            "advantage": self.advantage,
            "tool_names": self.tool_names,
        }


@dataclass
class GRPOPromptGroup:
    """
    A compact GRPO-style group for one task.
    """

    task: str
    candidates: List[GRPOCandidate]
    group_id: str

    def to_dict(self) -> Dict:
        return {
            "group_id": self.group_id,
            "task": self.task,
            "candidates": [
                candidate.to_dict()
                for candidate in self.candidates
            ],
        }


@dataclass
class PreferencePair:
    """
    A winner-loser pair extracted from one GRPO group.

    This is useful for DPO-style or preference-style analysis.
    """

    task: str
    winner_trajectory_id: str
    loser_trajectory_id: str
    winner_answer: str
    loser_answer: str
    winner_reward: float
    loser_reward: float
    reward_gap: float

    def to_dict(self) -> Dict:
        return {
            "task": self.task,
            "winner_trajectory_id": self.winner_trajectory_id,
            "loser_trajectory_id": self.loser_trajectory_id,
            "winner_answer": self.winner_answer,
            "loser_answer": self.loser_answer,
            "winner_reward": self.winner_reward,
            "loser_reward": self.loser_reward,
            "reward_gap": self.reward_gap,
        }


@dataclass
class GRPODatasetReport:
    """
    Report for GRPO-style dataset construction.
    """

    trajectory_path: str
    output_dir: str

    total_trajectories: int
    eligible_trajectories: int
    group_count: int
    prompt_group_count: int
    preference_pair_count: int

    min_group_size: int
    min_reward: float

    skipped_no_reward: int = 0
    skipped_low_reward: int = 0
    skipped_small_group: int = 0

    average_group_size: float = 0.0
    average_reward: float = 0.0

    tool_counts: Dict[str, int] = field(default_factory=dict)

    groups_output_path: str = ""
    prompts_output_path: str = ""
    pairs_output_path: str = ""
    report_output_path: str = ""

    def to_markdown(self) -> str:
        lines = []

        lines.append("# GRPO Dataset Report")
        lines.append("")
        lines.append(f"- trajectory_path: `{self.trajectory_path}`")
        lines.append(f"- output_dir: `{self.output_dir}`")
        lines.append(f"- total_trajectories: {self.total_trajectories}")
        lines.append(f"- eligible_trajectories: {self.eligible_trajectories}")
        lines.append(f"- group_count: {self.group_count}")
        lines.append(f"- prompt_group_count: {self.prompt_group_count}")
        lines.append(f"- preference_pair_count: {self.preference_pair_count}")
        lines.append(f"- min_group_size: {self.min_group_size}")
        lines.append(f"- min_reward: {self.min_reward}")
        lines.append(f"- average_group_size: {self.average_group_size:.3f}")
        lines.append(f"- average_reward: {self.average_reward:.3f}")

        lines.append("")
        lines.append("## Skipped")
        lines.append(f"- skipped_no_reward: {self.skipped_no_reward}")
        lines.append(f"- skipped_low_reward: {self.skipped_low_reward}")
        lines.append(f"- skipped_small_group: {self.skipped_small_group}")

        lines.append("")
        lines.append("## Tool Counts")
        if self.tool_counts:
            for tool_name, count in sorted(self.tool_counts.items()):
                lines.append(f"- {tool_name}: {count}")
        else:
            lines.append("- No tool calls found.")

        lines.append("")
        lines.append("## Outputs")
        lines.append(f"- groups: `{self.groups_output_path}`")
        lines.append(f"- prompts: `{self.prompts_output_path}`")
        lines.append(f"- preference_pairs: `{self.pairs_output_path}`")
        lines.append(f"- report: `{self.report_output_path}`")

        return "\n".join(lines)


class GRPODatasetBuilder:
    """
    Build GRPO-style groups from saved trajectories.
    """

    def __init__(self, config: Optional[GRPODatasetConfig] = None):
        self.config = config or GRPODatasetConfig()
        self.collector = TrajectoryCollector(self.config.trajectory_path)

    def _filter_trajectories(
        self,
        trajectories: List[AgentTrajectory],
        report: GRPODatasetReport,
    ) -> List[AgentTrajectory]:
        """
        Keep trajectories with valid rewards.
        """
        filtered = []

        for trajectory in trajectories:
            if trajectory.reward is None:
                report.skipped_no_reward += 1
                continue

            if trajectory.reward < self.config.min_reward:
                report.skipped_low_reward += 1
                continue

            filtered.append(trajectory)

            for tool_name in trajectory.tool_names():
                report.tool_counts[tool_name] = report.tool_counts.get(tool_name, 0) + 1

        return filtered

    @staticmethod
    def _group_by_task(trajectories: List[AgentTrajectory]) -> Dict[str, List[AgentTrajectory]]:
        """
        Group trajectories by exact task string.
        """
        groups: Dict[str, List[AgentTrajectory]] = {}

        for trajectory in trajectories:
            task = trajectory.task.strip()
            groups.setdefault(task, []).append(trajectory)

        return groups

    @staticmethod
    def _build_prompt_group(group: GRPOGroup) -> GRPOPromptGroup:
        """
        Convert a full GRPOGroup into a compact prompt group.

        We compute:
        - normalized_reward: reward scaled within the group.
        - advantage: reward - group_mean_reward.
        """
        rewards = [
            trajectory.reward if trajectory.reward is not None else 0.0
            for trajectory in group.trajectories
        ]

        min_reward = min(rewards)
        max_reward = max(rewards)
        mean_reward = sum(rewards) / len(rewards)

        candidates = []

        for trajectory in group.trajectories:
            reward = trajectory.reward if trajectory.reward is not None else 0.0

            if max_reward > min_reward:
                normalized_reward = (reward - min_reward) / (max_reward - min_reward)
            else:
                normalized_reward = 0.5

            advantage = reward - mean_reward

            candidates.append(
                GRPOCandidate(
                    trajectory_id=trajectory.trajectory_id,
                    final_answer=trajectory.final_answer,
                    reward=reward,
                    normalized_reward=normalized_reward,
                    advantage=advantage,
                    tool_names=trajectory.tool_names(),
                )
            )

        candidates.sort(key=lambda item: item.reward, reverse=True)

        return GRPOPromptGroup(
            task=group.task,
            candidates=candidates,
            group_id=group.group_id,
        )

    @staticmethod
    def _build_preference_pairs(group: GRPOGroup) -> List[PreferencePair]:
        """
        Build winner-loser pairs from one group.

        We use the best trajectory as winner and pair it with lower-reward candidates.
        """
        sorted_trajectories = group.sorted_by_reward()

        if len(sorted_trajectories) < 2:
            return []

        winner = sorted_trajectories[0]
        winner_reward = winner.reward if winner.reward is not None else 0.0

        pairs = []

        for loser in sorted_trajectories[1:]:
            loser_reward = loser.reward if loser.reward is not None else 0.0
            reward_gap = winner_reward - loser_reward

            if reward_gap <= 0:
                continue

            pairs.append(
                PreferencePair(
                    task=group.task,
                    winner_trajectory_id=winner.trajectory_id,
                    loser_trajectory_id=loser.trajectory_id,
                    winner_answer=winner.final_answer,
                    loser_answer=loser.final_answer,
                    winner_reward=winner_reward,
                    loser_reward=loser_reward,
                    reward_gap=reward_gap,
                )
            )

        return pairs

    def build(self) -> tuple[List[GRPOGroup], List[GRPOPromptGroup], List[PreferencePair], GRPODatasetReport]:
        """
        Build full groups, compact prompt groups, preference pairs, and report.
        """
        trajectories = self.collector.load_all()

        report = GRPODatasetReport(
            trajectory_path=self.config.trajectory_path,
            output_dir=self.config.output_dir,
            total_trajectories=len(trajectories),
            eligible_trajectories=0,
            group_count=0,
            prompt_group_count=0,
            preference_pair_count=0,
            min_group_size=self.config.min_group_size,
            min_reward=self.config.min_reward,
        )

        eligible = self._filter_trajectories(trajectories, report)
        report.eligible_trajectories = len(eligible)

        rewards = [
            trajectory.reward
            for trajectory in eligible
            if trajectory.reward is not None
        ]
        report.average_reward = sum(rewards) / len(rewards) if rewards else 0.0

        grouped = self._group_by_task(eligible)

        full_groups: List[GRPOGroup] = []

        for task, task_trajectories in grouped.items():
            if len(task_trajectories) < self.config.min_group_size:
                report.skipped_small_group += 1
                continue

            full_groups.append(
                GRPOGroup(
                    task=task,
                    trajectories=task_trajectories,
                )
            )

            if self.config.max_groups is not None and len(full_groups) >= self.config.max_groups:
                break

        prompt_groups = [
            self._build_prompt_group(group)
            for group in full_groups
        ]

        preference_pairs: List[PreferencePair] = []

        if self.config.build_preference_pairs:
            for group in full_groups:
                preference_pairs.extend(
                    self._build_preference_pairs(group)
                )

        report.group_count = len(full_groups)
        report.prompt_group_count = len(prompt_groups)
        report.preference_pair_count = len(preference_pairs)

        if full_groups:
            report.average_group_size = (
                sum(len(group.trajectories) for group in full_groups)
                / len(full_groups)
            )

        return full_groups, prompt_groups, preference_pairs, report

    def export(self) -> GRPODatasetReport:
        """
        Export GRPO-style dataset files.
        """
        full_groups, prompt_groups, preference_pairs, report = self.build()

        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        groups_output_path = output_dir / "grpo_groups.jsonl"
        prompts_output_path = output_dir / "grpo_prompts.jsonl"
        pairs_output_path = output_dir / "preference_pairs.jsonl"
        report_output_path = output_dir / "grpo_report.md"

        with groups_output_path.open("w", encoding="utf-8") as f:
            for group in full_groups:
                payload = group.to_dict()
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")

        with prompts_output_path.open("w", encoding="utf-8") as f:
            for group in prompt_groups:
                f.write(json.dumps(group.to_dict(), ensure_ascii=False) + "\n")

        with pairs_output_path.open("w", encoding="utf-8") as f:
            for pair in preference_pairs:
                f.write(json.dumps(pair.to_dict(), ensure_ascii=False) + "\n")

        report.groups_output_path = str(groups_output_path)
        report.prompts_output_path = str(prompts_output_path)
        report.pairs_output_path = str(pairs_output_path)
        report.report_output_path = str(report_output_path)

        report_output_path.write_text(
            report.to_markdown(),
            encoding="utf-8",
        )

        return report