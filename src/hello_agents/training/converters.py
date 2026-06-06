"""
Converters from trajectories to training examples.

This module turns AgentTrajectory objects into:
- SFT examples
- GRPO groups
"""

from typing import List

from src.hello_agents.training.data import (
    AgentTrajectory,
    GRPOGroup,
    SFTExample,
)


def trajectory_to_sft_example(
    trajectory: AgentTrajectory,
    include_react_trace: bool = True,
) -> SFTExample:
    """
    Convert one trajectory into one SFT example.

    If include_react_trace=True, the assistant target includes
    thought/action/observation trace plus final answer.

    If include_react_trace=False, the assistant target only includes final answer.
    """
    if include_react_trace:
        trace_parts = []

        for step in trajectory.steps:
            if step.thought:
                trace_parts.append(f"Thought: {step.thought}")

            if step.action:
                trace_parts.append(f"Action: {step.action}")

            if step.action_input:
                trace_parts.append(f"Action Input: {step.action_input}")

            if step.observation:
                trace_parts.append(f"Observation: {step.observation}")

        trace_parts.append(
            "Final Answer: " + trajectory.final_answer
        )

        assistant_content = "\n".join(trace_parts)

    else:
        assistant_content = trajectory.final_answer

    return SFTExample(
        messages=[
            {
                "role": "user",
                "content": trajectory.task,
            },
            {
                "role": "assistant",
                "content": assistant_content,
            },
        ],
        source_trajectory_id=trajectory.trajectory_id,
        metadata={
            "agent_name": trajectory.agent_name,
            "reward": trajectory.reward,
            "created_at": trajectory.created_at.isoformat(),
        },
    )


def trajectories_to_sft_examples(
    trajectories: List[AgentTrajectory],
    min_reward: float = 0.7,
    include_react_trace: bool = True,
) -> List[SFTExample]:
    """
    Convert high-quality trajectories into SFT examples.
    """
    examples = []

    for trajectory in trajectories:
        if trajectory.reward is None:
            continue

        if trajectory.reward < min_reward:
            continue

        examples.append(
            trajectory_to_sft_example(
                trajectory,
                include_react_trace=include_react_trace,
            )
        )

    return examples


def build_grpo_groups_by_task(
    trajectories: List[AgentTrajectory],
) -> List[GRPOGroup]:
    """
    Build GRPO groups by exact task string.

    In real training, grouping should be done by prompt/task id.
    Here we use exact task string as a simple fallback.
    """
    grouped = {}

    for trajectory in trajectories:
        grouped.setdefault(trajectory.task, []).append(trajectory)

    groups = []

    for task, task_trajectories in grouped.items():
        if len(task_trajectories) < 2:
            continue

        groups.append(
            GRPOGroup(
                task=task,
                trajectories=task_trajectories,
            )
        )

    return groups