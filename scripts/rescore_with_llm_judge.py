from pathlib import Path
import argparse
import json
import shutil
import sys
from datetime import datetime


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.training import (
    AgentTrajectory,
    HybridRuleLLMJudgeReward,
    LLMJudgeConfig,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rescore HelloAgents trajectories with hybrid rule + LLM judge reward."
    )

    parser.add_argument(
        "--trajectory_path",
        type=str,
        default="workspace/training/trajectories.jsonl",
        help="Path to trajectories.jsonl.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Optional output path. If not set, rewrite trajectory_path.",
    )

    parser.add_argument(
        "--backup",
        action="store_true",
        help="If set, create a backup before rewriting.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only rescore the first N trajectories. Useful for testing.",
    )

    parser.add_argument(
        "--rule_weight",
        type=float,
        default=0.6,
        help="Weight for rule-based reward.",
    )

    parser.add_argument(
        "--judge_weight",
        type=float,
        default=0.4,
        help="Weight for LLM judge reward.",
    )

    parser.add_argument(
        "--judge_temperature",
        type=float,
        default=0.0,
        help="LLM judge temperature.",
    )

    return parser.parse_args()


def load_trajectories(path: Path):
    trajectories = []

    if not path.exists():
        return trajectories

    with path.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()

            if not line:
                continue

            try:
                data = json.loads(line)
                trajectories.append(AgentTrajectory.from_dict(data))
            except Exception as e:
                print(f"[Skip invalid line] {e}")

    return trajectories


def save_trajectories(path: Path, trajectories):
    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("w", encoding="utf-8") as f:
        for trajectory in trajectories:
            f.write(
                json.dumps(
                    trajectory.to_dict(),
                    ensure_ascii=False,
                )
                + "\n"
            )


def main():
    args = parse_args()

    input_path = Path(args.trajectory_path)

    if not input_path.exists():
        raise FileNotFoundError(f"Trajectory file does not exist: {input_path}")

    if args.backup:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        backup_path = input_path.with_suffix(f".backup_llm_judge_{timestamp}.jsonl")
        shutil.copy2(input_path, backup_path)
        print(f"Backup saved to: {backup_path}")

    output_path = Path(args.output_path) if args.output_path else input_path

    trajectories = load_trajectories(input_path)

    judge_config = LLMJudgeConfig(
        model_temperature=args.judge_temperature,
        rule_weight=args.rule_weight,
        judge_weight=args.judge_weight,
    )

    reward_function = HybridRuleLLMJudgeReward(
        config=judge_config,
    )

    if args.limit is not None:
        target_count = min(args.limit, len(trajectories))
    else:
        target_count = len(trajectories)

    rewards = []

    print("=" * 80)
    print("Rescore with LLM Judge")
    print("=" * 80)
    print(f"input_path: {input_path}")
    print(f"output_path: {output_path}")
    print(f"target_count: {target_count}")
    print(f"rule_weight: {args.rule_weight}")
    print(f"judge_weight: {args.judge_weight}")

    for index in range(target_count):
        trajectory = trajectories[index]

        print("\n" + "-" * 80)
        print(f"Scoring {index + 1}/{target_count}")
        print(f"trajectory_id: {trajectory.trajectory_id}")
        print(f"task: {trajectory.task[:120]}")

        reward_result = reward_function.score(trajectory)

        trajectory.reward = reward_result.score
        trajectory.reward_details = reward_result.details

        rewards.append(reward_result.score)

        print(f"reward: {reward_result.score:.4f}")
        print(f"rule_score: {reward_result.details.get('rule_score')}")
        print(f"judge_score: {reward_result.details.get('judge_score')}")

    save_trajectories(output_path, trajectories)

    avg_reward = sum(rewards) / len(rewards) if rewards else 0.0

    print("\n" + "=" * 80)
    print("Done")
    print("=" * 80)
    print(f"rescored_count: {len(rewards)}")
    print(f"average_reward: {avg_reward:.4f}")

    if rewards:
        print(f"min_reward: {min(rewards):.4f}")
        print(f"max_reward: {max(rewards):.4f}")


if __name__ == "__main__":
    main()