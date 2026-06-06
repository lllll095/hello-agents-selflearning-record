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
    RuleBasedAgentReward,
    TrajectoryCollector,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Rescore saved HelloAgents trajectories with the latest reward function."
    )

    parser.add_argument(
        "--trajectory_path",
        type=str,
        default="workspace/training/trajectories.jsonl",
        help="Path to trajectories.jsonl.",
    )

    parser.add_argument(
        "--backup",
        action="store_true",
        help="If set, create a backup before rewriting.",
    )

    parser.add_argument(
        "--output_path",
        type=str,
        default=None,
        help="Optional output path. If not set, rewrite trajectory_path.",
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
        backup_path = input_path.with_suffix(f".backup_{timestamp}.jsonl")
        shutil.copy2(input_path, backup_path)
        print(f"Backup saved to: {backup_path}")

    output_path = Path(args.output_path) if args.output_path else input_path

    trajectories = load_trajectories(input_path)

    reward_function = RuleBasedAgentReward()

    rewards = []

    for trajectory in trajectories:
        reward_result = reward_function.score(trajectory)
        trajectory.reward = reward_result.score
        trajectory.reward_details = reward_result.details
        rewards.append(reward_result.score)

    save_trajectories(output_path, trajectories)

    avg_reward = sum(rewards) / len(rewards) if rewards else 0.0

    print("=" * 80)
    print("Rescore Trajectories")
    print("=" * 80)
    print(f"input_path: {input_path}")
    print(f"output_path: {output_path}")
    print(f"trajectory_count: {len(trajectories)}")
    print(f"average_reward: {avg_reward:.4f}")

    if rewards:
        print(f"min_reward: {min(rewards):.4f}")
        print(f"max_reward: {max(rewards):.4f}")

    print("Done.")


if __name__ == "__main__":
    main()