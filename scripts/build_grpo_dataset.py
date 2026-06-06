from pathlib import Path
import argparse
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.training import GRPODatasetBuilder, GRPODatasetConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build GRPO-style groups from HelloAgents trajectories."
    )

    parser.add_argument(
        "--trajectory_path",
        type=str,
        default="workspace/training/trajectories.jsonl",
        help="Path to trajectories.jsonl.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="workspace/training/grpo",
        help="Output directory for GRPO-style dataset.",
    )

    parser.add_argument(
        "--min_group_size",
        type=int,
        default=2,
        help="Minimum number of trajectories required for one task group.",
    )

    parser.add_argument(
        "--min_reward",
        type=float,
        default=0.0,
        help="Minimum reward for trajectories included in groups.",
    )

    parser.add_argument(
        "--max_groups",
        type=int,
        default=None,
        help="Maximum number of groups to export.",
    )

    parser.add_argument(
        "--no_pairs",
        action="store_true",
        help="If set, do not build preference pairs.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    config = GRPODatasetConfig(
        trajectory_path=args.trajectory_path,
        output_dir=args.output_dir,
        min_group_size=args.min_group_size,
        min_reward=args.min_reward,
        max_groups=args.max_groups,
        build_preference_pairs=not args.no_pairs,
    )

    builder = GRPODatasetBuilder(config)
    report = builder.export()

    print(report.to_markdown())


if __name__ == "__main__":
    main()