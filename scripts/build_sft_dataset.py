from pathlib import Path
import argparse
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.training import SFTDatasetBuilder, SFTDatasetConfig


def parse_args():
    parser = argparse.ArgumentParser(
        description="Build SFT dataset from HelloAgents trajectories."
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
        default="workspace/training/sft",
        help="Output directory for SFT dataset.",
    )

    parser.add_argument(
        "--min_reward",
        type=float,
        default=0.7,
        help="Minimum trajectory reward required for SFT.",
    )

    parser.add_argument(
        "--max_examples",
        type=int,
        default=None,
        help="Maximum number of exported examples.",
    )

    parser.add_argument(
        "--no_react_trace",
        action="store_true",
        help="If set, export only final answers without ReAct trace.",
    )

    parser.add_argument(
        "--no_system_prompt",
        action="store_true",
        help="If set, do not add system prompt.",
    )

    parser.add_argument(
        "--no_deduplicate",
        action="store_true",
        help="If set, do not deduplicate examples.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    config = SFTDatasetConfig(
        trajectory_path=args.trajectory_path,
        output_dir=args.output_dir,
        min_reward=args.min_reward,
        include_react_trace=not args.no_react_trace,
        include_system_prompt=not args.no_system_prompt,
        deduplicate=not args.no_deduplicate,
        max_examples=args.max_examples,
    )

    builder = SFTDatasetBuilder(config)
    report = builder.export()

    print(report.to_markdown())


if __name__ == "__main__":
    main()