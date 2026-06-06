from pathlib import Path
import argparse
import sys
import time


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.applications import PaperResearchAgentApp


def parse_args():
    parser = argparse.ArgumentParser(
        description="Collect multiple rollouts for the same task for GRPO-style grouping."
    )

    parser.add_argument(
        "--task",
        type=str,
        required=True,
        help="Task prompt. Use exactly the same task to build a GRPO group.",
    )

    parser.add_argument(
        "--num_rollouts",
        type=int,
        default=4,
        help="Number of rollouts for this task.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Agent sampling temperature.",
    )

    parser.add_argument(
        "--sleep_seconds",
        type=float,
        default=1.0,
        help="Sleep seconds between rollouts.",
    )

    parser.add_argument(
        "--quiet",
        action="store_true",
        help="If set, reduce Agent verbose logs.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    print("=" * 80)
    print("Collect GRPO Rollouts")
    print("=" * 80)
    print(f"task: {args.task}")
    print(f"num_rollouts: {args.num_rollouts}")
    print(f"temperature: {args.temperature}")

    app = PaperResearchAgentApp(
        user_id="student_001",
        verbose=not args.quiet,
        agent_temperature=args.temperature,
    )

    for index in range(1, args.num_rollouts + 1):
        print("\n" + "=" * 80)
        print(f"Rollout {index}/{args.num_rollouts}")
        print("=" * 80)

        answer = app.ask(args.task)

        print("\n[Answer Preview]")
        print(answer[:800])

        print("\n[Last Trajectory]")
        print(app.show_last_trajectory())

        if index < args.num_rollouts:
            time.sleep(args.sleep_seconds)

    print("\nDone.")
    print("Now run:")
    print("python scripts/build_grpo_dataset.py")


if __name__ == "__main__":
    main()