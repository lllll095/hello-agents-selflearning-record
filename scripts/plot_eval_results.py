from pathlib import Path
import argparse
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.evaluation import EvaluationDashboard


def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate static dashboard charts from HelloAgents evaluation results."
    )

    parser.add_argument(
        "--eval_result_path",
        type=str,
        default="workspace/evaluation/eval_results.json",
        help="Path to eval_results.json.",
    )

    parser.add_argument(
        "--failure_analysis_path",
        type=str,
        default=None,
        help="Optional path to failure_analysis.json.",
    )

    parser.add_argument(
        "--comparison_result_path",
        type=str,
        default=None,
        help="Optional path to comparison_results.json.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="workspace/evaluation/dashboard",
        help="Output directory for dashboard charts.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    dashboard = EvaluationDashboard(
        eval_result_path=args.eval_result_path,
        failure_analysis_path=args.failure_analysis_path,
        comparison_result_path=args.comparison_result_path,
        output_dir=args.output_dir,
    )

    generated_files = dashboard.generate()

    print("=" * 80)
    print("Evaluation Dashboard Generated")
    print("=" * 80)

    for path in generated_files:
        print(path)


if __name__ == "__main__":
    main()