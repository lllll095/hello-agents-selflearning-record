from pathlib import Path
import argparse
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.evaluation import (
    EvalComparison,
    EvalComparisonReporter,
    summarize_eval_run,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Compare multiple HelloAgents evaluation runs."
    )

    parser.add_argument(
        "--result_paths",
        type=str,
        nargs="+",
        required=True,
        help="Paths to eval_results.json files.",
    )

    parser.add_argument(
        "--run_names",
        type=str,
        nargs="*",
        default=None,
        help="Optional names for runs. Must match number of result_paths if provided.",
    )

    parser.add_argument(
        "--baseline",
        type=str,
        default=None,
        help="Baseline run name. If omitted, first run is baseline.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="workspace/evaluation/comparison",
        help="Output directory for comparison results.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    if args.run_names and len(args.run_names) != len(args.result_paths):
        raise ValueError(
            "--run_names length must match --result_paths length."
        )

    run_summaries = []

    for index, result_path in enumerate(args.result_paths):
        run_name = None

        if args.run_names:
            run_name = args.run_names[index]

        summary = summarize_eval_run(
            result_path=result_path,
            run_name=run_name,
        )

        run_summaries.append(summary)

    baseline = args.baseline
    if baseline is None and run_summaries:
        baseline = run_summaries[0].run_name

    comparison = EvalComparison(
        runs=run_summaries,
        baseline_run_name=baseline,
    )

    reporter = EvalComparisonReporter(output_dir=args.output_dir)
    json_path = reporter.save_json(comparison)
    md_path = reporter.save_markdown(comparison)

    print("=" * 80)
    print("Evaluation Comparison Finished")
    print("=" * 80)
    print(f"runs: {[run.run_name for run in run_summaries]}")
    print(f"baseline: {baseline}")

    best_score = comparison.best_run_by_average_score()
    best_pass = comparison.best_run_by_pass_rate()

    if best_score:
        print(f"best average_score: {best_score.run_name} ({best_score.average_score:.3f})")

    if best_pass:
        print(f"best pass_rate: {best_pass.run_name} ({best_pass.pass_rate:.3f})")

    print(f"json_path: {json_path}")
    print(f"md_path: {md_path}")


if __name__ == "__main__":
    main()