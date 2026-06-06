from pathlib import Path
import argparse
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.evaluation import (
    FailureAnalysisReporter,
    FailureAnalyzer,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Analyze failure modes from HelloAgents eval_results.json."
    )

    parser.add_argument(
        "--result_path",
        type=str,
        default="workspace/evaluation/eval_results.json",
        help="Path to eval_results.json.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="workspace/evaluation/failure_analysis",
        help="Output directory for failure analysis reports.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    analyzer = FailureAnalyzer(
        result_path=args.result_path,
    )

    report = analyzer.analyze()

    reporter = FailureAnalysisReporter(
        output_dir=args.output_dir,
    )

    json_path = reporter.save_json(report)
    md_path = reporter.save_markdown(report)

    print("=" * 80)
    print("Failure Analysis Finished")
    print("=" * 80)
    print(f"result_path: {args.result_path}")
    print(f"failed_case_count: {report.failed_case_count}")
    print(f"pass_rate: {report.pass_rate:.3f}")
    print(f"average_score: {report.average_score:.3f}")
    print(f"json_path: {json_path}")
    print(f"md_path: {md_path}")

    print("")
    print("Top failed metrics:")
    for metric_name, count in sorted(
        report.failed_metric_counts.items(),
        key=lambda item: item[1],
        reverse=True,
    )[:5]:
        print(f"- {metric_name}: {count}")

    print("")
    print("Suggestions:")
    for suggestion in report.improvement_suggestions:
        print(f"- {suggestion}")


if __name__ == "__main__":
    main()