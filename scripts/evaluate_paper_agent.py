from pathlib import Path
import argparse
import sys
from datetime import datetime


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.applications import PaperResearchAgentApp
from src.hello_agents.evaluation import (
    EvalCase,
    EvaluationReporter,
    EvaluationRunner,
    default_metrics,
    load_eval_cases,
    save_eval_cases,
)


def build_default_cases():
    """
    Build a small default evaluation set.

    This is a local smoke benchmark for PaperResearchAgentApp.
    """
    return [
        EvalCase(
            case_id="mcp_config_001",
            task="请通过 MCP 查看当前 Paper RAG 的配置，并说明每个配置项的含义。",
            task_type="mcp_resource",
            expected_keywords=[
                "PAPER_RAG_PROJECT_ROOT",
                "PAPER_RAG_ENGINE_CLASS",
            ],
            required_tools=["mcp"],
            min_reward=0.5,
            max_latency_seconds=120,
            metadata={
                "expected_protocols": ["mcp"],
            },
        ),
        EvalCase(
            case_id="calculator_001",
            task="请通过 MCP 调用 calculator，计算 12 * 8，并解释过程。",
            task_type="mcp_calculator",
            expected_keywords=[
                "96",
                "12",
                "8",
            ],
            required_tools=["mcp"],
            min_reward=0.5,
            max_latency_seconds=120,
            metadata={
                "expected_protocols": ["mcp"],
            },
        ),
        EvalCase(
            case_id="anp_memory_001",
            task="请通过 ANP 自动找合适的 Agent，查询我的学习偏好。",
            task_type="anp_memory",
            expected_keywords=[
                "偏好",
                "学习",
            ],
            required_tools=["anp"],
            min_reward=0.5,
            max_latency_seconds=120,
            metadata={
                "expected_protocols": ["anp"],
            },
        ),
        EvalCase(
            case_id="paper_rag_001",
            task="请基于论文库总结 AI-generated text detection 的主要方法。",
            task_type="paper_rag",
            expected_keywords=[
                "DetectGPT",
                "watermark",
                "AI-generated",
            ],
            required_tools=["paper_rag"],
            min_reward=0.5,
            max_latency_seconds=240,
            metadata={
                "is_rag_case": True,
            },
        ),
    ]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Evaluate PaperResearchAgentApp with local eval cases."
    )

    parser.add_argument(
        "--cases_path",
        type=str,
        default="workspace/evaluation/eval_cases.json",
        help="Path to eval cases JSON file.",
    )

    parser.add_argument(
        "--output_dir",
        type=str,
        default="workspace/evaluation",
        help="Output directory for evaluation results.",
    )

    parser.add_argument(
        "--create_default_cases",
        action="store_true",
        help="Create default eval cases and exit.",
    )

    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show verbose agent logs.",
    )

    parser.add_argument(
        "--temperature",
        type=float,
        default=0.0,
        help="Agent temperature during evaluation.",
    )

    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Only evaluate the first N cases.",
    )

    parser.add_argument(
        "--use_llm_judge",
        action="store_true",
        help="Enable optional LLM-as-Judge evaluation metric. This is slower and costs API calls.",
    )

    parser.add_argument(
        "--run_name",
        type=str,
        default=None,
        help="Name of this evaluation run, such as baseline, temp07, new_prompt.",
    )

    return parser.parse_args()


def main():
    args = parse_args()

    cases_path = Path(args.cases_path)

    if args.create_default_cases or not cases_path.exists():
        cases = build_default_cases()
        save_eval_cases(cases, cases_path)
        print(f"Default eval cases saved to: {cases_path}")

        if args.create_default_cases:
            return

    cases = load_eval_cases(cases_path)

    if args.limit is not None:
        cases = cases[: args.limit]

    app = PaperResearchAgentApp(
        user_id="student_001",
        verbose=args.verbose,
        agent_temperature=args.temperature,
    )

    metrics = default_metrics(
        include_llm_judge=args.use_llm_judge,
    )

    runner = EvaluationRunner(
        app=app,
        metrics=metrics,
    )
    summary = runner.run(cases)

    run_name = args.run_name
    if run_name is None:
        run_name = f"run_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    summary.metadata.update(
        {
            "run_name": run_name,
            "temperature": args.temperature,
            "cases_path": str(cases_path),
            "use_llm_judge": args.use_llm_judge,
        }
    )

    reporter = EvaluationReporter(output_dir=args.output_dir)
    json_path = reporter.save_json(summary)
    md_path = reporter.save_markdown(summary)

    print("\n" + "=" * 80)
    print("Evaluation finished")
    print("=" * 80)
    print(f"total_cases: {summary.total_cases}")
    print(f"passed_cases: {summary.passed_cases}")
    print(f"pass_rate: {summary.pass_rate:.3f}")
    print(f"average_score: {summary.average_score:.3f}")
    print(f"average_latency: {summary.average_latency:.2f}s")
    print(f"json_path: {json_path}")
    print(f"md_path: {md_path}")


if __name__ == "__main__":
    main()