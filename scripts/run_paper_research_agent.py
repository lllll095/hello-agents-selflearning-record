from pathlib import Path
import sys


# =========================
# 0. Make project root importable
# =========================

PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.append(str(PROJECT_ROOT))


from src.hello_agents.applications import PaperResearchAgentApp


def main():
    """
    Run the usable Paper Research Agent application.
    """
    app = PaperResearchAgentApp(
        user_id="student_001",
        verbose=True,
    )

    app.run_cli()


if __name__ == "__main__":
    main()