"""
Trajectory collector for HelloAgents Agentic-RL.

This module saves and loads agent trajectories in JSONL format.
"""

import json
from pathlib import Path
from typing import List, Optional

from src.hello_agents.training.data import AgentTrajectory


class TrajectoryCollector:
    """
    Save and load trajectories.

    Default output:
        workspace/training/trajectories.jsonl
    """

    def __init__(
        self,
        output_path: str | Path = "workspace/training/trajectories.jsonl",
    ):
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def save(self, trajectory: AgentTrajectory) -> None:
        """
        Append one trajectory to JSONL file.
        """
        with self.output_path.open("a", encoding="utf-8") as f:
            f.write(
                json.dumps(
                    trajectory.to_dict(),
                    ensure_ascii=False,
                )
                + "\n"
            )

    def load_all(self) -> List[AgentTrajectory]:
        """
        Load all trajectories from JSONL file.
        """
        if not self.output_path.exists():
            return []

        trajectories = []

        with self.output_path.open("r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()

                if not line:
                    continue

                try:
                    data = json.loads(line)
                    trajectories.append(AgentTrajectory.from_dict(data))
                except Exception:
                    continue

        return trajectories

    def load_recent(self, limit: int = 20) -> List[AgentTrajectory]:
        """
        Load recent trajectories.
        """
        all_trajectories = self.load_all()
        return all_trajectories[-limit:]

    def count(self) -> int:
        """
        Count saved trajectories.
        """
        return len(self.load_all())

    def clear(self) -> None:
        """
        Clear trajectory file.
        """
        if self.output_path.exists():
            self.output_path.unlink()

        self.output_path.parent.mkdir(parents=True, exist_ok=True)

    def export_json(
        self,
        output_path: Optional[str | Path] = None,
    ) -> Path:
        """
        Export all trajectories to a JSON file.
        """
        trajectories = self.load_all()

        if output_path is None:
            output_path = self.output_path.with_suffix(".json")

        output_path = Path(output_path)

        payload = [
            trajectory.to_dict()
            for trajectory in trajectories
        ]

        output_path.write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

        return output_path