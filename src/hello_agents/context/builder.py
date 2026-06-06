"""
ContextBuilder for HelloAgents.

This module implements a lightweight GSSC pipeline:

G - Gather:
    Collect context candidates from user input, memory, notes, tools, etc.

S - Select:
    Select the most useful items under a token budget.

S - Structure:
    Organize selected items into clear sections.

C - Compress:
    Truncate or summarize oversized context blocks.

This is a practical lightweight version for our current Agent application.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional

from src.hello_agents.context.item import ContextItem


@dataclass
class ContextBuilderConfig:
    """
    Configuration for ContextBuilder.
    """

    max_context_tokens: int = 3000
    max_item_tokens: int = 800
    include_metadata: bool = False


@dataclass
class BuiltContext:
    """
    Final built context.
    """

    text: str
    selected_items: List[ContextItem]
    dropped_items: List[ContextItem]
    estimated_tokens: int
    section_counts: Dict[str, int] = field(default_factory=dict)


class ContextBuilder:
    """
    Build structured context for Agent calls.

    Typical usage:

        builder = ContextBuilder()
        builder.add_item("...", source="memory", priority=0.8)
        context = builder.build()
    """

    def __init__(self, config: Optional[ContextBuilderConfig] = None):
        self.config = config or ContextBuilderConfig()
        self.items: List[ContextItem] = []

    # ------------------------------------------------------------------
    # Gather
    # ------------------------------------------------------------------

    def add_item(
        self,
        content: str,
        source: str,
        priority: float = 0.5,
        metadata: Optional[Dict] = None,
    ) -> None:
        """
        Add one context item.
        """
        if not content or not content.strip():
            return

        self.items.append(
            ContextItem(
                content=content.strip(),
                source=source,
                priority=priority,
                metadata=metadata or {},
            )
        )

    def clear(self) -> None:
        """
        Clear all gathered items.
        """
        self.items = []

    # ------------------------------------------------------------------
    # Compress
    # ------------------------------------------------------------------

    def _compress_item(self, item: ContextItem) -> ContextItem:
        """
        Compress a single item if it is too long.

        Current implementation uses truncation.
        Later we can replace this with LLM summarization.
        """
        max_chars = self.config.max_item_tokens * 2

        if len(item.content) <= max_chars:
            return item

        compressed_content = (
            item.content[:max_chars]
            + "\n\n[Context truncated because it was too long.]"
        )

        return ContextItem(
            content=compressed_content,
            source=item.source,
            priority=item.priority,
            metadata={
                **item.metadata,
                "compressed": True,
                "original_char_length": len(item.content),
            },
        )

    # ------------------------------------------------------------------
    # Select
    # ------------------------------------------------------------------

    def _select_items(self) -> tuple[List[ContextItem], List[ContextItem], int]:
        """
        Select items under token budget.

        Strategy:
        1. Compress oversized items.
        2. Sort by priority descending.
        3. Add items until token budget is reached.
        """
        compressed_items = [
            self._compress_item(item)
            for item in self.items
        ]

        sorted_items = sorted(
            compressed_items,
            key=lambda item: (
                item.priority,
                item.created_at,
            ),
            reverse=True,
        )

        selected: List[ContextItem] = []
        dropped: List[ContextItem] = []
        used_tokens = 0

        for item in sorted_items:
            item_tokens = item.approximate_tokens()

            if used_tokens + item_tokens <= self.config.max_context_tokens:
                selected.append(item)
                used_tokens += item_tokens
            else:
                dropped.append(item)

        return selected, dropped, used_tokens

    # ------------------------------------------------------------------
    # Structure
    # ------------------------------------------------------------------

    def _group_by_source(self, items: List[ContextItem]) -> Dict[str, List[ContextItem]]:
        """
        Group context items by source.
        """
        groups: Dict[str, List[ContextItem]] = {}

        for item in items:
            groups.setdefault(item.source, []).append(item)

        return groups

    def _render_section(self, title: str, items: List[ContextItem]) -> str:
        """
        Render one context section.
        """
        if not items:
            return ""

        lines = []
        lines.append(f"## {title}")

        for index, item in enumerate(items, start=1):
            if self.config.include_metadata:
                lines.append(
                    f"\n[{index}] source={item.source}, "
                    f"priority={item.priority:.2f}, metadata={item.metadata}"
                )
            else:
                lines.append(f"\n[{index}]")

            lines.append(item.content)

        return "\n".join(lines)

    def _structure_items(self, items: List[ContextItem]) -> tuple[str, Dict[str, int]]:
        """
        Structure selected items into sections.
        """
        groups = self._group_by_source(items)

        section_order = [
            ("task", "Current Task"),
            ("user_input", "User Input"),
            ("memory", "Relevant Memory"),
            ("note", "Relevant Notes"),
            ("rag", "Retrieved Knowledge"),
            ("tool_observation", "Tool Observations"),
            ("system", "System Context"),
        ]

        rendered_sections = []
        section_counts: Dict[str, int] = {}

        used_sources = set()

        for source, title in section_order:
            source_items = groups.get(source, [])
            if source_items:
                rendered_sections.append(
                    self._render_section(title, source_items)
                )
                section_counts[source] = len(source_items)
                used_sources.add(source)

        # Render any unknown source at the end.
        for source, source_items in groups.items():
            if source in used_sources:
                continue

            rendered_sections.append(
                self._render_section(f"Other Context: {source}", source_items)
            )
            section_counts[source] = len(source_items)

        return "\n\n".join(rendered_sections), section_counts

    # ------------------------------------------------------------------
    # Build
    # ------------------------------------------------------------------

    def build(self) -> BuiltContext:
        """
        Build final context.
        """
        selected, dropped, estimated_tokens = self._select_items()
        text, section_counts = self._structure_items(selected)

        return BuiltContext(
            text=text,
            selected_items=selected,
            dropped_items=dropped,
            estimated_tokens=estimated_tokens,
            section_counts=section_counts,
        )