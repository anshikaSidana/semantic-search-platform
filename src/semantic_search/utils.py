from __future__ import annotations

from typing import Iterable

try:
    from rich.console import Console
    from rich.table import Table
except ModuleNotFoundError:  # pragma: no cover - fallback for minimal environments
    Console = None
    Table = None


if Console is not None:
    console = Console()
else:
    class _FallbackConsole:
        """Small console shim used when Rich is unavailable."""

        def print(self, *args, **kwargs) -> None:
            """Print output using built-in stdout fallback."""
            print(*args)

    console = _FallbackConsole()


def print_results(results: Iterable[dict]) -> None:
    """Render search results in a table."""
    if Table is None:
        for idx, item in enumerate(results, start=1):
            meta = item.get("meta") or {}
            score = item.get("similarity")
            if score is None:
                score = item.get("score", 0)
            console.print(f"{idx}. {meta.get('title', '')} ({score:.4f})")
        return

    table = Table(title="Semantic Search Results")
    table.add_column("Rank", justify="right")
    table.add_column("Score", justify="right")
    table.add_column("Title")
    table.add_column("Snippet")

    for idx, item in enumerate(results, start=1):
        meta = item.get("meta") or {}
        score = item.get("similarity")
        if score is None:
            score = item.get("score", 0)
        text = meta.get("text", "")
        snippet = (text[:120] + "...") if len(text) > 120 else text
        table.add_row(
            str(idx),
            f"{score:.4f}",
            str(meta.get("title", "")),
            snippet,
        )

    console.print(table)
