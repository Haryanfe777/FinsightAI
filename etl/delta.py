"""Delta intelligence helpers for summarizing changes between two texts."""

from difflib import unified_diff


def summarize_delta(old_text: str, new_text: str, max_lines: int = 120) -> str:
    """Return a unified-diff snippet highlighting changes up to max_lines."""
    diff = list(
        unified_diff(
            old_text.splitlines(),
            new_text.splitlines(),
            fromfile="previous",
            tofile="current",
            lineterm="",
            n=2,
        )
    )
    if not diff:
        return "No material textual changes detected."
    snippet = diff[:max_lines]
    return "\n".join(snippet)
