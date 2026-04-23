"""
agents/formatter.py
Formatter Agent — converts the approved draft to the requested output format.
"""
from __future__ import annotations

from typing import Any
import structlog

from agents.base import BaseAgent
from config.settings import settings
from graph.state import ResearchState

log = structlog.get_logger(__name__)


def _render_confidence_badges_html(markdown_text: str) -> str:
    """
    Replace `[confidence: X.XX]` tokens with styled HTML badge spans.
    """
    import re

    def badge(match: re.Match) -> str:
        score = float(match.group(1))
        if score >= 0.8:
            color, label = "#22c55e", "🟢"
        elif score >= 0.5:
            color, label = "#f59e0b", "🟡"
        else:
            color, label = "#ef4444", "🔴"
        return (
            f'<span class="confidence-badge" style="background:{color}20;'
            f'border:1px solid {color};color:{color};border-radius:4px;'
            f'padding:1px 6px;font-size:0.75em;font-weight:600;'
            f'margin-left:4px;" title="Confidence score: {score:.0%}">'
            f'{label} {score:.0%}</span>'
        )

    return re.sub(r"\[confidence:\s*([\d.]+)\]", badge, markdown_text)


class FormatterAgent(BaseAgent):
    name = "formatter_agent"

    def __init__(self) -> None:
        super().__init__()

    def _to_markdown(self, draft: str) -> tuple[str, bytes]:
        return draft, draft.encode("utf-8")

    def _to_html(self, draft: str, topic: str) -> tuple[str, bytes]:
        from export.html_exporter import render_html
        html = render_html(draft, topic)
        return html, html.encode("utf-8")

    def _to_pdf(self, draft: str, topic: str) -> tuple[str, bytes]:
        from export.pdf_exporter import render_pdf
        from export.html_exporter import render_html
        html = render_html(draft, topic)
        pdf_bytes = render_pdf(html)
        return "[PDF binary output]", pdf_bytes

    def _run(self, state: ResearchState) -> dict[str, Any]:
        draft = state.get("draft_report", "")
        fmt = state.get("output_format", "markdown").lower()
        topic = state.get("topic", "Research Report")

        self._log.info("formatter.start", format=fmt)

        if not draft:
            self._log.warning("formatter.no_draft")
            return {
                "final_report": "# Error\n\nNo report was generated.",
                "final_report_bytes": b"",
                "status": "formatter_failed",
            }

        try:
            if fmt == "html":
                final, raw_bytes = self._to_html(draft, topic)
            elif fmt == "pdf":
                final, raw_bytes = self._to_pdf(draft, topic)
            else:
                final, raw_bytes = self._to_markdown(draft)

            self._log.info("formatter.done", format=fmt, bytes=len(raw_bytes))
            return {
                "final_report": final,
                "final_report_bytes": raw_bytes,
                "status": "complete",
            }
        except Exception as e:
            self._log.error("formatter.error", error=str(e))
            # Fallback to markdown if export fails
            md, md_bytes = self._to_markdown(draft)
            return {
                "final_report": md,
                "final_report_bytes": md_bytes,
                "errors": [f"formatter: export to {fmt} failed, returned markdown. Error: {e}"],
                "status": "complete",
            }
