"""
export/html_exporter.py
Renders a markdown report to a full HTML page using Jinja2 template.
"""
from __future__ import annotations

import re
from pathlib import Path

import markdown as md_lib  # type: ignore
from jinja2 import Environment, FileSystemLoader

TEMPLATE_DIR = Path(__file__).parent / "templates"
_env = Environment(loader=FileSystemLoader(str(TEMPLATE_DIR)), autoescape=False)


def _badge_html(match: re.Match) -> str:
    """Convert [confidence: X.XX] inline tokens to styled HTML."""
    score = float(match.group(1))
    if score >= 0.8:
        cls, emoji = "badge-high", "🟢"
    elif score >= 0.5:
        cls, emoji = "badge-medium", "🟡"
    else:
        cls, emoji = "badge-low", "🔴"
    return (
        f'<span class="confidence-badge {cls}" title="Confidence: {score:.0%}">'
        f'{emoji} {score:.0%}</span>'
    )


def markdown_to_html(text: str) -> str:
    """Convert markdown to HTML with confidence badge injection."""
    # Replace badge tokens before converting (preserves them in HTML)
    text_with_badges = re.sub(
        r"\[confidence:\s*([\d.]+)\]", _badge_html, text
    )
    html = md_lib.markdown(
        text_with_badges,
        extensions=["tables", "fenced_code", "toc", "nl2br"],
    )
    return html


def render_html(markdown_text: str, topic: str) -> str:
    """Render full HTML page from markdown report text."""
    body_html = markdown_to_html(markdown_text)
    template = _env.get_template("report.html.j2")
    return template.render(title=topic, body=body_html)
