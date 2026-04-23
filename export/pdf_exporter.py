"""
export/pdf_exporter.py
Converts HTML to PDF using WeasyPrint.
Note: Requires system GTK libraries (install via Docker or system package manager).
"""
from __future__ import annotations

import structlog

log = structlog.get_logger(__name__)


def render_pdf(html: str) -> bytes:
    """
    Render HTML string to PDF bytes using WeasyPrint.

    Args:
        html: Full HTML page string (from html_exporter.render_html)

    Returns:
        PDF as bytes

    Raises:
        ImportError if WeasyPrint is not installed / GTK libs missing
    """
    try:
        from weasyprint import HTML, CSS  # type: ignore
        from weasyprint.text.fonts import FontConfiguration  # type: ignore

        font_config = FontConfiguration()
        pdf_bytes = HTML(string=html).write_pdf(font_config=font_config)
        log.info("pdf_exporter.ok", bytes=len(pdf_bytes))
        return pdf_bytes

    except ImportError as e:
        log.error("pdf_exporter.unavailable", error=str(e))
        raise ImportError(
            "WeasyPrint is not available. PDF export requires WeasyPrint and GTK system "
            "libraries. Use Docker for PDF export, or choose markdown/HTML format instead."
        ) from e
    except Exception as e:
        log.error("pdf_exporter.failed", error=str(e))
        raise
