"""
tests/test_export.py
Tests for HTML and PDF export functionality.
"""
from __future__ import annotations

import re
import pytest


class TestHTMLExporter:
    def test_markdown_to_html_basic(self):
        from export.html_exporter import markdown_to_html
        html = markdown_to_html("# Hello\n\nWorld")
        assert "<h1" in html
        assert "Hello" in html
        assert "World" in html

    def test_confidence_badge_rendered(self):
        from export.html_exporter import markdown_to_html
        html = markdown_to_html("AI grew 40%. [confidence: 0.85]")
        assert "confidence-badge" in html
        assert "85%" in html

    def test_high_confidence_badge_class(self):
        from export.html_exporter import markdown_to_html
        html = markdown_to_html("Claim. [confidence: 0.90]")
        assert "badge-high" in html

    def test_medium_confidence_badge_class(self):
        from export.html_exporter import markdown_to_html
        html = markdown_to_html("Claim. [confidence: 0.65]")
        assert "badge-medium" in html

    def test_low_confidence_badge_class(self):
        from export.html_exporter import markdown_to_html
        html = markdown_to_html("Claim. [confidence: 0.30]")
        assert "badge-low" in html

    def test_render_html_is_complete_page(self):
        from export.html_exporter import render_html
        html = render_html("# Test Report\n\nFacts here.", "Test Topic")
        assert "<!DOCTYPE html>" in html
        assert "Test Topic" in html
        assert "Test Report" in html

    def test_render_html_has_legend(self):
        from export.html_exporter import render_html
        html = render_html("# Report\n\nContent.", "Topic")
        assert "legend" in html.lower()

    def test_render_html_tables(self):
        from export.html_exporter import render_html
        md = "| Col1 | Col2 |\n|------|------|\n| A | B |"
        html = render_html(md, "Topic")
        assert "<table" in html

    def test_render_html_multiple_badges(self):
        from export.html_exporter import render_html
        md = (
            "Claim one. [confidence: 0.90]\n\n"
            "Claim two. [confidence: 0.60]\n\n"
            "Claim three. [confidence: 0.35]"
        )
        html = render_html(md, "Topic")
        # All three badge classes should appear
        assert "badge-high" in html
        assert "badge-medium" in html
        assert "badge-low" in html


class TestPDFExporter:
    def test_pdf_raises_on_missing_weasyprint(self):
        """PDF export raises ImportError when WeasyPrint is unavailable."""
        import sys
        from unittest.mock import patch

        # Remove weasyprint from sys.modules to simulate absence
        with patch.dict(sys.modules, {"weasyprint": None}):
            from importlib import reload
            import export.pdf_exporter as pdf_mod
            reload(pdf_mod)

            with pytest.raises((ImportError, Exception)):
                pdf_mod.render_pdf("<html><body>test</body></html>")

    def test_pdf_called_with_html(self):
        """render_pdf calls WeasyPrint HTML with the provided string."""
        from unittest.mock import MagicMock, patch

        mock_html_cls = MagicMock()
        mock_html_instance = MagicMock()
        mock_html_instance.write_pdf.return_value = b"%PDF-fake"
        mock_html_cls.return_value = mock_html_instance

        mock_font_config = MagicMock()

        with patch("export.pdf_exporter.HTML", mock_html_cls), \
             patch("export.pdf_exporter.FontConfiguration", return_value=mock_font_config):
            from export.pdf_exporter import render_pdf
            result = render_pdf("<html><body>test</body></html>")

        assert result == b"%PDF-fake"
        mock_html_cls.assert_called_once()


class TestExportIntegration:
    """Full round-trip: markdown → HTML → verify structure."""

    SAMPLE_REPORT = """# AI Research Report: Machine Learning 2024

## Executive Summary

Machine learning capabilities expanded dramatically in 2024. [confidence: 0.92]
The transformer architecture remained dominant. [confidence: 0.88]

## Key Findings

Large language models achieved human-level performance on many benchmarks. [confidence: 0.78]

⚠️ **Disputed:** Some researchers claim AGI was achieved in 2024. [confidence: 0.15]

## References

[1] AI Progress Report — https://ai-progress.org/2024
[2] Nature ML Review — https://nature.com/ml-review-2024
"""

    def test_report_preserves_content(self):
        from export.html_exporter import render_html
        html = render_html(self.SAMPLE_REPORT, "Machine Learning 2024")
        assert "Machine Learning" in html
        assert "Executive Summary" in html
        assert "Key Findings" in html

    def test_report_has_four_badges(self):
        from export.html_exporter import render_html
        html = render_html(self.SAMPLE_REPORT, "Test")
        # Count badge spans
        badge_count = len(re.findall(r'class="confidence-badge', html))
        assert badge_count == 4  # 4 [confidence: X.XX] tokens in sample
