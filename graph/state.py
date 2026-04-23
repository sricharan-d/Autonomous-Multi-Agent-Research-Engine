"""
graph/state.py
Shared LangGraph state definition with TypedDict + annotated reducers.
"""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


def _append(existing: list, new: list) -> list:
    """Reducer: append new items to existing list."""
    return existing + new


def _merge_dict(existing: dict, new: dict) -> dict:
    """Reducer: merge dicts (new values override existing)."""
    return {**existing, **new}


class ResearchState(TypedDict):
    # ── Inputs ─────────────────────────────────────────────────────
    topic: str
    output_format: str          # "markdown" | "html" | "pdf"

    # ── Research Agent outputs ──────────────────────────────────────
    search_results: Annotated[list[dict], _append]
    seen_url_hashes: Annotated[list[str], _append]

    # ── Fact-Check Agent outputs ────────────────────────────────────
    claims: Annotated[list[dict], _append]
    # claim shape: {
    #   "text": str,
    #   "sources": list[str],        # URLs
    #   "confidence": float,          # 0.0 – 1.0
    #   "status": "verified"|"disputed"|"unverified",
    #   "flags": list[str],           # e.g. ["outdated", "single_source"]
    # }

    # ── Synthesis Agent outputs ─────────────────────────────────────
    draft_report: str           # markdown with inline confidence badges

    # ── Critic Agent outputs ────────────────────────────────────────
    critique: dict              # {issues: [], severity: str, recommendation: str}

    # ── Formatter Agent outputs ─────────────────────────────────────
    final_report: str           # path to file OR rendered string
    final_report_bytes: bytes   # raw bytes for PDF download

    # ── Pipeline control ───────────────────────────────────────────
    iteration_count: int
    errors: Annotated[list[str], _append]
    agent_logs: Annotated[list[dict], _append]
    status: str                 # "running" | "complete" | "failed"
