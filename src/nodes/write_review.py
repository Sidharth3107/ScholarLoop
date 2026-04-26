from __future__ import annotations

from google import genai
from google.genai import types

from src.config import get_settings
from src.llm_retry import call_with_retry
from src.prompts import WRITING_SYSTEM
from src.state import AgentState, Finding, Paper


def _format_findings_for_review(findings: list[Finding], papers: list[Paper]) -> str:
    paper_lookup = {p.arxiv_id: p for p in papers}
    lines: list[str] = []
    for f in findings:
        p = paper_lookup.get(f.arxiv_id)
        if p is None:
            continue
        results_str = "; ".join(f.key_results) if f.key_results else "n/a"
        limitations_str = "; ".join(f.limitations) if f.limitations else "n/a"
        lines.append(
            f"---\n"
            f"arxiv_id: {f.arxiv_id}\n"
            f"title: {p.title}\n"
            f"authors: {', '.join(p.authors)}\n"
            f"year: {p.published[:4] if p.published else 'n/a'}\n"
            f"pdf_url: {p.pdf_url}\n"
            f"problem: {f.problem}\n"
            f"method: {f.method}\n"
            f"key_results: {results_str}\n"
            f"limitations: {limitations_str}\n"
            f"relevance_to_topic: {f.relevance_to_topic}\n"
        )
    return "\n".join(lines)


def _usage_dict(response) -> dict:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {"node": "write_review", "input_tokens": 0, "output_tokens": 0,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    return {
        "node": "write_review",
        "input_tokens": getattr(meta, "prompt_token_count", 0) or 0,
        "output_tokens": getattr(meta, "candidates_token_count", 0) or 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": getattr(meta, "cached_content_token_count", 0) or 0,
    }


def write_review(state: AgentState) -> dict:
    settings = get_settings()
    client = genai.Client(api_key=settings.google_api_key)

    findings = state.get("findings", [])
    papers = state.get("papers", [])

    if not findings:
        review = (
            f"# Literature Review: {state['topic']}\n\n"
            f"## Introduction\n\n"
            f"No findings were extracted during the search iterations. The agent could not produce a review.\n\n"
            f"## References\n\n"
            f"_(none)_\n"
        )
        return {
            "final_review": review,
            "log": ["[write_review] no findings; emitted placeholder review"],
        }

    findings_block = _format_findings_for_review(findings, papers)

    user_message = (
        f"Research topic: {state['topic']}\n\n"
        f"Total papers reviewed: {len(findings)}\n\n"
        f"Structured findings (one block per paper):\n\n{findings_block}\n\n"
        f"Write the literature review now, following the section structure and citation rules in the system instruction."
    )

    config = types.GenerateContentConfig(
        system_instruction=WRITING_SYSTEM,
        max_output_tokens=settings.writing_max_tokens,
    )

    response = call_with_retry(lambda: client.models.generate_content(
        model=settings.writing_model,
        contents=user_message,
        config=config,
    ))

    review_text = (response.text or "").strip()

    log_line = f"[write_review] generated review ({len(review_text)} chars from {len(findings)} findings)"

    return {
        "final_review": review_text or "# Literature Review\n\n_(empty)_\n",
        "log": [log_line],
        "usage": [_usage_dict(response)],
    }
