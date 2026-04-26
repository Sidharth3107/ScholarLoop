from __future__ import annotations

from google import genai
from google.genai import types
from google.genai import errors as genai_errors

from src.config import get_settings
from src.llm_retry import call_with_retry
from src.prompts import EXTRACTION_SYSTEM
from src.state import AgentState, Finding, Paper


def _build_user_message(topic: str, paper: Paper) -> str:
    return (
        f"User research topic: {topic}\n\n"
        f"Paper to extract findings from:\n"
        f"arXiv ID: {paper.arxiv_id}\n"
        f"Title: {paper.title}\n"
        f"Authors: {', '.join(paper.authors)}\n"
        f"Abstract:\n{paper.abstract}\n\n"
        f"Return a single JSON object with the structured findings."
    )


def _usage_dict(response, node_name: str) -> dict:
    meta = getattr(response, "usage_metadata", None)
    if meta is None:
        return {"node": node_name, "input_tokens": 0, "output_tokens": 0,
                "cache_creation_input_tokens": 0, "cache_read_input_tokens": 0}
    return {
        "node": node_name,
        "input_tokens": getattr(meta, "prompt_token_count", 0) or 0,
        "output_tokens": getattr(meta, "candidates_token_count", 0) or 0,
        "cache_creation_input_tokens": 0,
        "cache_read_input_tokens": getattr(meta, "cached_content_token_count", 0) or 0,
    }


def _coerce_finding(parsed_obj, arxiv_id: str) -> Finding | None:
    if parsed_obj is None:
        return None
    if isinstance(parsed_obj, Finding):
        if not parsed_obj.arxiv_id:
            return parsed_obj.model_copy(update={"arxiv_id": arxiv_id})
        return parsed_obj
    if isinstance(parsed_obj, dict):
        data = dict(parsed_obj)
        data.setdefault("arxiv_id", arxiv_id)
        try:
            return Finding(**data)
        except Exception:
            return None
    return None


def _extract_one(client: genai.Client, model: str, max_tokens: int, topic: str, paper: Paper) -> tuple[Finding | None, dict]:
    user_message = _build_user_message(topic, paper)

    config = types.GenerateContentConfig(
        system_instruction=EXTRACTION_SYSTEM,
        response_mime_type="application/json",
        response_schema=Finding,
        max_output_tokens=max_tokens,
    )

    last_usage: dict = {}
    for attempt in range(2):
        try:
            response = call_with_retry(lambda: client.models.generate_content(
                model=model,
                contents=user_message,
                config=config,
            ))
        except genai_errors.APIError:
            if attempt == 1:
                raise
            continue

        last_usage = _usage_dict(response, "extract")
        finding = _coerce_finding(getattr(response, "parsed", None), paper.arxiv_id)
        if finding is not None:
            return finding, last_usage

    return None, last_usage


def extract_findings(state: AgentState) -> dict:
    settings = get_settings()
    client = genai.Client(api_key=settings.google_api_key)

    existing_ids = {f.arxiv_id for f in state.get("findings", [])}
    papers = [p for p in state.get("papers", []) if p.arxiv_id not in existing_ids]

    new_findings: list[Finding] = []
    usages: list[dict] = []
    log_lines: list[str] = []

    for paper in papers:
        finding, usage = _extract_one(
            client=client,
            model=settings.fast_model,
            max_tokens=settings.extraction_max_tokens,
            topic=state["topic"],
            paper=paper,
        )
        if usage:
            usages.append(usage)
        if finding is not None:
            new_findings.append(finding)
        else:
            log_lines.append(f"[extract] skipped {paper.arxiv_id}: malformed extraction after retry")

    log_lines.append(
        f"[iter {state.get('iteration', 0)}] extracted {len(new_findings)}/{len(papers)} findings"
    )

    return {
        "findings": new_findings,
        "log": log_lines,
        "usage": usages,
    }
