from __future__ import annotations

from src.config import get_settings
from src.state import AgentState
from src.tools.arxiv_client import search_arxiv


def search_papers(state: AgentState) -> dict:
    settings = get_settings()
    iteration = state.get("iteration", 0)
    topic = state["topic"]
    refined = state.get("refined_query")
    previous_queries = state.get("previous_queries", [])

    if iteration == 0 or not refined:
        query = topic
    else:
        query = refined

    max_papers = state.get("max_papers_per_iteration", settings.max_papers_per_iteration)

    results = search_arxiv(
        query=query,
        max_results=max_papers,
        delay_seconds=settings.arxiv_delay_seconds,
        num_retries=settings.arxiv_num_retries,
    )

    seen_ids = {p.arxiv_id for p in state.get("papers", [])}
    new_papers = [p for p in results if p.arxiv_id not in seen_ids]

    log_line = (
        f"[iter {iteration}] searched arXiv for '{query}' — "
        f"found {len(results)}, {len(new_papers)} new"
    )

    return {
        "current_query": query,
        "previous_queries": [query],
        "papers": new_papers,
        "log": [log_line],
        "last_search_new_count": len(new_papers),
    }
