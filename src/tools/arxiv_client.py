from __future__ import annotations

import re

import arxiv

from src.state import Paper


_WHITESPACE_RE = re.compile(r"\s+")


def _clean(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text or "").strip()


def search_arxiv(
    query: str,
    max_results: int = 5,
    delay_seconds: float = 3.0,
    num_retries: int = 3,
) -> list[Paper]:
    if not query or not query.strip():
        return []

    client = arxiv.Client(
        page_size=max(max_results, 10),
        delay_seconds=delay_seconds,
        num_retries=num_retries,
    )

    search = arxiv.Search(
        query=query.strip(),
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
        sort_order=arxiv.SortOrder.Descending,
    )

    papers: list[Paper] = []
    seen_ids: set[str] = set()

    for result in client.results(search):
        arxiv_id = result.entry_id.split("/")[-1].split("v")[0]
        if arxiv_id in seen_ids:
            continue
        seen_ids.add(arxiv_id)

        papers.append(
            Paper(
                arxiv_id=arxiv_id,
                title=_clean(result.title),
                authors=[a.name for a in result.authors],
                abstract=_clean(result.summary),
                published=result.published.date().isoformat(),
                pdf_url=result.pdf_url,
            )
        )

        if len(papers) >= max_results:
            break

    return papers
