from __future__ import annotations

import operator
from typing import Annotated, TypedDict

from pydantic import BaseModel, Field


class Paper(BaseModel):
    arxiv_id: str
    title: str
    authors: list[str]
    abstract: str
    published: str
    pdf_url: str


class Finding(BaseModel):
    arxiv_id: str = Field(..., description="The arXiv ID of the paper this finding came from.")
    problem: str = Field(..., description="The problem the paper tries to solve, in 1-2 sentences.")
    method: str = Field(..., description="The specific method or approach used. Be concrete (architecture names, algorithm details).")
    key_results: list[str] = Field(..., description="3-5 concrete results, with metrics where the abstract gives them.")
    limitations: list[str] = Field(..., description="Stated or strongly-implied limitations of the work.")
    relevance_to_topic: str = Field(..., description="How this paper relates to the user's research topic, in 1-2 sentences.")


class EvaluationResult(BaseModel):
    coverage_score: float = Field(..., ge=0.0, le=1.0, description="0.0 (almost no coverage) to 1.0 (comprehensive).")
    gaps: list[str] = Field(..., description="Plain-English gaps in the current literature coverage. Empty list if none.")
    refined_query: str | None = Field(None, description="Next arXiv search query targeting the biggest gap. None if no gap.")
    should_continue: bool = Field(..., description="True if more research is needed and a meaningful refined query exists.")
    reasoning: str = Field(..., description="One paragraph explaining the score and decision.")


class AgentState(TypedDict, total=False):
    topic: str
    max_iterations: int
    max_papers_per_iteration: int
    iteration: int
    current_query: str
    refined_query: str | None
    previous_queries: Annotated[list[str], operator.add]
    papers: Annotated[list[Paper], operator.add]
    findings: Annotated[list[Finding], operator.add]
    evaluation: EvaluationResult | None
    evaluation_history: Annotated[list[EvaluationResult], operator.add]
    final_review: str | None
    log: Annotated[list[str], operator.add]
    usage: Annotated[list[dict], operator.add]
    last_search_new_count: int
