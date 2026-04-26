from __future__ import annotations

from typing import Literal

from langgraph.graph import END, START, StateGraph

from src.config import get_settings
from src.nodes.evaluate import evaluate_completeness
from src.nodes.extract import extract_findings
from src.nodes.search import search_papers
from src.nodes.write_review import write_review
from src.state import AgentState


def should_loop(state: AgentState) -> Literal["continue", "finish"]:
    iteration = state.get("iteration", 0)
    max_iterations = state.get("max_iterations", 3)
    if iteration >= max_iterations:
        return "finish"

    evaluation = state.get("evaluation")
    if evaluation is None or not evaluation.should_continue:
        return "finish"

    refined_query = (evaluation.refined_query or "").strip()
    if not refined_query:
        return "finish"

    previous = {q.strip().lower() for q in state.get("previous_queries", [])}
    if refined_query.lower() in previous:
        return "finish"

    if state.get("last_search_new_count", 1) == 0:
        return "finish"

    return "continue"


def build_agent():
    graph = StateGraph(AgentState)

    graph.add_node("search_papers", search_papers)
    graph.add_node("extract_findings", extract_findings)
    graph.add_node("evaluate_completeness", evaluate_completeness)
    graph.add_node("write_review", write_review)

    graph.add_edge(START, "search_papers")
    graph.add_edge("search_papers", "extract_findings")
    graph.add_edge("extract_findings", "evaluate_completeness")
    graph.add_conditional_edges(
        "evaluate_completeness",
        should_loop,
        {
            "continue": "search_papers",
            "finish": "write_review",
        },
    )
    graph.add_edge("write_review", END)

    return graph.compile()


def initial_state(topic: str, max_papers: int | None = None, max_iterations: int | None = None) -> AgentState:
    settings = get_settings()
    return {
        "topic": topic,
        "max_iterations": max_iterations if max_iterations is not None else settings.max_iterations,
        "max_papers_per_iteration": max_papers if max_papers is not None else settings.max_papers_per_iteration,
        "iteration": 0,
        "current_query": "",
        "refined_query": None,
        "previous_queries": [],
        "papers": [],
        "findings": [],
        "evaluation": None,
        "evaluation_history": [],
        "final_review": None,
        "log": [],
        "usage": [],
        "last_search_new_count": 1,
    }
