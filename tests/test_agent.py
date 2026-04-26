from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

from tests.conftest import make_structured_response, make_text_response


def _fake_arxiv_result(arxiv_id: str, title: str):
    return SimpleNamespace(
        entry_id=f"http://arxiv.org/abs/{arxiv_id}v1",
        title=title,
        authors=[SimpleNamespace(name="Test Author")],
        summary=f"Abstract for {title}.",
        published=datetime(2024, 1, 15),
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


def _make_finding(arxiv_id: str, relevance: str = "Relevant."):
    from src.state import Finding
    return Finding(
        arxiv_id=arxiv_id,
        problem="p",
        method="m",
        key_results=["r1", "r2"],
        limitations=["l1"],
        relevance_to_topic=relevance,
    )


def test_full_loop_with_mocks_iterates_then_finishes():
    from src.agent import build_agent, initial_state
    from src.state import EvaluationResult

    arxiv_iter1 = [
        _fake_arxiv_result("2101.00001", "First paper"),
        _fake_arxiv_result("2101.00002", "Second paper"),
    ]
    arxiv_iter2 = [
        _fake_arxiv_result("2102.00001", "Third paper"),
    ]

    arxiv_results_sequence = [iter(arxiv_iter1), iter(arxiv_iter2)]

    eval_iter1 = EvaluationResult(
        coverage_score=0.5,
        gaps=["Missing efficient attention."],
        refined_query="efficient attention long context",
        should_continue=True,
        reasoning="weak",
    )
    eval_iter2 = EvaluationResult(
        coverage_score=0.85,
        gaps=[],
        refined_query=None,
        should_continue=False,
        reasoning="good",
    )

    final_review_text = (
        "# Literature Review: transformer attention\n\n"
        "## Introduction\nIntro.\n\n## Methodologies Surveyed\nMethods.\n\n"
        "## Key Results and Comparisons\nResults.\n\n## Limitations and Open Problems\nLimits.\n\n"
        "## Synthesis\nSynthesis.\n\n## References\n- [paper](url) - Author (2024)\n"
    )

    extract_responses = [
        make_structured_response(_make_finding("2101.00001")),
        make_structured_response(_make_finding("2101.00002")),
        make_structured_response(_make_finding("2102.00001")),
    ]
    eval_responses = [
        make_structured_response(eval_iter1),
        make_structured_response(eval_iter2),
    ]
    write_responses = [make_text_response(final_review_text)]

    all_responses = []
    all_responses.extend(extract_responses[:2])
    all_responses.append(eval_responses[0])
    all_responses.append(extract_responses[2])
    all_responses.append(eval_responses[1])
    all_responses.extend(write_responses)

    response_iter = iter(all_responses)

    def _create_response(*args, **kwargs):
        return next(response_iter)

    with patch("src.tools.arxiv_client.arxiv.Client") as MockArxivClient, \
         patch("src.nodes.extract.genai.Client") as MockExtract, \
         patch("src.nodes.evaluate.genai.Client") as MockEval, \
         patch("src.nodes.write_review.genai.Client") as MockWrite:

        arxiv_client_instance = MagicMock()
        arxiv_client_instance.results.side_effect = arxiv_results_sequence
        MockArxivClient.return_value = arxiv_client_instance

        for mock in (MockExtract, MockEval, MockWrite):
            mock.return_value.models.generate_content.side_effect = _create_response

        agent = build_agent()
        state = initial_state(topic="transformer attention", max_papers=3, max_iterations=3)
        final_state = agent.invoke(state)

        assert final_state["iteration"] == 2
        assert len(final_state["papers"]) == 3
        assert len(final_state["findings"]) == 3
        assert len(final_state["evaluation_history"]) == 2
        assert "Literature Review" in final_state["final_review"]


def test_should_loop_caps_at_max_iterations():
    from src.agent import should_loop
    from src.state import EvaluationResult

    state = {
        "iteration": 3,
        "max_iterations": 3,
        "evaluation": EvaluationResult(
            coverage_score=0.4,
            gaps=["x"],
            refined_query="anything",
            should_continue=True,
            reasoning="r",
        ),
        "previous_queries": ["original"],
        "last_search_new_count": 5,
    }
    assert should_loop(state) == "finish"


def test_should_loop_finishes_when_query_repeats():
    from src.agent import should_loop
    from src.state import EvaluationResult

    state = {
        "iteration": 1,
        "max_iterations": 3,
        "evaluation": EvaluationResult(
            coverage_score=0.4, gaps=["x"],
            refined_query="same query",
            should_continue=True, reasoning="r",
        ),
        "previous_queries": ["original", "Same Query"],
        "last_search_new_count": 5,
    }
    assert should_loop(state) == "finish"


def test_should_loop_finishes_when_search_returned_zero_new():
    from src.agent import should_loop
    from src.state import EvaluationResult

    state = {
        "iteration": 1,
        "max_iterations": 3,
        "evaluation": EvaluationResult(
            coverage_score=0.4, gaps=["x"], refined_query="new",
            should_continue=True, reasoning="r",
        ),
        "previous_queries": ["original"],
        "last_search_new_count": 0,
    }
    assert should_loop(state) == "finish"


def test_should_loop_continues_in_normal_case():
    from src.agent import should_loop
    from src.state import EvaluationResult

    state = {
        "iteration": 1,
        "max_iterations": 3,
        "evaluation": EvaluationResult(
            coverage_score=0.4, gaps=["x"], refined_query="new query",
            should_continue=True, reasoning="r",
        ),
        "previous_queries": ["original"],
        "last_search_new_count": 5,
    }
    assert should_loop(state) == "continue"
