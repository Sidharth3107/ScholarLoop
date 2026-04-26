from __future__ import annotations

from unittest.mock import patch

from tests.conftest import make_structured_response


def _make_state(findings=None, iteration=0, max_iterations=3, previous_queries=None):
    return {
        "topic": "transformer attention",
        "findings": findings or [],
        "iteration": iteration,
        "max_iterations": max_iterations,
        "previous_queries": previous_queries or [],
    }


def test_evaluate_continues_when_gaps_found(sample_finding):
    from src.nodes.evaluate import evaluate_completeness
    from src.state import EvaluationResult

    state = _make_state(findings=[sample_finding], iteration=0)

    eval_result = EvaluationResult(
        coverage_score=0.6,
        gaps=["Missing efficient attention papers."],
        refined_query="efficient transformer attention linear complexity",
        should_continue=True,
        reasoning="Moderate coverage; efficient attention is a major gap.",
    )

    with patch("src.nodes.evaluate.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_structured_response(eval_result)
        result = evaluate_completeness(state)

        assert result["evaluation"].should_continue is True
        assert result["evaluation"].coverage_score == 0.6
        assert result["refined_query"] == "efficient transformer attention linear complexity"
        assert result["iteration"] == 1


def test_evaluate_finishes_when_coverage_high(sample_finding):
    from src.nodes.evaluate import evaluate_completeness
    from src.state import EvaluationResult

    state = _make_state(findings=[sample_finding], iteration=1)

    eval_result = EvaluationResult(
        coverage_score=0.9,
        gaps=[],
        refined_query=None,
        should_continue=False,
        reasoning="Comprehensive coverage achieved.",
    )

    with patch("src.nodes.evaluate.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_structured_response(eval_result)
        result = evaluate_completeness(state)

        assert result["evaluation"].should_continue is False
        assert result["evaluation"].coverage_score == 0.9
        assert result["refined_query"] is None
        assert result["iteration"] == 2


def test_evaluate_records_history_and_usage(sample_finding):
    from src.nodes.evaluate import evaluate_completeness
    from src.state import EvaluationResult

    state = _make_state(findings=[sample_finding])

    eval_result = EvaluationResult(
        coverage_score=0.5,
        gaps=["a", "b"],
        refined_query="x",
        should_continue=True,
        reasoning="weak",
    )

    with patch("src.nodes.evaluate.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_structured_response(
            eval_result, input_tokens=300, output_tokens=100,
        )
        result = evaluate_completeness(state)

        assert len(result["evaluation_history"]) == 1
        assert result["evaluation_history"][0].coverage_score == 0.5
        assert len(result["usage"]) == 1
        assert result["usage"][0]["node"] == "evaluate"


def test_evaluate_falls_back_safely_on_invalid_output(sample_finding):
    from src.nodes.evaluate import evaluate_completeness

    state = _make_state(findings=[sample_finding])

    with patch("src.nodes.evaluate.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_structured_response(None)
        result = evaluate_completeness(state)

        assert result["evaluation"].should_continue is False


def test_evaluate_accepts_dict_parsed_output(sample_finding):
    from src.nodes.evaluate import evaluate_completeness

    state = _make_state(findings=[sample_finding])

    parsed_dict = {
        "coverage_score": 0.7,
        "gaps": ["small gap"],
        "refined_query": "x",
        "should_continue": True,
        "reasoning": "ok",
    }

    with patch("src.nodes.evaluate.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_structured_response(parsed_dict)
        result = evaluate_completeness(state)
        assert result["evaluation"].coverage_score == 0.7
        assert result["evaluation"].should_continue is True
