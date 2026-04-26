from __future__ import annotations

from unittest.mock import patch

from tests.conftest import make_text_response


def test_write_review_produces_markdown_structure(sample_paper, sample_finding):
    from src.nodes.write_review import write_review

    state = {
        "topic": "transformer attention",
        "papers": [sample_paper],
        "findings": [sample_finding],
    }

    sample_review = (
        "# Literature Review: transformer attention\n\n"
        "## Introduction\n\nThis review covers transformer attention.\n\n"
        "## Methodologies Surveyed\n\nMethods are diverse.\n\n"
        "## Key Results and Comparisons\n\nResults vary.\n\n"
        "## Limitations and Open Problems\n\nBenchmarks are missing.\n\n"
        "## Synthesis\n\nThe field is moving fast.\n\n"
        "## References\n\n- [A Survey of Transformers](https://arxiv.org/pdf/2106.04554) - Tianyang Lin (2021)\n"
    )

    with patch("src.nodes.write_review.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_text_response(sample_review)
        result = write_review(state)

        review = result["final_review"]
        assert "# Literature Review:" in review
        assert "## Introduction" in review
        assert "## Methodologies Surveyed" in review
        assert "## Key Results and Comparisons" in review
        assert "## Limitations and Open Problems" in review
        assert "## Synthesis" in review
        assert "## References" in review


def test_write_review_handles_empty_findings():
    from src.nodes.write_review import write_review

    state = {"topic": "x", "papers": [], "findings": []}

    with patch("src.nodes.write_review.genai.Client") as MockClient:
        result = write_review(state)
        MockClient.return_value.models.generate_content.assert_not_called()

        assert "Literature Review" in result["final_review"]
        assert "No findings" in result["final_review"]


def test_write_review_records_usage(sample_paper, sample_finding):
    from src.nodes.write_review import write_review

    state = {
        "topic": "x",
        "papers": [sample_paper],
        "findings": [sample_finding],
    }

    with patch("src.nodes.write_review.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_text_response(
            "# Literature Review: x\n## Synthesis\n\nFoo.\n",
            input_tokens=2000, output_tokens=1500,
        )
        result = write_review(state)
        assert len(result["usage"]) == 1
        assert result["usage"][0]["node"] == "write_review"
        assert result["usage"][0]["input_tokens"] == 2000
        assert result["usage"][0]["output_tokens"] == 1500
