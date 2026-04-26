from __future__ import annotations

from unittest.mock import patch

from tests.conftest import make_structured_response


def test_extract_happy_path(sample_paper):
    from src.nodes.extract import extract_findings
    from src.state import Finding

    state = {
        "topic": "transformer attention",
        "papers": [sample_paper],
        "findings": [],
        "iteration": 0,
    }

    valid_finding = Finding(
        arxiv_id=sample_paper.arxiv_id,
        problem="Transformers have many variants.",
        method="Comprehensive survey.",
        key_results=["Six main categories identified.", "50+ variants cataloged."],
        limitations=["No empirical comparison."],
        relevance_to_topic="Directly relevant survey.",
    )

    fake_response = make_structured_response(valid_finding)

    with patch("src.nodes.extract.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = fake_response

        result = extract_findings(state)

        assert "findings" in result
        assert len(result["findings"]) == 1
        finding = result["findings"][0]
        assert finding.arxiv_id == sample_paper.arxiv_id
        assert finding.problem == "Transformers have many variants."
        assert finding.key_results == ["Six main categories identified.", "50+ variants cataloged."]


def test_extract_skips_papers_already_extracted(sample_paper, sample_finding):
    from src.nodes.extract import extract_findings

    state = {
        "topic": "transformer attention",
        "papers": [sample_paper],
        "findings": [sample_finding],
        "iteration": 1,
    }

    with patch("src.nodes.extract.genai.Client") as MockClient:
        result = extract_findings(state)
        MockClient.return_value.models.generate_content.assert_not_called()
        assert result["findings"] == []


def test_extract_retries_on_malformed_then_skips(sample_paper):
    from src.nodes.extract import extract_findings

    state = {
        "topic": "transformer attention",
        "papers": [sample_paper],
        "findings": [],
        "iteration": 0,
    }

    bad_response = make_structured_response(None)

    with patch("src.nodes.extract.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = bad_response

        result = extract_findings(state)

        assert MockClient.return_value.models.generate_content.call_count == 2
        assert result["findings"] == []
        assert any("skipped" in line for line in result["log"])


def test_extract_records_usage(sample_paper):
    from src.nodes.extract import extract_findings
    from src.state import Finding

    state = {
        "topic": "x",
        "papers": [sample_paper],
        "findings": [],
        "iteration": 0,
    }

    valid_finding = Finding(
        arxiv_id=sample_paper.arxiv_id,
        problem="p",
        method="m",
        key_results=["r"],
        limitations=[],
        relevance_to_topic="rel",
    )

    fake_response = make_structured_response(valid_finding, input_tokens=500, output_tokens=200)

    with patch("src.nodes.extract.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = fake_response
        result = extract_findings(state)

        assert len(result["usage"]) == 1
        assert result["usage"][0]["input_tokens"] == 500
        assert result["usage"][0]["output_tokens"] == 200
        assert result["usage"][0]["node"] == "extract"


def test_extract_accepts_dict_parsed_output(sample_paper):
    from src.nodes.extract import extract_findings

    state = {
        "topic": "x",
        "papers": [sample_paper],
        "findings": [],
        "iteration": 0,
    }

    parsed_dict = {
        "arxiv_id": sample_paper.arxiv_id,
        "problem": "p",
        "method": "m",
        "key_results": ["r1", "r2"],
        "limitations": ["l"],
        "relevance_to_topic": "rel",
    }

    with patch("src.nodes.extract.genai.Client") as MockClient:
        MockClient.return_value.models.generate_content.return_value = make_structured_response(parsed_dict)
        result = extract_findings(state)
        assert len(result["findings"]) == 1
        assert result["findings"][0].arxiv_id == sample_paper.arxiv_id
