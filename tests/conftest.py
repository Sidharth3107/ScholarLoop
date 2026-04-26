from __future__ import annotations

import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

os.environ.setdefault("GOOGLE_API_KEY", "AIza-test-key-not-real")

from src.llm_retry import configure_rate_limit
configure_rate_limit(max_calls=10_000)


def make_structured_response(parsed_obj, input_tokens: int = 100, output_tokens: int = 50, cached: int = 0):
    return SimpleNamespace(
        parsed=parsed_obj,
        text=None,
        usage_metadata=SimpleNamespace(
            prompt_token_count=input_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=cached,
        ),
    )


def make_text_response(text: str, input_tokens: int = 200, output_tokens: int = 1000, cached: int = 0):
    return SimpleNamespace(
        parsed=None,
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=input_tokens,
            candidates_token_count=output_tokens,
            cached_content_token_count=cached,
        ),
    )


@pytest.fixture
def sample_paper():
    from src.state import Paper
    return Paper(
        arxiv_id="2106.04554",
        title="A Survey of Transformers",
        authors=["Tianyang Lin", "Yuxin Wang"],
        abstract=(
            "Transformers have achieved great success in many artificial intelligence fields. "
            "We provide a comprehensive survey of various Transformer variants."
        ),
        published="2021-06-08",
        pdf_url="https://arxiv.org/pdf/2106.04554",
    )


@pytest.fixture
def sample_finding():
    from src.state import Finding
    return Finding(
        arxiv_id="2106.04554",
        problem="Transformers have many variants and there is no systematic survey of them.",
        method="Comprehensive survey grouping transformer variants by architectural modification.",
        key_results=["Identifies six main categories of transformer variants.", "Catalogs over 50 variants."],
        limitations=["(inferred) Survey is descriptive; no comparative empirical evaluation."],
        relevance_to_topic="Directly relevant: a foundational survey of the topic.",
    )


@pytest.fixture
def sample_evaluation():
    from src.state import EvaluationResult
    return EvaluationResult(
        coverage_score=0.6,
        gaps=["No efficient attention papers represented."],
        refined_query="efficient transformer attention linear complexity",
        should_continue=True,
        reasoning="Coverage is moderate; efficient attention is a major gap.",
    )
