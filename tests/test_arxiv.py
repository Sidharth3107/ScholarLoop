from __future__ import annotations

from datetime import datetime
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest


def _fake_arxiv_result(arxiv_id: str, title: str = "Test Title"):
    return SimpleNamespace(
        entry_id=f"http://arxiv.org/abs/{arxiv_id}v1",
        title=f"  {title}  \n\nwith   weird whitespace ",
        authors=[SimpleNamespace(name="Alice"), SimpleNamespace(name="Bob")],
        summary="An abstract\nwith\n\nnewlines  and   spaces.",
        published=datetime(2024, 1, 15),
        pdf_url=f"https://arxiv.org/pdf/{arxiv_id}",
    )


def test_mocked_search_returns_papers():
    from src.tools.arxiv_client import search_arxiv

    with patch("src.tools.arxiv_client.arxiv.Client") as MockClient:
        MockClient.return_value.results.return_value = iter([
            _fake_arxiv_result("2101.00001", "Paper One"),
            _fake_arxiv_result("2101.00002", "Paper Two"),
        ])

        results = search_arxiv("transformer attention", max_results=2)

        assert len(results) == 2
        assert results[0].arxiv_id == "2101.00001"
        assert results[0].title == "Paper One with weird whitespace"
        assert results[0].abstract == "An abstract with newlines and spaces."
        assert results[0].authors == ["Alice", "Bob"]


def test_mocked_search_dedups_by_arxiv_id():
    from src.tools.arxiv_client import search_arxiv

    with patch("src.tools.arxiv_client.arxiv.Client") as MockClient:
        MockClient.return_value.results.return_value = iter([
            _fake_arxiv_result("2101.00001", "Paper One"),
            _fake_arxiv_result("2101.00001", "Paper One Duplicate"),
            _fake_arxiv_result("2101.00002", "Paper Two"),
        ])

        results = search_arxiv("query", max_results=5)

        assert len(results) == 2
        assert {p.arxiv_id for p in results} == {"2101.00001", "2101.00002"}


def test_mocked_search_empty_query_returns_empty():
    from src.tools.arxiv_client import search_arxiv
    assert search_arxiv("") == []
    assert search_arxiv("   ") == []


def test_mocked_search_respects_max_results():
    from src.tools.arxiv_client import search_arxiv

    with patch("src.tools.arxiv_client.arxiv.Client") as MockClient:
        MockClient.return_value.results.return_value = iter([
            _fake_arxiv_result(f"2101.0000{i}", f"Paper {i}") for i in range(1, 6)
        ])

        results = search_arxiv("query", max_results=3)
        assert len(results) == 3


@pytest.mark.integration
def test_live_search_returns_results():
    from src.tools.arxiv_client import search_arxiv
    results = search_arxiv("transformer attention mechanisms", max_results=2)
    assert len(results) >= 1
    assert results[0].arxiv_id
    assert results[0].abstract
