import pytest

from tools import search_papers, get_paper_details

def test_search_papers():
    results = search_papers("ai agent")
    ids = {paper["id"] for paper in results}

    assert ids == {"P002", "P003"}


def test_search_plural_query():
    results = search_papers("AI agents")
    ids = {paper["id"] for paper in results}

    assert ids == {"P002", "P003"}


def test_search_no_results():
    assert search_papers("quantum computing") == []


def test_get_paper_details():
    paper = get_paper_details("P002")

    assert paper["id"] == "P002"
    assert paper["authors"] == ["Author C"]
    assert "abstract" in paper


def test_normalize_paper_id():
    paper = get_paper_details("  p002  ")

    assert paper["id"] == "P002"


def test_paper_not_found():
    with pytest.raises(ValueError):
        get_paper_details("P999")
