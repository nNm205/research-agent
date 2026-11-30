import json
import pytest
import requests
from unittest.mock import Mock

from clients.arxiv_client import (
    ArxivClient,
    ArxivResponseError,
    PaperNotFoundError,
    ArxivCooldownError
)
from models.paper import Paper
from arxiv_tools import (
    ArxivTools,
    build_arxiv_tool_registry
)

@pytest.fixture
def paper():
    return Paper(
        id="2501.12345v2",
        source="arxiv",
        title="Demo AI Agent Paper",
        authors=["Author A", "Author B"],
        abstract="This paper studies AI agents.",
        categories=["cs.AI"],
        published="2025-01-20T00:00:00Z",
        updated="2025-02-10T00:00:00Z",
        url="https://arxiv.org/abs/2501.12345v2",
        pdf_url="https://arxiv.org/pdf/2501.12345v2",
        doi=None,
        retrieved_at="2026-11-30T12:00:00Z"
    )

@pytest.fixture
def mock_client(paper):
    client = Mock(spec=ArxivClient)
    client.search.return_value = [paper]
    client.get_paper.return_value = paper

    return client

@pytest.fixture
def tools(mock_client):
    return ArxivTools(mock_client)

@pytest.fixture
def registry(mock_client):
    return build_arxiv_tool_registry(mock_client)

def test_search_arxiv_papers(tools, mock_client):
    result = tools.search_arxiv_papers(
        query='all:"AI agents"',
        max_results=3
    )

    assert result["returned_count"] == 1

    paper = result["papers"][0]

    assert paper["id"] == "2501.12345v2"
    assert paper["canonical_id"] == "2501.12345"
    assert paper["version"] == 2
    assert paper["source"] == "arxiv"
    assert paper["title"] == "Demo AI Agent Paper"
    assert paper["authors"] == ["Author A", "Author B"]
    assert paper["url"] == "https://arxiv.org/abs/2501.12345v2"

    mock_client.search.assert_called_once_with(
        query='all:"AI agents"',
        max_results=3
    )

def test_search_output_projection(tools):
    result = tools.search_arxiv_papers(
        query="AI agents",
        max_results=3
    )

    paper = result["papers"][0]

    assert "abstract" not in paper
    assert "pdf_url" not in paper
    assert "doi" not in paper
    assert "categories" not in paper
    assert "id" in paper
    assert "url" in paper
    assert "retrieved_at" in paper
    assert "arxiv_first_submitted_at" in paper

def test_get_arxiv_paper(tools, mock_client):
    result = tools.get_arxiv_paper(
        paper_id="2501.12345v2"
    )

    assert result["id"] == "2501.12345v2"
    assert result["abstract"] == "This paper studies AI agents."
    assert result["canonical_id"] == "2501.12345"
    assert result["version"] == 2
    assert result["versioned_id"] == "2501.12345v2"
    assert result["source_key"] == "arxiv:2501.12345"
    assert "arxiv_first_submitted_at" in result
    assert "arxiv_version_updated_at" in result
    assert "published" not in result
    assert "updated" not in result

    mock_client.get_paper.assert_called_once_with(
        paper_id="2501.12345v2"
    )

def test_tool_outputs_are_json_serializable(tools):
    search_result = tools.search_arxiv_papers(
        query="AI agents",
        max_results=3
    )

    detail_result = tools.get_arxiv_paper(
        paper_id="2501.12345v2"
    )

    search_json = json.dumps(search_result)
    detail_json = json.dumps(detail_result)

    assert isinstance(search_json, str)
    assert isinstance(detail_json, str)

def test_search_empty_result(tools, mock_client):
    mock_client.search.return_value = []
    result = tools.search_arxiv_papers(
        query="nonexistent topic",
        max_results=3
    )

    assert result["returned_count"] == 0
    assert result["papers"] == []

def test_arxiv_tool_definitions(registry):
    definitions = registry.get_definitions()
    names = {
        definition["name"]
        for definition in definitions
    }

    assert names == {
        "search_arxiv_papers",
        "get_arxiv_paper"
    }

def test_execute_search_tool(registry):
    result = registry.execute(
        "search_arxiv_papers",
        json.dumps({
            "query": 'all:"AI agents"',
            "max_results": 3
        })
    )

    assert result["success"] is True
    assert result["data"]["returned_count"] == 1
    assert result["data"]["papers"][0]["id"] == "2501.12345v2"

def test_execute_detail_tool(registry):
    result = registry.execute(
        "get_arxiv_paper",
        '{"paper_id":"2501.12345v2"}'
    )

    assert result["success"] is True
    assert result["data"]["abstract"] == "This paper studies AI agents."

@pytest.mark.parametrize(
    "max_results",
    [0, -1, 6, "3"]
)
def test_invalid_max_results(
    registry,
    mock_client,
    max_results
):
    result = registry.execute(
        "search_arxiv_papers",
        json.dumps({
            "query": "AI agents",
            "max_results": max_results
        })
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"

    mock_client.search.assert_not_called()


def test_empty_query(registry, mock_client):
    result = registry.execute(
        "search_arxiv_papers",
        '{"query":"","max_results":3}'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"

    mock_client.search.assert_not_called()

@pytest.mark.parametrize(
    "exception,error_type",
    [
        (
            requests.Timeout("Request timed out"),
            "timeout"
        ),
        (
            requests.ConnectionError("Connection failed"),
            "connection_error"
        ),
        (
            ArxivResponseError("Invalid XML"),
            "invalid_response"
        )
    ]
)
def test_search_error_observation(
    registry,
    mock_client,
    exception,
    error_type
):
    mock_client.search.side_effect = exception

    result = registry.execute(
        "search_arxiv_papers",
        '{"query":"AI agents","max_results":3}'
    )

    assert result["success"] is False
    assert result["error_type"] == error_type

def test_paper_not_found_observation(
    registry,
    mock_client
):
    mock_client.get_paper.side_effect = (
        PaperNotFoundError("Paper not found")
    )

    result = registry.execute(
        "get_arxiv_paper",
        '{"paper_id":"2501.12345"}'
    )

    assert result["success"] is False
    assert result["error_type"] == "paper_not_found"

@pytest.mark.parametrize(
    "status_code,error_type",
    [
        (429, "rate_limit"),
        (503, "http_error")
    ]
)
def test_http_error_observation(
    registry,
    mock_client,
    status_code,
    error_type
):
    response = requests.Response()
    response.status_code = status_code

    mock_client.search.side_effect = (
        requests.HTTPError(
            f"HTTP {status_code}",
            response=response
        )
    )

    result = registry.execute(
        "search_arxiv_papers",
        '{"query":"AI agents","max_results":3}'
    )

    assert result["success"] is False
    assert result["error_type"] == error_type

def test_invalid_paper_id_observation(
    registry,
    mock_client
):
    mock_client.get_paper.side_effect = (
        ValueError("Invalid arXiv paper ID")
    )
    result = registry.execute(
        "get_arxiv_paper",
        '{"paper_id":"P001"}'
    )

    assert result["success"] is False
    assert result["error_type"] == "tool_error"

def test_provider_cooldown_observation(
    registry,
    mock_client
):
    mock_client.search.side_effect = ArxivCooldownError("Cooldown is active")
    result = registry.execute(
        "search_arxiv_papers",
        '{"query":"AI agents","max_results":3}'
    )

    assert result["success"] is False
    assert result["error_type"] == "provider_cooldown"
    mock_client.search.assert_called_once()

