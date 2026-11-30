import pytest
import requests
from datetime import datetime
from unittest.mock import Mock
from pydantic import ValidationError

from clients.arxiv_client import (
    ArxivClient,
    ArxivResponseError,
    PaperNotFoundError,
    ArxivCooldownError
)

from clients.retry_policy import RetryPolicy

from models.paper import Paper

# ================================================================
# Mock Data
# ================================================================

SAMPLE_XML = b"""
<feed xmlns="http://www.w3.org/2005/Atom"
      xmlns:arxiv="http://arxiv.org/schemas/atom">

    <entry>
        <id>https://arxiv.org/abs/2501.12345v1</id>
        <title>Demo AI Agent Paper</title>
        <summary>
            This paper studies autonomous AI agents.
        </summary>

        <published>
            2025-01-20T00:00:00Z
        </published>

        <updated>
            2025-01-20T00:00:00Z
        </updated>

        <author>
            <name>Author A</name>
        </author>

        <author>
            <name>Author B</name>
        </author>

        <category term="cs.AI"/>

        <link
            title="pdf"
            href="https://arxiv.org/pdf/2501.12345v1"
        />
    </entry>

</feed>
"""

EMPTY_XML = b"""
<feed xmlns="http://www.w3.org/2005/Atom">
</feed>
"""

ERROR_XML = b"""
<feed xmlns="http://www.w3.org/2005/Atom">
    <entry>
        <id>https://arxiv.org/api/errors#example</id>
        <title>Error</title>
        <summary>Invalid search request</summary>
    </entry>
</feed>
"""

# ================================================================
# Tests
# ================================================================

@pytest.fixture
def mock_session():
    session = Mock(spec=requests.Session)
    response = Mock()
    response.status_code = 200
    response.content = SAMPLE_XML
    session.get.return_value = response

    return session

@pytest.fixture
def client(mock_session):
    return ArxivClient(
        session=mock_session,
        retry_policy=RetryPolicy(max_attempts=1)
    )

def test_search_papers(client):
    papers = client.search(
        query='all:"AI agents"',
        max_results=5
    )

    assert len(papers) == 1

    paper = papers[0]

    assert isinstance(paper, Paper)
    assert paper.id == "2501.12345v1"
    assert paper.source == "arxiv"
    assert paper.title == "Demo AI Agent Paper"
    assert paper.authors == ["Author A", "Author B"]
    assert paper.abstract == "This paper studies autonomous AI agents."
    assert paper.categories == ["cs.AI"]
    assert paper.doi is None
    assert paper.canonical_id == "2501.12345"
    assert paper.version == 1
    assert isinstance(paper.retrieved_at, datetime)
    assert paper.retrieved_at.tzinfo is not None

def test_search_request_parameters(
    client,
    mock_session
):
    client.search(
        query='ti:"machine translation"',
        max_results=10,
        start=5,
        sort_by="submittedDate"
    )

    mock_session.get.assert_called_once_with(
        ArxivClient.BASE_URL,
        params={
            "search_query": 'ti:"machine translation"',
            "start": 5,
            "max_results": 10,
            "sortBy": "submittedDate",
            "sortOrder": "descending"
        },
        timeout=(5, 30),
        allow_redirects=False
    )

def test_get_paper(client, mock_session):
    paper = client.get_paper("2501.12345v1")

    assert isinstance(paper, Paper)
    assert paper.id == "2501.12345v1"

    mock_session.get.assert_called_once_with(
        ArxivClient.BASE_URL,
        params={
            "id_list": "2501.12345v1",
            "max_results": 1
        },
        timeout=(5, 30),
        allow_redirects=False
    )

def test_get_paper_without_version(client):
    paper = client.get_paper("2501.12345")

    assert paper.id == "2501.12345v1"
    assert paper.canonical_id == "2501.12345"
    assert paper.version == 1

def test_get_paper_version_mismatch(client):
    with pytest.raises(ArxivResponseError):
        client.get_paper("2501.12345v2")

@pytest.mark.parametrize(
    "query",
    ["", " ", "   "]
)
def test_empty_query(
    client,
    mock_session,
    query
):
    with pytest.raises(ValueError):
        client.search(query)

    mock_session.get.assert_not_called()

@pytest.mark.parametrize(
    "max_results",
    [0, -1, 101]
)
def test_invalid_max_results(
    client,
    mock_session,
    max_results
):
    with pytest.raises(ValueError):
        client.search(
            query="AI agents",
            max_results=max_results
        )

    mock_session.get.assert_not_called()

def test_invalid_start(client, mock_session):
    with pytest.raises(ValueError):
        client.search(query="AI agents", start=-1)

    mock_session.get.assert_not_called()

@pytest.mark.parametrize(
    "paper_id",
    ["", "P001", "invalid-id"]
)
def test_invalid_paper_id(
    client,
    mock_session,
    paper_id
):
    with pytest.raises(ValueError):
        client.get_paper(paper_id)

    mock_session.get.assert_not_called()

def test_search_empty_result(
    client,
    mock_session
):
    mock_session.get.return_value.content = EMPTY_XML
    papers = client.search("nonexistent topic")

    assert papers == []

def test_paper_not_found(
    client,
    mock_session
):
    mock_session.get.return_value.content = EMPTY_XML
    with pytest.raises(PaperNotFoundError):
        client.get_paper("2501.12345")

def test_invalid_xml(
    client,
    mock_session
):
    mock_session.get.return_value.content = b"<invalid xml"
    with pytest.raises(ArxivResponseError):
        client.search("AI agents")

def test_unexpected_response_format(
    client,
    mock_session
):
    mock_session.get.return_value.content = b"<html>Unexpected response</html>"
    with pytest.raises(ArxivResponseError):
        client.search("AI agents")

def test_arxiv_error_entry(
    client,
    mock_session
):
    mock_session.get.return_value.content = ERROR_XML
    with pytest.raises(ArxivResponseError):
        client.search("AI agents")

def test_request_timeout(
    client,
    mock_session
):
    mock_session.get.side_effect = requests.Timeout("Request timed out")
    with pytest.raises(requests.Timeout):
        client.search("AI agents")

def test_connection_error(
    client,
    mock_session
):
    mock_session.get.side_effect = requests.ConnectionError("Connection failed")
    with pytest.raises(requests.ConnectionError):
        client.search("AI agents")

def test_http_error(
    client,
    mock_session
):
    mock_session.get.return_value.raise_for_status.side_effect = (
            requests.HTTPError("503 Service Unavailable")
        )
    with pytest.raises(requests.HTTPError):
        client.search("AI agents")

def test_request_spacing(
    client,
    mock_session,
    monkeypatch
):
    clock = Mock(side_effect=[100.0, 101.0, 103.0])
    sleep = Mock()
    monkeypatch.setattr("clients.arxiv_client.time.monotonic", clock)
    monkeypatch.setattr("clients.arxiv_client.time.sleep", sleep)
    client.search("AI agents")
    client.search("machine translation")
    sleep.assert_called_once_with(2.0)

    assert mock_session.get.call_count == 2

def test_external_session_ownership(mock_session):
    with ArxivClient(session=mock_session):
        pass

    mock_session.close.assert_not_called()

def test_owned_session_closed(monkeypatch):
    session = Mock(spec=requests.Session)

    monkeypatch.setattr(
        "clients.arxiv_client.requests.Session",
        lambda: session
    )

    with ArxivClient():
        pass

    session.close.assert_called_once()

def test_invalid_paper_metadata(
    client,
    mock_session
):
    mock_session.get.return_value.content = (
        SAMPLE_XML.replace(
            b"2025-01-20T00:00:00Z",
            b"invalid-date",
            1
        )
    )

    with pytest.raises(ArxivResponseError) as exc_info:
        client.search("AI agents")

    assert isinstance(exc_info.value.__cause__, ValidationError)

class FakeClock:
    def __init__(self):
        self.now = 100.0
        self.sleeps = []

    def monotonic(self):
        return self.now

    def sleep(self, seconds):
        self.sleeps.append(seconds)
        self.now += seconds

@pytest.fixture
def fake_clock(monkeypatch):
    clock = FakeClock()
    monkeypatch.setattr("clients.arxiv_client.time", clock)

    return clock


@pytest.fixture
def retry_client(
    mock_session,
    fake_clock,
    monkeypatch
):
    # Always return the upper bound so
    # retry delays are deterministic.
    monkeypatch.setattr(
        "clients.retry_policy.random.uniform",
        lambda lower, upper: upper
    )

    return ArxivClient(
        session=mock_session,
        retry_policy=RetryPolicy(
            max_attempts=3,
            base_delay=2.0,
            max_backoff=16.0,
            max_wait_seconds=30.0
        )
    )

def test_retry_recovers_from_timeout(
    retry_client,
    mock_session,
    fake_clock
):
    success_response = mock_session.get.return_value
    mock_session.get.side_effect = [
        requests.Timeout("Temporary timeout"),
        success_response
    ]
    papers = retry_client.search("AI agents")

    assert len(papers) == 1
    assert mock_session.get.call_count == 2
    assert fake_clock.sleeps == [5.0]

def test_retry_recovers_on_third_attempt(
    retry_client,
    mock_session,
    fake_clock
):
    success_response = mock_session.get.return_value
    mock_session.get.side_effect = [
        requests.Timeout("First failure"),
        requests.ConnectionError("Second failure"),
        success_response
    ]
    papers = retry_client.search("AI agents")

    assert len(papers) == 1
    assert mock_session.get.call_count == 3
    assert fake_clock.sleeps == [5.0, 7.0]

def test_retry_budget_exhausted(
    retry_client,
    mock_session,
    fake_clock
):
    mock_session.get.side_effect = requests.Timeout("Persistent timeout")
    with pytest.raises(requests.Timeout):
        retry_client.search("AI agents")

    assert mock_session.get.call_count == 3
    assert fake_clock.sleeps == [5.0, 7.0]

def make_http_response(
    status_code: int,
    retry_after: str | None = None
):
    response = requests.Response()
    response.status_code = status_code

    if retry_after is not None:
        response.headers["Retry-After"] = retry_after

    return response

def test_retry_recovers_from_http_503(
    retry_client,
    mock_session,
    fake_clock
):
    success_response = mock_session.get.return_value
    mock_session.get.side_effect = [
        make_http_response(503),
        success_response
    ]
    papers = retry_client.search("AI agents")

    assert len(papers) == 1
    assert mock_session.get.call_count == 2
    assert fake_clock.sleeps == [5.0]

@pytest.mark.parametrize(
    "status_code",
    [400, 401, 403, 404]
)
def test_no_retry_for_permanent_http_error(
    retry_client,
    mock_session,
    fake_clock,
    status_code
):
    mock_session.get.return_value = make_http_response(status_code)
    with pytest.raises(requests.HTTPError):
        retry_client.search("AI agents")

    assert mock_session.get.call_count == 1
    assert fake_clock.sleeps == []

def test_no_retry_for_ssl_error(
    retry_client,
    mock_session,
    fake_clock
):
    mock_session.get.side_effect = (
        requests.exceptions.SSLError(
            "Certificate verification failed"
        )
    )
    with pytest.raises(requests.exceptions.SSLError):
        retry_client.search("AI agents")

    assert mock_session.get.call_count == 1
    assert fake_clock.sleeps == []

def test_retry_respects_retry_after(
    retry_client,
    mock_session,
    fake_clock
):
    success_response = mock_session.get.return_value
    mock_session.get.side_effect = [
        make_http_response(429, retry_after="10"),
        success_response
    ]
    papers = retry_client.search("AI agents")

    assert len(papers) == 1
    assert mock_session.get.call_count == 2
    assert fake_clock.sleeps == [12.0]

def test_rate_limit_fallback_delay(
    retry_client,
    mock_session,
    fake_clock
):
    success_response = mock_session.get.return_value
    mock_session.get.side_effect = [
        make_http_response(429),
        success_response
    ]
    papers = retry_client.search("AI agents")

    assert len(papers) == 1
    assert fake_clock.sleeps == [8.0]

def test_retry_after_exceeds_wait_budget(
    retry_client,
    mock_session,
    fake_clock
):
    mock_session.get.return_value = (
        make_http_response(429, retry_after="120")
    )

    with pytest.raises(requests.HTTPError):
        retry_client.search("AI agents")

    assert mock_session.get.call_count == 1
    assert fake_clock.sleeps == []

def test_cooldown_is_preserved_across_calls(
    retry_client,
    mock_session,
    fake_clock
):
    success_response = mock_session.get.return_value
    mock_session.get.return_value = (
        make_http_response(429, retry_after="120")
    )

    with pytest.raises(requests.HTTPError):
        retry_client.search("AI agents")

    # A different query must still respect
    # the previous server cooldown.
    with pytest.raises(ArxivCooldownError):
        retry_client.search("machine translation")

    assert mock_session.get.call_count == 1
    assert fake_clock.sleeps == []

    # Simulate the cooldown expiring.
    fake_clock.now += 122.0
    mock_session.get.return_value = success_response
    papers = retry_client.search("machine translation")

    assert len(papers) == 1
    assert mock_session.get.call_count == 2

def test_invalid_xml_is_not_retried(
    retry_client,
    mock_session,
    fake_clock
):
    mock_session.get.return_value.content = b"<invalid xml"
    with pytest.raises(ArxivResponseError):
        retry_client.search("AI agents")

    assert mock_session.get.call_count == 1
    assert fake_clock.sleeps == []

