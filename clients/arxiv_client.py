import re
import requests
import time
import logging 
from datetime import datetime, timezone
import xml.etree.ElementTree as ET
from pydantic import ValidationError
from models.paper import (
    Paper,
    ARXIV_ID_PATTERN
)
from clients.retry_policy import (
    RetryPolicy,
    get_http_status
)

logger = logging.getLogger(__name__)

class ArxivCooldownError(RuntimeError):
    pass

class ArxivResponseError(RuntimeError):
    pass

class PaperNotFoundError(RuntimeError):
    pass

class ArxivClient:
    BASE_URL = "https://export.arxiv.org/api/query"
    REQUEST_INTERVAL = 3.0
    RATE_LIMIT_FALLBACK_INTERVAL = 6.0
    NAMESPACES = {
        "atom": "http://www.w3.org/2005/Atom",
        "arxiv": "http://arxiv.org/schemas/atom",
        "opensearch": (
            "http://a9.com/-/spec/opensearch/1.1/"
        )
    }
    PAPER_ID_PATTERN = ARXIV_ID_PATTERN

    def __init__(
        self,
        timeout: tuple[float, float] = (5, 30),
        session: requests.Session | None = None,
        retry_policy: RetryPolicy | None = None
    ):
        self.timeout = timeout
        self.retry_policy = (
            retry_policy
            if retry_policy is not None
            else RetryPolicy()
        )
        self._owns_session = session is None
        self.session = (
            session if session is not None
            else requests.Session()
        )
        self._last_request_finished_at = None
        self._retry_not_before = None

    # ========================================================
    # Resource Management
    # ========================================================

    def close(self) -> None:
        if self._owns_session:
            self.session.close()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self.close()

    # ========================================================
    # Request Management
    # ========================================================

    def _wait_for_request_slot(self) -> None:
        if self._last_request_finished_at is None:
            return

        not_before = self._last_request_finished_at + self.REQUEST_INTERVAL

        if self._retry_not_before is not None:
            not_before = max(not_before, self._retry_not_before)

        remaining = not_before - time.monotonic()

        if remaining <= 0:
            return

        if remaining > self.retry_policy.max_wait_seconds:
            raise ArxivCooldownError(
                f"arXiv cooldown requires another {remaining:.1f} seconds"
            )

        time.sleep(remaining)

    def _request_once(
        self,
        params: dict
    ) -> bytes:
        try:
            response = self.session.get(
                self.BASE_URL,
                params=params,
                timeout=self.timeout,
                allow_redirects=False
            )

            response.raise_for_status()

            if response.status_code != 200:
                raise ArxivResponseError(
                    f"Unexpected HTTP status: {response.status_code}"
                )

            return response.content
        
        finally:
            self._last_request_finished_at = time.monotonic()

    def _request(self, params: dict) -> bytes:
        policy = self.retry_policy

        for attempt in range(1, policy.max_attempts + 1):
            # Every HTTP attempt must respect request spacing and provider cooldown.
            self._wait_for_request_slot()

            try:
                return self._request_once(params)

            except requests.RequestException as e:
                if not policy.is_retryable(e):
                    raise

                status_code = get_http_status(e)
                retry_after = policy.retry_after(e) or 0.0
                minimum_delay = max(self.REQUEST_INTERVAL, retry_after)

                if status_code == 429:
                    minimum_delay = max(minimum_delay, self.RATE_LIMIT_FALLBACK_INTERVAL)

                jittered_backoff = policy.backoff(attempt)
                delay = minimum_delay + jittered_backoff

                # Preserve cooldown even if the retry budget is exhausted
                self._retry_not_before = self._last_request_finished_at + delay

                if attempt >= policy.max_attempts:
                    logger.warning(
                        "arXiv retry exhausted: attempt=%d/%d error=%s",
                        attempt,
                        policy.max_attempts,
                        type(e).__name__
                    )

                    raise

                if delay > policy.max_wait_seconds:
                    logger.warning(
                        "arXiv retry skipped: required_wait=%.2fs max_wait=%.2fs",
                        delay,
                        policy.max_wait_seconds
                    )

                    raise

                logger.warning(
                    "arxiv retry scheduled: attempt=%d/%d error=%s status=%s delay=%.2fs",
                    attempt,
                    policy.max_attempts,
                    type(e).__name__,
                    status_code,
                    delay
                )

        raise RuntimeError("Unexpected retry loop termination")

    # ========================================================
    # Helper Methods
    # ========================================================

    @staticmethod
    def _normalize_text(text: str) -> str:
        return " ".join(text.split())

    @classmethod
    def _is_valid_paper_id(cls, paper_id: str) -> bool:
        return bool(
            cls.PAPER_ID_PATTERN.fullmatch(paper_id)
        )

    @staticmethod
    def _matches_paper_id(
        requested_id: str,
        returned_id: str
    ) -> bool:
        # A versioned request must match exactly
        if re.search(r"v\d+$", requested_id):
            return requested_id == returned_id

        # An unversioned request may return the latest available version.
        base_id = re.sub(r"v\d+$", "", returned_id)

        return requested_id == base_id

    # ========================================================
    # Response Parsing
    # ========================================================

    def _parse_papers(
        self, 
        xml_content: bytes
    ) -> list[Paper]:
        try:
            root = ET.fromstring(xml_content)
        except ET.ParseError as e:
            raise ArxivResponseError(
                "Invalid XML response from arXiv"
            ) from e

        expected_root = f"{{{self.NAMESPACES['atom']}}}feed"

        if root.tag != expected_root:
            raise ArxivResponseError("Expected an Atom feed")

        papers = []

        retrieved_at = datetime.now(timezone.utc)

        for entry in root.findall("atom:entry", namespaces=self.NAMESPACES):
            entry_id = entry.findtext("atom:id", default="", namespaces=self.NAMESPACES).strip()
            title = entry.findtext("atom:title", default="", namespaces=self.NAMESPACES)
            abstract = entry.findtext("atom:summary", default="", namespaces=self.NAMESPACES)

            # arXiv may return an error entry in an Atom feed.
            if "/api/errors" in entry_id:
                raise ArxivResponseError(f"arXiv API error: {abstract}")

            if "/abs/" not in entry_id:
                raise ArxivResponseError("Invalid paper URL")

            paper_id = entry_id.split("/abs/", 1)[1]

            if not self._is_valid_paper_id(paper_id):
                raise ArxivResponseError("Invalid returned paper ID")

            if not title.strip():
                raise ArxivResponseError("Paper title is missing")

            authors = [
                self._normalize_text(author.text or "")
                for author in entry.findall("atom:author/atom:name", namespaces=self.NAMESPACES)
                if (author.text or "").strip()
            ]
            published = entry.findtext("atom:published", default="", namespaces=self.NAMESPACES)
            updated = entry.findtext("atom:updated", default="", namespaces=self.NAMESPACES)
            categories = [
                category.attrib["term"]
                for category in entry.findall("atom:category", namespaces=self.NAMESPACES)
                if "term" in category.attrib
            ]
            pdf_url = next(
                (
                    link.get("href")
                    for link in entry.findall("atom:link", namespaces=self.NAMESPACES)
                    if link.get("title") == "pdf"
                ),
                None
            )
            doi = entry.findtext("arxiv:doi", default=None, namespaces=self.NAMESPACES)

            try:
                paper = Paper(
                    id=paper_id,
                    source="arxiv",
                    title=title,
                    authors=authors,
                    abstract=abstract,
                    published=published,
                    updated=updated,
                    categories=categories,
                    url=entry_id,
                    pdf_url=pdf_url,
                    doi=doi,
                    retrieved_at=retrieved_at
                )

            except ValidationError as e:
                raise ArxivResponseError(
                    f"Invalid metadata for paper '{paper_id}'"
                ) from e

            papers.append(paper)

        return papers

    # ========================================================
    # Public API
    # ========================================================

    def search(
        self,
        query: str,
        max_results: int = 5,
        start: int = 0,
        sort_by: str = "relevance",
        sort_order: str = "descending"
    ) -> list[Paper]:
        if not query.strip():
            raise ValueError("Query must not be empty")

        if not 1 <= max_results <= 100:
            raise ValueError("max_results must be between 1 and 100")

        if start < 0:
            raise ValueError("start must not be negative")

        if sort_by not in {"relevance", "lastUpdatedDate", "submittedDate"}:
            raise ValueError("Invalid sort_by")

        if sort_order not in {"ascending", "descending"}:
            raise ValueError("Invalid sort_order")

        params = {
            "search_query": query.strip(),
            "start": start,
            "max_results": max_results,
            "sortBy": sort_by,
            "sortOrder": sort_order
        }

        xml_content = self._request(params)
        return self._parse_papers(xml_content)

    def get_paper(self, paper_id: str) -> Paper:
        paper_id = paper_id.strip()

        if not self._is_valid_paper_id(paper_id):
            raise ValueError("Invalid arXiv paper ID")

        params = {
            "id_list": paper_id,
            "max_results": 1
        }

        xml_content = self._request(params)
        papers = self._parse_papers(xml_content)

        if not papers:
            raise PaperNotFoundError(f"Paper '{paper_id}' not found")

        if len(papers) != 1:
            raise ArxivResponseError("Expected exactly one paper")

        paper = papers[0]

        if not self._matches_paper_id(paper_id, paper.id):
            raise ArxivResponseError(
                "Returned paper ID does not match requested ID"
            )

        return paper