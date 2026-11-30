import requests
from typing import Callable, TypeVar, Any

from clients.arxiv_client import (
    ArxivClient,
    ArxivResponseError,
    PaperNotFoundError,
    ArxivCooldownError
)
from models.paper import Paper
from schemas import (
    SearchArxivPapersInput,
    GetArxivPaperInput
)
from tool_registry import (
    Tool,
    ToolRegistry,
    ToolExecutionError
)

T = TypeVar("T")

class ArxivTools:
    def __init__(self, client: ArxivClient):
        self.client = client

    # =================================================
    # External API Error Translation
    # =================================================

    @staticmethod
    def _call_arxiv(
        operation: Callable[..., T],
        **kwargs: Any
    ) -> T:
        try:
            return operation(**kwargs)

        except ArxivCooldownError as e:
            raise ToolExecutionError(
                error_type="provider_cooldown",
                message=(
                    "The arXiv API is temporarily in cooldown. "
                    "Do not repeat arXiv requests immediately."
                )
            )

        except PaperNotFoundError as e:
            raise ToolExecutionError(
                error_type="paper_not_found",
                message="The requested arXiv paper was not found"
            ) from e

        except requests.Timeout as e:
            raise ToolExecutionError(
                error_type="timeout",
                message="The arXiv API request time out."
            ) from e

        except requests.ConnectionError as e:
            raise ToolExecutionError(
                error_type="connection_error",
                message="Could not connect to the arXiv API."
            ) from e

        except requests.HTTPError as e:
            status_code = (
                e.response.status_code
                if e.response is not None
                else None
            )

            if status_code == 429:
                raise ToolExecutionError(
                    error_type="rate_limit",
                    message=(
                        "arXiv API rate limit reached. "
                        "Do not immediately repeat the request."
                    )
                ) from e

            raise ToolExecutionError(
                error_type="http_error",
                message=(
                    f"arXiv API returned HTTP {status_code}."
                    if status_code is not None
                    else "arXiv API request failed."
                )
            ) from e

        except requests.RequestException as e:
            raise ToolExecutionError(
                error_type="request_error",
                message="An arXiv API request failed."
            ) from e

        except ArxivResponseError as e:
            raise ToolExecutionError(
                error_type="invalid_response",
                message=(
                    "The arXiv API returned invalid "
                    "or unexpected data."
                )
            ) from e

    # =================================================
    # Tool Output Projection
    # =================================================

    @staticmethod
    def _to_summary(paper: Paper) -> dict:
        return {
            "id": paper.id,
            "canonical_id": paper.canonical_id,
            "version": paper.version,
            "source": paper.source,
            "title": paper.title,
            "authors": paper.authors,
            "arxiv_first_submitted_at": paper.published.isoformat(),
            "url": str(paper.url),
            "retrieved_at": paper.retrieved_at.isoformat()
        }

    @staticmethod
    def _to_details(paper: Paper) -> dict:
        data = paper.model_dump(mode="json")

        data["canonical_id"] = paper.canonical_id
        data["version"] = paper.version
        data["versioned_id"] = paper.versioned_id
        data["source_key"] = paper.source_key
        data["arxiv_first_submitted_at"] = data.pop("published")
        data["arxiv_version_updated_at"] = data.pop("updated")

        return data

    # =================================================
    # Real-world Tools
    # =================================================

    def search_arxiv_papers(
        self,
        query: str,
        max_results: int
    ) -> dict:
        papers = self._call_arxiv(
            self.client.search,
            query=query,
            max_results=max_results
        )

        return {
            "query": query,
            "returned_count": len(papers),
            "papers": [
                self._to_summary(paper)
                for paper in papers
            ]
        }

    def get_arxiv_paper(
        self,
        paper_id: str
    ) -> dict:
        paper = self._call_arxiv(
            self.client.get_paper,
            paper_id=paper_id
        )

        return self._to_details(paper)

# =====================================================
# Registry Factory
# =====================================================

def build_arxiv_tool_registry(
    client: ArxivClient
) -> ToolRegistry:
    registry = ToolRegistry()
    tools = ArxivTools(client)

    registry.register(
        Tool(
            name="search_arxiv_papers",
            description=(
                "Search real academic preprints in arXiv "
                "using an arXiv search expression. "
                "Returns paper IDs, titles, authors, "
                "first arXiv submission dates and source URLs. "
                "Does not return abstracts or full text. "
                "Use this tool when relevant paper IDs "
                "are unknown. "
                "Use get_arxiv_paper only when abstracts "
                "or additional metadata are needed. "
                "The result is a limited set of matches, "
                "not an exhaustive literature search."
            ),
            input_schema=SearchArxivPapersInput,
            handler=tools.search_arxiv_papers
        )
    )

    registry.register(
        Tool(
            name="get_arxiv_paper",
            description=(
                "Retrieve detailed metadata and abstract "
                "for a specific arXiv paper. "
                "Use a paper ID returned by "
                "search_arxiv_papers or supplied by the user. "
                "Preserve the version suffix when available. "
                "Returns source provenance and links. "
                "Does not read or download the paper's full text. "
                "Do not use this tool if the search result "
                "already contains sufficient information."
            ),
            input_schema=GetArxivPaperInput,
            handler=tools.get_arxiv_paper
        )
    )

    return registry