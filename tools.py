import re

from schemas import SearchPapersInput, GetPaperDetailsInput
from tool_registry import Tool, ToolRegistry

PAPERS = [
    {
        "id": "P001",
        "title": "Demo Paper A: Retrieval for Machine Translation",
        "topic": "machine translation",
        "year": 2025,
        "authors": ["Author A", "Author B"],
        "abstract": (
            "This paper explores retrieval-augmented "
            "approaches for machine translation."
        )
    },
    {
        "id": "P002",
        "title": "Demo Paper B: Planning in AI Agents",
        "topic": "ai agent",
        "year": 2025,
        "authors": ["Author C"],
        "abstract": (
            "This paper investigates planning strategies "
            "for autonomous AI agents."
        )
    },
    {
        "id": "P003",
        "title": "Demo Paper C: Agentic RAG",
        "topic": "ai agent",
        "year": 2026,
        "authors": ["Author D", "Author E"],
        "abstract": (
            "This paper studies the integration of AI agents "
            "with retrieval-augmented generation systems."
        )
    }
]

def normalize_text(text: str) -> str:
    text = text.strip().lower()
    text = re.sub(r"\bagents\b", "agent", text)

    return " ".join(text.split())

def search_papers(query: str) -> list[dict]:
    query = normalize_text(query)

    if not query:
        raise ValueError("Query must not be empty")

    return [
        {
            "id": paper["id"],
            "title": paper["title"],
            "year": paper["year"]
        }
        for paper in PAPERS
        if query in paper["title"].lower()
        or query in paper["topic"].lower()
    ]

def get_paper_details(paper_id: str) -> dict:
    paper_id = paper_id.strip().upper()

    if not paper_id:
        raise ValueError("Paper ID must not be empty")

    for paper in PAPERS:
        if paper["id"] == paper_id:
            return paper

    raise ValueError(f"Paper with ID '{paper_id}' not found")

def build_tool_registry() -> ToolRegistry:
    registry = ToolRegistry()

    registry.register(
        Tool(
            name="search_papers",
            description=(
                "Search the demo paper database by topic "
                "or title keyword. Returns paper IDs, "
                "titles and publication years. "
                "Use this tool when paper IDs are unknown."
            ),
            input_schema=SearchPapersInput,
            handler=search_papers
        )
    )

    registry.register(
        Tool(
            name="get_paper_details",
            description=(
                "Retrieve detailed information about a paper "
                "by its ID, including authors and abstract. "
                "Use this tool when the paper ID is known."
            ),
            input_schema=GetPaperDetailsInput,
            handler=get_paper_details
        )
    )

    return registry

if __name__ == "__main__":
    registry = build_tool_registry()

    import json

    print("=================== TEST 1 ====================")
    print(json.dumps(registry.get_definitions(), indent=2))

    print("=================== TEST 2 ====================")
    print(registry.execute("search_papers", '{"query": "AI agents"}'))

    print("=================== TEST 3 ====================")
    print(registry.execute("get_paper_details", '{"paper_id": "P002"}'))

    print("=================== TEST 4 ====================")
    print(registry.execute("get_paper_details", '{"paper_id": 123}'))

    print("=================== TEST 5 ====================")
    print(registry.execute("get_paper_details", '{"paper_id": "P002", "extra": true}'))

    print("=================== TEST 6 ====================")
    print(registry.execute("unknown_tool", '{}'))

    print("=================== TEST 7 ====================")
    print(registry.execute("get_paper_details", '{"paper_id":'))