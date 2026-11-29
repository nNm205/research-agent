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

def search_papers(query: str) -> list[dict]:
    query = query.strip().lower()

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


TOOL_DEFINITIONS = [
    {
        "type": "function",
        "name": "search_papers",
        "description": (
            "Search the local demo paper database by "
            "research topic or title keyword. "
            "Returns paper IDs, titles, and publication years. "
            "Use this tool when the paper ID is unknown."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "Research topic or title keyword."
                    )
                }
            },
            "required": ["query"],
            "additionalProperties": False
        },
        "strict": True
    },
    {
        "type": "function",
        "name": "get_paper_details",
        "description": (
            "Retrieve detailed information about a specific paper, "
            "including its authors, abstract, topic, and year. "
            "Use this tool when a valid paper ID is known."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "paper_id": {
                    "type": "string",
                    "description": (
                        "The unique identifier of the paper, "
                        "for example P001 or P002."
                    )
                }
            },
            "required": ["paper_id"],
            "additionalProperties": False
        },
        "strict": True
    }
]