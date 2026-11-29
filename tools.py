PAPERS = [
    {
        "id": "P001",
        "title": "Demo Paper A: Retrieval for Machine Translation",
        "topic": "machine translation",
        "year": 2025
    },
    {
        "id": "P002",
        "title": "Demo Paper B: Planning in AI Agents",
        "topic": "ai agent",
        "year": 2025
    },
    {
        "id": "P003",
        "title": "Demo Paper C: Agentic RAG",
        "topic": "ai agent",
        "year": 2026
    }
]


def search_papers(query: str) -> list[dict]:
    query = query.strip().lower()

    if not query:
        raise ValueError("Query must not be empty")

    return [
        paper
        for paper in PAPERS
        if query in paper["title"].lower()
        or query in paper["topic"].lower()
    ]

TOOL_DEFINITIONS = [
    {
        "type": "function",
        "name": "search_papers",
        "description": (
            "Search the local demo paper database "
            "by research topic or title keyword."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Research topic or title keyword."
                }
            },
            "required": ["query"],
            "additionalProperties": False
        },
        "strict": True
    }
]