from pydantic import BaseModel, ConfigDict, Field

class ToolArguments(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        strict=True,
        str_strip_whitespace=True
    )

class SearchPapersInput(ToolArguments):
    query: str = Field(
        description="Research topic or title keyword."
    )

class GetPaperDetailsInput(ToolArguments):
    paper_id: str = Field(
        description="Unique paper ID, for example P001 or P002"
    )

class ListPapersByYearInput(ToolArguments):
    year: int = Field(
        description="Publication year, for example 2025."
    )

class SearchArxivPapersInput(ToolArguments):
    query: str = Field(
        min_length=1,
        description=(
            "A valid arXiv search expression. "
            'Example: all:"AI agents" '
            'or ti:"machine translation" AND cat:cs.CL.'
        )
    )

    max_results: int = Field(
        ge=1,
        le=5,
        description=(
            "Number of papers to retrieve, "
            "between 1 and 5."
        )
    )

class GetArxivPaperInput(ToolArguments):
    paper_id: str = Field(
        min_length=1,
        description=(
            "An arXiv paper ID obtained from search results "
            "or provided by the user. "
            "Examples: 2210.03629 or 2210.03629v2."
        )
    )