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