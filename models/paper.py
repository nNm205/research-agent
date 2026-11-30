import re

from datetime import datetime, timezone
from typing import Annotated, Literal
from pydantic import (
    BaseModel,
    ConfigDict,
    StringConstraints,
    AwareDatetime,
    HttpUrl,
    field_validator,
    model_validator
)

ARXIV_ID_PATTERN = re.compile(
    r"(?:\d{4}\.\d{4,5}|"
    r"[a-zA-Z][a-zA-Z0-9.-]*/\d{7})"
    r"(?:v[1-9]\d*)?"
)

NonEmptyText = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1
    )
]

class Paper(BaseModel):
    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
        validate_assignment=True
    )

    # Identity
    id: NonEmptyText
    source: Literal["arxiv"]

    # Bibliographic Metadata
    title: NonEmptyText
    authors: list[NonEmptyText]
    categories: list[NonEmptyText]
    abstract: str | None = None
    doi: str | None = None

    # Temporal Metadata
    published: AwareDatetime
    updated: AwareDatetime

    # Source Provenance
    url: HttpUrl
    pdf_url: HttpUrl | None = None
    retrieved_at: AwareDatetime

    # =========================================================
    # Field Validation
    # =========================================================

    @field_validator("id")
    @classmethod
    def validate_paper_id(cls, value: str) -> str:
        if not ARXIV_ID_PATTERN.fullmatch(value):
            raise ValueError("Invalid arXiv paper ID")

        return value

    @field_validator("title", mode="before")
    @classmethod
    def normalize_title(cls, value):
        if isinstance(value, str):
            return " ".join(value.split())
        
        return value 

    @field_validator("abstract", "doi", mode="before")
    @classmethod
    def normalize_optional_text(cls, value):
        if isinstance(value, str):
            normalized = " ".join(value.split())
            return normalized or None

        return value

    @field_validator("pdf_url", mode="before")
    @classmethod
    def normalize_optional_url(cls, value):
        if isinstance(value, str):
            return value.strip() or None

        return value

    @field_validator("published", "updated", "retrieved_at", mode="before")
    @classmethod
    def parse_datetime(cls, value):
        if isinstance(value, datetime):
            return value

        if isinstance(value, str):
            return datetime.fromisoformat(value.strip())

        raise ValueError(
            "Expected an ISO datetime string or datetime object"
        )

    @field_validator("published", "updated", "retrieved_at")
    @classmethod
    def normalize_datetime(cls, value: datetime) -> datetime:
        return value.astimezone(timezone.utc)

    # =========================================================
    # Cross-field Validation
    # =========================================================

    @model_validator(mode="after")
    def validate_metadata(self):
        if self.updated < self.published:
            raise ValueError(
                "updated must not be earlier than published"
            )

        if self.url.host not in {"arxiv.org", "www.arxiv.org", "export.arxiv.org"}:
            raise ValueError("Expected an arXiv source URL")

        expected_path = f"/abs/{self.id}"

        if self.url.path != expected_path:
            raise ValueError("Source URL does not match paper ID")

        return self

    # =========================================================
    # Derived Attributes
    # =========================================================

    @property
    def canonical_id(self) -> str:
        return re.sub(r"v\d+$", "", self.id)

    @property
    def version(self) -> int | None:
        match = re.search(r"v(\d+)$", self.id)

        if match is None:
            return None

        return int(match.group(1))

    @property
    def versioned_id(self) -> str | None:
        if self.version is None:
            return None

        return self.id

    @property
    def source_key(self) -> str:
        return f"{self.source}:{self.canonical_id}"

if __name__ == "__main__":
    paper = Paper(
        id="2501.12345v2",
        source="arxiv",
        title="  Demo AI Agent Paper  ",
        authors=["Author A", "Author B"],
        categories=["cs.AI"],
        abstract="This paper studies AI agents.",
        published="2025-01-20T00:00:00Z",
        updated="2025-02-10T07:00:00+07:00",
        url="https://arxiv.org/abs/2501.12345v2",
        pdf_url="https://arxiv.org/pdf/2501.12345v2",
        doi=None,
        retrieved_at="2026-11-29T09:30:00Z"
    )

    print(type(paper))

    print(paper.id)
    print(paper.canonical_id)
    print(paper.version)
    print(paper.versioned_id)
    print(paper.source_key)
    print(paper.title)
    print(paper.updated)

    data = paper.model_dump()
    print(type(data))
    print(type(data["published"]))
    print(type(data["url"]))

    data = paper.model_dump(mode="json")
    print(type(data))
    print(type(data["published"]))
    print(type(data["url"]))

    json_text = paper.model_dump_json(indent=2)
    print(type(json_text))