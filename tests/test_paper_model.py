import json
from datetime import datetime, timezone
import pytest
from pydantic import ValidationError
from models.paper import Paper

@pytest.fixture
def paper_data():
    return {
        "id": "2501.12345v2",
        "source": "arxiv",
        "title": "  Demo AI Agent Paper  ",
        "authors": ["Author A", "Author B"],
        "categories": ["cs.AI"],
        "abstract": "This paper studies AI agents.",
        "published": "2025-01-20T00:00:00Z",
        "updated": "2025-02-10T07:00:00+07:00",
        "url": "https://arxiv.org/abs/2501.12345v2",
        "pdf_url": "https://arxiv.org/pdf/2501.12345v2",
        "doi": None,
        "retrieved_at": "2026-11-29T09:30:00Z"
    }

# =========================================================
# Valid Paper Model
# =========================================================

def test_valid_paper(paper_data):
    paper = Paper.model_validate(paper_data)

    assert paper.id == "2501.12345v2"
    assert paper.source == "arxiv"
    assert paper.title == "Demo AI Agent Paper"
    assert isinstance(paper.published, datetime)

# =========================================================
# Identity
# =========================================================

def test_canonical_id_and_version(paper_data):
    paper = Paper.model_validate(paper_data)

    assert paper.canonical_id == "2501.12345"
    assert paper.version == 2
    assert paper.versioned_id == "2501.12345v2"
    assert paper.source_key == "arxiv:2501.12345"

def test_unversioned_id(paper_data):
    paper_data["id"] = "2501.12345"
    paper_data["url"] = "https://arxiv.org/abs/2501.12345"
    paper = Paper.model_validate(paper_data)

    assert paper.canonical_id == "2501.12345"
    assert paper.version is None
    assert paper.versioned_id is None

def test_legacy_arxiv_id(paper_data):
    paper_data["id"] = "hep-ex/0307015v2"
    paper_data["url"] = "https://arxiv.org/abs/hep-ex/0307015v2"
    paper = Paper.model_validate(paper_data)

    assert paper.canonical_id == "hep-ex/0307015"
    assert paper.version == 2

# =========================================================
# Normalization
# =========================================================

def test_text_normalization(paper_data):
    paper_data["title"] = "  Demo   AI Agent\n Paper "
    paper_data["abstract"] = "This paper\n studies   AI agents."
    paper = Paper.model_validate(paper_data)

    assert paper.title == "Demo AI Agent Paper"
    assert paper.abstract == "This paper studies AI agents."

def test_datetime_normalization(paper_data):
    paper = Paper.model_validate(paper_data)

    assert paper.updated == datetime(
        2025, 2, 10,
        0, 0, 0,
        tzinfo=timezone.utc
    )

def test_missing_optional_fields(paper_data):
    paper_data.pop("doi")
    paper_data.pop("abstract")
    paper_data.pop("pdf_url")
    paper = Paper.model_validate(paper_data)

    assert paper.doi is None
    assert paper.abstract is None
    assert paper.pdf_url is None

def test_empty_optional_fields(paper_data):
    paper_data["abstract"] = "   "
    paper_data["doi"] = ""
    paper_data["pdf_url"] = ""
    paper = Paper.model_validate(paper_data)

    assert paper.abstract is None
    assert paper.doi is None
    assert paper.pdf_url is None

# =========================================================
# Field Validation
# =========================================================

@pytest.mark.parametrize(
    "paper_id",
    ["", "P001", "invalid-id", "2501.12345v0"]
)
def test_invalid_paper_id(paper_data, paper_id):
    paper_data["id"] = paper_id
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_empty_title(paper_data):
    paper_data["title"] = "   "
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_invalid_source(paper_data):
    paper_data["source"] = "unknown"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_invalid_url(paper_data):
    paper_data["url"] = "not-a-url"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_invalid_datetime(paper_data):
    paper_data["published"] = "not-a-date"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)


def test_naive_datetime_rejected(paper_data):
    paper_data["published"] = "2025-01-20T00:00:00"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_missing_required_field(paper_data):
    paper_data.pop("title")
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_extra_field_rejected(paper_data):
    paper_data["unknown_field"] = "unknown"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

# =========================================================
# Cross-field Validation
# =========================================================

def test_invalid_date_order(paper_data):
    paper_data["updated"] = "2024-01-01T00:00:00Z"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_paper_id_url_mismatch(paper_data):
    paper_data["url"] = "https://arxiv.org/abs/2502.99999v1"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

def test_invalid_source_domain(paper_data):
    paper_data["url"] = "https://example.com/abs/2501.12345v2"
    with pytest.raises(ValidationError):
        Paper.model_validate(paper_data)

# =========================================================
# Serialization
# =========================================================

def test_json_serialization(paper_data):
    paper = Paper.model_validate(paper_data)
    data = paper.model_dump(mode="json")

    assert isinstance(data["published"], str)
    assert isinstance(data["retrieved_at"], str)
    assert isinstance(data["url"], str)

    serialized = json.dumps(data)
    restored = Paper.model_validate(json.loads(serialized))

    assert restored == paper
