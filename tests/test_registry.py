from tools import build_tool_registry

def test_get_tool_definitions():
    registry = build_tool_registry()
    definitions = registry.get_definitions()
    names = {
        definition["name"]
        for definition in definitions
    }

    assert names == {
        "search_papers",
        "get_paper_details",
        "list_papers_by_year"
    }


def test_execute_valid_tool():
    registry = build_tool_registry()
    result = registry.execute(
        "get_paper_details",
        '{"paper_id": "P002"}'
    )

    assert result["success"] is True
    assert result["data"]["id"] == "P002"


def test_invalid_argument_type():
    registry = build_tool_registry()
    result = registry.execute(
        "get_paper_details",
        '{"paper_id": 123}'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"


def test_missing_argument():
    registry = build_tool_registry()
    result = registry.execute(
        "get_paper_details",
        '{}'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"


def test_extra_argument():
    registry = build_tool_registry()
    result = registry.execute(
        "get_paper_details",
        '{"paper_id": "P002", "extra": true}'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"


def test_invalid_json():
    registry = build_tool_registry()
    result = registry.execute(
        "get_paper_details",
        '{"paper_id":'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"


def test_unknown_tool():
    registry = build_tool_registry()
    result = registry.execute(
        "unknown_tool",
        '{}'
    )

    assert result["success"] is False


def test_tool_execution_error():
    registry = build_tool_registry()
    result = registry.execute(
        "get_paper_details",
        '{"paper_id": "P999"}'
    )

    assert result["success"] is False
    assert result["error_type"] == "tool_error"

def test_execute_list_papers_by_year():
    registry = build_tool_registry()
    result = registry.execute(
        "list_papers_by_year",
        '{"year": 2025}'
    )

    assert result["success"] is True

    ids = {
        paper["id"]
        for paper in result["data"]
    }

    assert ids == {"P001", "P002"}


def test_list_papers_invalid_year_type():
    registry = build_tool_registry()
    result = registry.execute(
        "list_papers_by_year",
        '{"year": "2025"}'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"


def test_list_papers_missing_year():
    registry = build_tool_registry()
    result = registry.execute(
        "list_papers_by_year",
        '{}'
    )

    assert result["success"] is False
    assert result["error_type"] == "validation_error"


def test_list_papers_by_year_empty_result():
    registry = build_tool_registry()
    result = registry.execute(
        "list_papers_by_year",
        '{"year": 1900}'
    )

    assert result["success"] is True
    assert result["data"] == []