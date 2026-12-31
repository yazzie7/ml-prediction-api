"""Keep ``docs/API.md`` in step with the code it documents.

The reference is hand-written so it can explain units and caveats that a
generated schema cannot, but hand-written docs drift. These tests check the
facts a client relies on most: which endpoints exist, which fields
``/predict`` takes with which limits, and which fields ``/model`` returns.
Prose and the other examples are left to review.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest
from fastapi.routing import APIRoute

from ml_api.api import create_app
from ml_api.schemas import (
    MAX_BATCH_SIZE,
    BatchPredictionResponse,
    HouseFeatures,
    ModelInfoResponse,
    PredictionResponse,
)

API_DOC = Path(__file__).resolve().parent.parent / "docs" / "API.md"

#: A field-table row: "| `Name` | meaning | allowed values |".
FIELD_ROW = re.compile(r"^\| `(?P<name>\w+)` \|.*\| (?P<allowed>[^|]+?) \|$")


def format_number(value: float) -> str:
    """Render ``32.0`` as ``32`` and keep real decimals, as the docs do."""
    return f"{value:g}"


def describe_constraints(field_schema: dict) -> str:
    """Turn a field's JSON-schema limits into the docs' "Allowed values" text.

    Examples: ``exclusiveMinimum: 0`` -> ``> 0``; ``minimum: 0`` -> ``≥ 0``;
    ``minimum: 32, maximum: 42`` -> ``32 to 42``.
    """
    low, high = field_schema.get("minimum"), field_schema.get("maximum")
    if low is not None and high is not None:
        return f"{format_number(low)} to {format_number(high)}"
    if "exclusiveMinimum" in field_schema:
        return f"> {format_number(field_schema['exclusiveMinimum'])}"
    if low is not None:
        return f"≥ {format_number(low)}"
    raise ValueError(f"No rendering for constraints in {field_schema}")


def documented_fields(text: str) -> dict[str, str]:
    """Return ``{field name: allowed values}`` from the docs' field table."""
    fields = {}
    for line in text.splitlines():
        match = FIELD_ROW.match(line.strip())
        if match:
            fields[match["name"]] = match["allowed"].strip()
    return fields


@pytest.fixture(scope="module")
def doc_text() -> str:
    return API_DOC.read_text(encoding="utf-8")


def test_describe_constraints_renders_each_kind_of_limit():
    assert describe_constraints({"exclusiveMinimum": 0}) == "> 0"
    assert describe_constraints({"minimum": 0}) == "≥ 0"
    assert describe_constraints({"minimum": -125.0, "maximum": -114.0}) == (
        "-125 to -114"
    )
    with pytest.raises(ValueError):
        describe_constraints({"type": "number"})


def test_documented_fields_reads_only_field_rows():
    text = "| Field | Meaning | Allowed values |\n| `MedInc` | Income | > 0 |\n"

    assert documented_fields(text) == {"MedInc": "> 0"}


def test_every_field_is_documented_with_its_real_limits(doc_text):
    properties = HouseFeatures.model_json_schema()["properties"]
    expected = {
        name: describe_constraints(schema) for name, schema in properties.items()
    }

    # Comparing whole dicts catches missing, extra and wrong rows at once.
    assert documented_fields(doc_text) == expected


def test_every_endpoint_has_a_section(doc_text):
    # Only our own routes: FastAPI's /docs and /openapi.json are not APIRoutes.
    routes = [route for route in create_app().routes if isinstance(route, APIRoute)]
    assert routes, "expected the app to define endpoints"

    for route in routes:
        for method in route.methods:
            heading = f"## `{method} {route.path}`"
            assert heading in doc_text, f"docs/API.md has no section {heading!r}"


def test_batch_size_limit_matches_the_code(doc_text):
    section = doc_text.split("## `POST /predict/batch`", 1)[1].split("\n## ", 1)[0]

    assert f"between 1 and {MAX_BATCH_SIZE} objects" in section


def test_model_example_matches_the_response_schema(doc_text):
    section = doc_text.split("## `GET /model`", 1)[1].split("\n## ", 1)[0]
    example = json.loads(section.split("```json\n", 1)[1].split("```", 1)[0])

    # A round trip through the schema drops unknown keys, fills in missing
    # optional ones and rejects wrong types, so equality rules out all three.
    assert ModelInfoResponse(**example).model_dump() == example


@pytest.mark.parametrize(
    ("heading", "schema"),
    [
        ("## `POST /predict`", PredictionResponse),
        ("## `POST /predict/batch`", BatchPredictionResponse),
    ],
)
def test_prediction_examples_match_the_response_schema(doc_text, heading, schema):
    section = doc_text.split(heading + "\n", 1)[1].split("\n## ", 1)[0]
    # The first JSON block after "**200 OK**" is the success example.
    success = section.split("**200 OK**", 1)[1]
    example = json.loads(success.split("```json\n", 1)[1].split("```", 1)[0])

    assert schema(**example).model_dump() == example
