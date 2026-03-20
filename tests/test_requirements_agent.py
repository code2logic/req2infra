"""
Tests for the Requirements Agent.

The Gemini API call is mocked at the _get_llm_client boundary so tests run
without a live API key. The mock response is drawn from the actual content of
the two input documents to keep assertions meaningful.
"""

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from agents.requirements_agent import (
    DataSource,
    RequirementsOutput,
    SLA,
    extract_text,
    parse_requirements,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

BRD_PATH = Path("inputs/req2infra_business_requirements.docx")
TRANSCRIPT_PATH = Path("inputs/req2infra_teams_transcript.docx")

# ---------------------------------------------------------------------------
# Realistic mock LLM response
# Based on actual content from the BRD and transcript documents.
# ---------------------------------------------------------------------------

MOCK_RESPONSE = {
    "project_name": "Canadian Sales & Promotions Data Platform",
    "business_objective": (
        "Build a centralised, governed data platform on Databricks using Medallion "
        "Architecture to integrate sales and promotional data from multiple retail "
        "channels and third-party providers, enabling automated financial reporting "
        "and promotional effectiveness analysis."
    ),
    "data_sources": [
        {
            "source_id": "SRC_001",
            "source_name": "Sobeys / Empire Group",
            "provider_type": "Grocery Chain",
            "frequency": "Daily",
            "pii_present": True,
        },
        {
            "source_id": "SRC_002",
            "source_name": "Loblaw Companies Ltd",
            "provider_type": "Grocery Chain",
            "frequency": "Daily",
            "pii_present": True,
        },
        {
            "source_id": "SRC_003",
            "source_name": "Metro Inc.",
            "provider_type": "Grocery Chain",
            "frequency": "Daily",
            "pii_present": False,
        },
        {
            "source_id": "SRC_004",
            "source_name": "LCBO / SAQ",
            "provider_type": "Board (Liquor)",
            "frequency": "Weekly",
            "pii_present": False,
        },
        {
            "source_id": "SRC_005",
            "source_name": "Nielsen IQ Canada",
            "provider_type": "Third-Party Provider",
            "frequency": "Weekly",
            "pii_present": False,
        },
        {
            "source_id": "SRC_006",
            "source_name": "Numerator",
            "provider_type": "Third-Party Provider",
            "frequency": "Monthly",
            "pii_present": False,
        },
        {
            "source_id": "SRC_007",
            "source_name": "Internal Promotions System",
            "provider_type": "Internal",
            "frequency": "Real-time / Event",
            "pii_present": False,
        },
        {
            "source_id": "SRC_008",
            "source_name": "SAP (Trade Spend)",
            "provider_type": "Internal ERP",
            "frequency": "Daily",
            "pii_present": False,
        },
    ],
    "entities": [
        "Transaction",
        "Store",
        "Product",
        "Promotion",
        "Province",
        "LoyaltyCard",
        "TradeSpend",
    ],
    "slas": [
        {"layer": "Bronze", "deadline_et": "06:00 ET"},
        {"layer": "Silver", "deadline_et": "07:00 ET"},
        {"layer": "Gold", "deadline_et": "08:00 ET"},
    ],
    "pii_columns": ["loyalty_card_id", "loyalty_card_id_hashed"],
    "open_questions": [
        "Sobeys date format — YYYY-MM-DD or DD/MM/YYYY? Varies by sample file.",
        "Numerator delivery method — SFTP or API endpoint?",
        "SAP extract scope — full reload daily or delta?",
        "Walmart Canada data sharing agreement timeline (Phase 2 boundary).",
    ],
    "province_scope": "All 13 Canadian provinces and territories",
}

MOCK_RESPONSE_JSON = json.dumps(MOCK_RESPONSE)


# ---------------------------------------------------------------------------
# Helper: build a mock LLM callable that captures its prompt argument
# ---------------------------------------------------------------------------


def _make_mock_llm(response_json: str = MOCK_RESPONSE_JSON):
    """Return (mock_callable, captured_prompts_list) for inspection in tests."""
    captured: list[str] = []

    def _llm(prompt: str) -> str:
        captured.append(prompt)
        return response_json

    return _llm, captured


# ---------------------------------------------------------------------------
# extract_text — deterministic, no mock needed
# ---------------------------------------------------------------------------


def test_extract_text_returns_nonempty_string_from_brd():
    text = extract_text(BRD_PATH)
    assert isinstance(text, str)
    assert len(text) > 100


def test_extract_text_returns_nonempty_string_from_transcript():
    text = extract_text(TRANSCRIPT_PATH)
    assert isinstance(text, str)
    assert len(text) > 100


def test_extract_text_contains_expected_brd_content():
    text = extract_text(BRD_PATH)
    assert "Medallion" in text
    assert "Databricks" in text


def test_extract_text_contains_expected_transcript_content():
    text = extract_text(TRANSCRIPT_PATH)
    assert "Bronze" in text
    assert "Silver" in text


def test_extract_text_file_not_found():
    with pytest.raises(FileNotFoundError):
        extract_text("inputs/does_not_exist.docx")


# ---------------------------------------------------------------------------
# parse_requirements — LLM call is mocked
# ---------------------------------------------------------------------------


@pytest.fixture()
def requirements_result():
    """Run parse_requirements once with the mock LLM; reuse across tests."""
    mock_llm, _ = _make_mock_llm()
    with patch("agents.requirements_agent._get_llm_client", return_value=mock_llm):
        return parse_requirements(BRD_PATH, TRANSCRIPT_PATH)


def test_llm_called_with_nonempty_text():
    """The prompt sent to the LLM must contain actual document content."""
    mock_llm, captured = _make_mock_llm()
    with patch("agents.requirements_agent._get_llm_client", return_value=mock_llm):
        parse_requirements(BRD_PATH, TRANSCRIPT_PATH)

    assert len(captured) == 1, "LLM should be called exactly once"
    prompt = captured[0]
    assert len(prompt) > 500, "Prompt must contain substantial document text"
    assert "BUSINESS REQUIREMENTS DOCUMENT" in prompt
    assert "MEETING TRANSCRIPT" in prompt


def test_llm_called_exactly_once():
    mock_llm, captured = _make_mock_llm()
    with patch("agents.requirements_agent._get_llm_client", return_value=mock_llm):
        parse_requirements(BRD_PATH, TRANSCRIPT_PATH)
    assert len(captured) == 1


# ---------------------------------------------------------------------------
# Return type
# ---------------------------------------------------------------------------


def test_returns_requirements_output_instance(requirements_result):
    assert isinstance(requirements_result, RequirementsOutput)


# ---------------------------------------------------------------------------
# Required fields — presence and type
# ---------------------------------------------------------------------------


def test_project_name_is_nonempty_string(requirements_result):
    assert isinstance(requirements_result.project_name, str)
    assert len(requirements_result.project_name) > 0


def test_business_objective_is_nonempty_string(requirements_result):
    assert isinstance(requirements_result.business_objective, str)
    assert len(requirements_result.business_objective) > 0


def test_data_sources_is_nonempty_list(requirements_result):
    assert isinstance(requirements_result.data_sources, list)
    assert len(requirements_result.data_sources) > 0


def test_entities_is_nonempty_list(requirements_result):
    assert isinstance(requirements_result.entities, list)
    assert len(requirements_result.entities) > 0


def test_slas_is_nonempty_list(requirements_result):
    assert isinstance(requirements_result.slas, list)
    assert len(requirements_result.slas) > 0


def test_pii_columns_is_list(requirements_result):
    assert isinstance(requirements_result.pii_columns, list)


def test_open_questions_is_list(requirements_result):
    assert isinstance(requirements_result.open_questions, list)


def test_province_scope_is_nonempty_string(requirements_result):
    assert isinstance(requirements_result.province_scope, str)
    assert len(requirements_result.province_scope) > 0


# ---------------------------------------------------------------------------
# DataSource model correctness
# ---------------------------------------------------------------------------


def test_data_sources_are_datasource_instances(requirements_result):
    for ds in requirements_result.data_sources:
        assert isinstance(ds, DataSource)


def test_data_source_pii_present_is_bool(requirements_result):
    for ds in requirements_result.data_sources:
        assert isinstance(ds.pii_present, bool), (
            f"pii_present is not bool on {ds.source_id}: {ds.pii_present!r}"
        )


def test_sobeys_source_has_pii(requirements_result):
    """SRC_001 (Sobeys) contains loyalty card data — pii_present must be True."""
    src = next(
        (ds for ds in requirements_result.data_sources if ds.source_id == "SRC_001"),
        None,
    )
    assert src is not None, "SRC_001 (Sobeys) not found in data_sources"
    assert src.pii_present is True


def test_all_data_sources_have_required_fields(requirements_result):
    for ds in requirements_result.data_sources:
        assert ds.source_id, f"source_id missing on {ds}"
        assert ds.source_name, f"source_name missing on {ds}"
        assert ds.provider_type, f"provider_type missing on {ds}"
        assert ds.frequency, f"frequency missing on {ds}"


# ---------------------------------------------------------------------------
# SLA model correctness
# ---------------------------------------------------------------------------


def test_slas_are_sla_instances(requirements_result):
    for sla in requirements_result.slas:
        assert isinstance(sla, SLA)


def test_sla_layers_include_bronze_silver_gold(requirements_result):
    layers = {sla.layer for sla in requirements_result.slas}
    for expected in ("Bronze", "Silver", "Gold"):
        assert expected in layers, f"SLA layer '{expected}' not found"


def test_sla_deadline_et_nonempty(requirements_result):
    for sla in requirements_result.slas:
        assert sla.deadline_et, f"deadline_et missing on SLA layer {sla.layer!r}"


# ---------------------------------------------------------------------------
# PII columns
# ---------------------------------------------------------------------------


def test_pii_columns_contains_loyalty_card(requirements_result):
    """loyalty_card_id must be flagged — it was explicitly called out in both documents."""
    assert any(
        "loyalty" in col.lower() for col in requirements_result.pii_columns
    ), f"No loyalty column in pii_columns: {requirements_result.pii_columns}"


# ---------------------------------------------------------------------------
# Markdown fence stripping
# ---------------------------------------------------------------------------


def test_markdown_fenced_response_is_parsed_correctly():
    """Models sometimes wrap JSON in ```json fences despite instructions — must handle it."""
    fenced = f"```json\n{MOCK_RESPONSE_JSON}\n```"
    mock_llm, _ = _make_mock_llm(response_json=fenced)
    with patch("agents.requirements_agent._get_llm_client", return_value=mock_llm):
        result = parse_requirements(BRD_PATH, TRANSCRIPT_PATH)
    assert isinstance(result, RequirementsOutput)
    assert result.project_name == MOCK_RESPONSE["project_name"]


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_invalid_json_raises_value_error():
    def _bad_llm(prompt: str) -> str:
        return "This is not JSON at all."

    with patch("agents.requirements_agent._get_llm_client", return_value=_bad_llm):
        with pytest.raises(ValueError, match="non-JSON"):
            parse_requirements(BRD_PATH, TRANSCRIPT_PATH)


def test_missing_brd_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_requirements("inputs/missing.docx", TRANSCRIPT_PATH)


def test_missing_transcript_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_requirements(BRD_PATH, "inputs/missing.docx")
