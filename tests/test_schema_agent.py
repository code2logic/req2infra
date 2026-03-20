"""
Tests for the Schema Agent — deterministic Bronze and Silver mappings parsing.

All tests are pure unit/integration tests against the real Excel file.
No mocks, no LLM calls.
"""

from pathlib import Path

import pytest

from agents.schema_agent import (
    BronzeColumnMapping,
    SchemaOutput,
    SilverColumnMapping,
    parse_bronze_mappings,
    parse_schema,
    parse_silver_mappings,
)

EXCEL_FILE = Path("inputs/req2infra_source_target_mapping_template.xlsx")

BRONZE_REQUIRED_FIELDS = {
    "mapping_id",
    "source_id",
    "source_table",
    "source_column",
    "source_data_type",
    "target_table",
    "target_column",
    "target_data_type",
}


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def bronze_rows() -> list[BronzeColumnMapping]:
    return parse_bronze_mappings(EXCEL_FILE)


@pytest.fixture(scope="module")
def schema_output() -> SchemaOutput:
    return parse_schema(EXCEL_FILE)


# ---------------------------------------------------------------------------
# Row count
# ---------------------------------------------------------------------------


def test_bronze_returns_at_least_20_rows(bronze_rows):
    """Sub-header row and blank rows must be excluded; at least 20 data rows expected."""
    assert len(bronze_rows) >= 20, (
        f"Expected >= 20 Bronze rows, got {len(bronze_rows)}. "
        "Check that the sub-header row is being filtered correctly."
    )


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------


def test_bronze_required_fields_not_null(bronze_rows):
    """Every required field must be a non-empty string on every row."""
    for row in bronze_rows:
        row_dict = row.model_dump()
        for field in BRONZE_REQUIRED_FIELDS:
            value = row_dict[field]
            assert value is not None and value != "", (
                f"Required field '{field}' is empty on row {row_dict.get('mapping_id')}"
            )


# ---------------------------------------------------------------------------
# Mapping ID format
# ---------------------------------------------------------------------------


def test_bronze_mapping_ids_match_pattern(bronze_rows):
    """All mapping IDs must follow the BRZ-NNN pattern."""
    import re

    pattern = re.compile(r"^BRZ-\d+$")
    for row in bronze_rows:
        assert pattern.match(row.mapping_id), (
            f"Unexpected mapping_id format: '{row.mapping_id}'"
        )


def test_bronze_mapping_ids_are_unique(bronze_rows):
    ids = [r.mapping_id for r in bronze_rows]
    assert len(ids) == len(set(ids)), (
        f"Duplicate mapping IDs found: {[i for i in ids if ids.count(i) > 1]}"
    )


# ---------------------------------------------------------------------------
# Sub-header exclusion
# ---------------------------------------------------------------------------


def test_bronze_no_sub_header_rows(bronze_rows):
    """The visual sub-header row ('← SOURCE COLUMNS →') must not appear in output."""
    for row in bronze_rows:
        assert "←" not in row.mapping_id, (
            f"Sub-header row leaked into output: {row.mapping_id}"
        )


# ---------------------------------------------------------------------------
# Pydantic model types
# ---------------------------------------------------------------------------


def test_bronze_rows_are_pydantic_models(bronze_rows):
    for row in bronze_rows:
        assert isinstance(row, BronzeColumnMapping)


# ---------------------------------------------------------------------------
# nullable / pii_flag coercion (Y → True, N → False)
# ---------------------------------------------------------------------------


def test_brz007_pii_flag_is_true(bronze_rows):
    """BRZ-007 (loyalty_card_id) is marked PII=Y in the spreadsheet → must be True."""
    row = next(r for r in bronze_rows if r.mapping_id == "BRZ-007")
    assert row.pii_flag is True, (
        f"Expected pii_flag=True for BRZ-007, got {row.pii_flag!r}"
    )


def test_brz007_nullable_is_true(bronze_rows):
    """BRZ-007 is also nullable=Y in the spreadsheet → must be True."""
    row = next(r for r in bronze_rows if r.mapping_id == "BRZ-007")
    assert row.nullable is True, (
        f"Expected nullable=True for BRZ-007, got {row.nullable!r}"
    )


def test_non_pii_row_pii_flag_is_false(bronze_rows):
    """BRZ-001 (transaction_id) is PII=N → must be False."""
    row = next(r for r in bronze_rows if r.mapping_id == "BRZ-001")
    assert row.pii_flag is False, (
        f"Expected pii_flag=False for BRZ-001, got {row.pii_flag!r}"
    )


def test_nullable_and_pii_flag_are_bool_or_none(bronze_rows):
    """Every row must have nullable and pii_flag typed as bool or None — never a string."""
    for row in bronze_rows:
        assert isinstance(row.nullable, (bool, type(None))), (
            f"nullable is not bool/None on {row.mapping_id}: {row.nullable!r}"
        )
        assert isinstance(row.pii_flag, (bool, type(None))), (
            f"pii_flag is not bool/None on {row.mapping_id}: {row.pii_flag!r}"
        )


# ---------------------------------------------------------------------------
# SchemaOutput wrapper
# ---------------------------------------------------------------------------


def test_parse_schema_returns_schema_output(schema_output):
    assert isinstance(schema_output, SchemaOutput)


def test_schema_output_bronze_count(schema_output):
    assert len(schema_output.bronze_mappings) >= 20


def test_schema_output_silver_count(schema_output):
    """Silver mappings are now populated — expect at least 10 rows."""
    assert len(schema_output.silver_mappings) >= 10


def test_schema_output_source_file_recorded(schema_output):
    assert schema_output.source_file.endswith(".xlsx")


def test_schema_output_parsed_at_is_set(schema_output):
    assert schema_output.parsed_at is not None


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_missing_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_bronze_mappings("inputs/does_not_exist.xlsx")


# ===========================================================================
# Silver mappings
# ===========================================================================

SILVER_REQUIRED_FIELDS = {
    "mapping_id",
    "source_table",
    "source_column",
    "target_table",
    "target_column",
    "target_data_type",
    "transformation_logic",
}


@pytest.fixture(scope="module")
def silver_rows() -> list[SilverColumnMapping]:
    return parse_silver_mappings(EXCEL_FILE)


# ---------------------------------------------------------------------------
# Row count
# ---------------------------------------------------------------------------


def test_silver_returns_at_least_10_rows(silver_rows):
    assert len(silver_rows) >= 10, (
        f"Expected >= 10 Silver rows, got {len(silver_rows)}"
    )


# ---------------------------------------------------------------------------
# Required fields
# ---------------------------------------------------------------------------


def test_silver_required_fields_not_null(silver_rows):
    """Every required field must be a non-empty string on every row."""
    for row in silver_rows:
        row_dict = row.model_dump()
        for field in SILVER_REQUIRED_FIELDS:
            value = row_dict[field]
            assert value is not None and value != "", (
                f"Required field '{field}' is empty on row {row_dict.get('mapping_id')}"
            )


# ---------------------------------------------------------------------------
# Mapping ID format
# ---------------------------------------------------------------------------


def test_silver_mapping_ids_match_pattern(silver_rows):
    """All mapping IDs must follow the SLV-NNN pattern."""
    import re
    pattern = re.compile(r"^SLV-\d+$")
    for row in silver_rows:
        assert pattern.match(row.mapping_id), (
            f"Unexpected mapping_id format: '{row.mapping_id}'"
        )


def test_silver_mapping_ids_are_unique(silver_rows):
    ids = [r.mapping_id for r in silver_rows]
    assert len(ids) == len(set(ids)), (
        f"Duplicate mapping IDs found: {[i for i in ids if ids.count(i) > 1]}"
    )


# ---------------------------------------------------------------------------
# Specific row assertions
# ---------------------------------------------------------------------------


def test_slv011_scd_type_is_scd2(silver_rows):
    """SLV-011 (promotion_id) is marked SCD Type 2 in the spreadsheet."""
    row = next(r for r in silver_rows if r.mapping_id == "SLV-011")
    assert row.scd_type == "SCD2", (
        f"Expected scd_type='SCD2' for SLV-011, got {row.scd_type!r}"
    )


def test_slv006_pii_handling_is_not_none(silver_rows):
    """SLV-006 (loyalty_card_id_hashed) applies SHA-256 — pii_handling must be set."""
    row = next(r for r in silver_rows if r.mapping_id == "SLV-006")
    assert row.pii_handling is not None, (
        "Expected pii_handling to be set for SLV-006 (loyalty card PII column)"
    )
    assert "SHA" in row.pii_handling.upper(), (
        f"Expected a SHA-based pii_handling value, got {row.pii_handling!r}"
    )


# ---------------------------------------------------------------------------
# bool coercion for nullable and business_key
# ---------------------------------------------------------------------------


def test_silver_nullable_and_business_key_are_bool_or_none(silver_rows):
    """nullable and business_key must be typed as bool or None — never a string."""
    for row in silver_rows:
        assert isinstance(row.nullable, (bool, type(None))), (
            f"nullable is not bool/None on {row.mapping_id}: {row.nullable!r}"
        )
        assert isinstance(row.business_key, (bool, type(None))), (
            f"business_key is not bool/None on {row.mapping_id}: {row.business_key!r}"
        )


def test_slv001_business_key_is_true(silver_rows):
    """SLV-001 (transaction_id) is Business Key=Y → must be True."""
    row = next(r for r in silver_rows if r.mapping_id == "SLV-001")
    assert row.business_key is True, (
        f"Expected business_key=True for SLV-001, got {row.business_key!r}"
    )


def test_slv002_business_key_is_false(silver_rows):
    """SLV-002 (transaction_date) is Business Key=N → must be False."""
    row = next(r for r in silver_rows if r.mapping_id == "SLV-002")
    assert row.business_key is False, (
        f"Expected business_key=False for SLV-002, got {row.business_key!r}"
    )


# ---------------------------------------------------------------------------
# Pydantic model types
# ---------------------------------------------------------------------------


def test_silver_rows_are_pydantic_models(silver_rows):
    for row in silver_rows:
        assert isinstance(row, SilverColumnMapping)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_silver_missing_file_raises_file_not_found():
    with pytest.raises(FileNotFoundError):
        parse_silver_mappings("inputs/does_not_exist.xlsx")
