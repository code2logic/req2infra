"""
Tests for the Contract Agent.

The Gemini API call is mocked at the _get_llm_client boundary.
The mock YAML response is a realistic ODCS contract derived from the actual
project inputs — same sources, entities, and schema columns as the live docs.

File I/O uses pytest's tmp_path fixture so the real contracts/ directory
is never touched.
"""

from pathlib import Path
from unittest.mock import patch

import pytest
import yaml

from agents.contract_agent import (
    ContractOutput,
    _fix_schema_field_names,
    _next_version,
    _sanitise_yaml,
    _slugify,
    generate_contract,
)
from agents.requirements_agent import DataSource, RequirementsOutput, SLA
from agents.schema_agent import BronzeColumnMapping, SchemaOutput, SilverColumnMapping

# ---------------------------------------------------------------------------
# Realistic mock ODCS YAML
# Reflects the Canadian Sales & Promotions Data Platform project.
# ---------------------------------------------------------------------------

MOCK_ODCS_YAML = """\
odcsVersion: "2.2.2"
id: "canadian-sales-promotions-data-platform"
name: "Canadian Sales & Promotions Data Platform"
version: "1"
status: "draft"
description: >
  Centralised, governed data platform on Databricks using Medallion Architecture
  to integrate sales and promotional data from multiple retail channels and
  third-party providers.

owner:
  name: "Vijay Prakash Mishra"
  team: "Data Engineering"

domain: "Retail Sales"
tags:
  - "retail"
  - "canada"
  - "medallion"

provinceScope: "All 13 Canadian provinces and territories"

dataSources:
  - id: "SRC_001"
    name: "Sobeys / Empire Group"
    providerType: "Grocery Chain"
    frequency: "Daily"
    piiPresent: true
  - id: "SRC_002"
    name: "Loblaw Companies Ltd"
    providerType: "Grocery Chain"
    frequency: "Daily"
    piiPresent: true
  - id: "SRC_003"
    name: "Metro Inc."
    providerType: "Grocery Chain"
    frequency: "Daily"
    piiPresent: false

entities:
  - Transaction
  - Store
  - Product
  - Promotion
  - Province

sla:
  - layer: "Bronze"
    deadlineEt: "06:00 ET"
  - layer: "Silver"
    deadlineEt: "07:00 ET"
  - layer: "Gold"
    deadlineEt: "08:00 ET"

piiColumns:
  - loyalty_card_id
  - loyalty_card_id_hashed

openQuestions:
  - "Sobeys date format — YYYY-MM-DD or DD/MM/YYYY? Varies by sample file."
  - "Numerator delivery method — SFTP or API endpoint?"

schema:
  bronze:
    - mappingId: "BRZ-001"
      sourceTable: "transactions_daily.csv"
      sourceColumn: "transaction_id"
      targetTable: "brz_sobeys_transactions"
      targetColumn: "transaction_id"
      targetDataType: "STRING"
      nullable: false
      piiFlag: false
      loadPattern: "Full Load"
      transformationLogic: "As-Is"
    - mappingId: "BRZ-007"
      sourceTable: "transactions_daily.csv"
      sourceColumn: "loyalty_card_id"
      targetTable: "brz_sobeys_transactions"
      targetColumn: "loyalty_card_id"
      targetDataType: "STRING"
      nullable: true
      piiFlag: true
      loadPattern: "Full Load"
      transformationLogic: "As-Is"
  silver:
    - mappingId: "SLV-001"
      sourceTable: "brz_sobeys_transactions"
      sourceColumn: "transaction_id"
      targetTable: "slv_transactions"
      targetColumn: "transaction_id"
      targetDataType: "STRING"
      nullable: false
      businessKey: true
      transformationLogic: "As-Is — natural key"
    - mappingId: "SLV-006"
      sourceTable: "brz_sobeys_transactions"
      sourceColumn: "loyalty_card_id"
      targetTable: "slv_transactions"
      targetColumn: "loyalty_card_id_hashed"
      targetDataType: "STRING"
      nullable: true
      piiHandling: "SHA-256 Hash"
      transformationLogic: "SHA2(loyalty_card_id, 256)"

deployment:
  target: "community"
  compute: "single_node"
  workflow: "notebook"
"""


# ---------------------------------------------------------------------------
# Fixtures — minimal but realistic inputs
# ---------------------------------------------------------------------------


@pytest.fixture()
def requirements() -> RequirementsOutput:
    return RequirementsOutput(
        project_name="Canadian Sales & Promotions Data Platform",
        business_objective=(
            "Build a centralised data platform on Databricks to integrate "
            "sales and promotional data from multiple retail channels."
        ),
        data_sources=[
            DataSource(
                source_id="SRC_001",
                source_name="Sobeys / Empire Group",
                provider_type="Grocery Chain",
                frequency="Daily",
                pii_present=True,
            ),
            DataSource(
                source_id="SRC_002",
                source_name="Loblaw Companies Ltd",
                provider_type="Grocery Chain",
                frequency="Daily",
                pii_present=True,
            ),
            DataSource(
                source_id="SRC_003",
                source_name="Metro Inc.",
                provider_type="Grocery Chain",
                frequency="Daily",
                pii_present=False,
            ),
        ],
        entities=["Transaction", "Store", "Product", "Promotion", "Province"],
        slas=[
            SLA(layer="Bronze", deadline_et="06:00 ET"),
            SLA(layer="Silver", deadline_et="07:00 ET"),
            SLA(layer="Gold", deadline_et="08:00 ET"),
        ],
        pii_columns=["loyalty_card_id", "loyalty_card_id_hashed"],
        open_questions=[
            "Sobeys date format — YYYY-MM-DD or DD/MM/YYYY?",
            "Numerator delivery method — SFTP or API?",
        ],
        province_scope="All 13 Canadian provinces and territories",
    )


@pytest.fixture()
def schema() -> SchemaOutput:
    from datetime import datetime

    bronze = [
        BronzeColumnMapping(
            mapping_id="BRZ-001",
            source_id="SRC_001",
            source_table="transactions_daily.csv",
            source_column="transaction_id",
            source_data_type="STRING",
            target_table="brz_sobeys_transactions",
            target_column="transaction_id",
            target_data_type="STRING",
            nullable=False,
            pii_flag=False,
            load_pattern="Full Load",
            transformation_logic="As-Is",
        ),
        BronzeColumnMapping(
            mapping_id="BRZ-007",
            source_id="SRC_001",
            source_table="transactions_daily.csv",
            source_column="loyalty_card_id",
            source_data_type="STRING",
            target_table="brz_sobeys_transactions",
            target_column="loyalty_card_id",
            target_data_type="STRING",
            nullable=True,
            pii_flag=True,
            load_pattern="Full Load",
            transformation_logic="As-Is",
        ),
    ]
    silver = [
        SilverColumnMapping(
            mapping_id="SLV-001",
            source_table="brz_sobeys_transactions",
            source_column="transaction_id",
            target_table="slv_transactions",
            target_column="transaction_id",
            target_data_type="STRING",
            transformation_logic="As-Is — natural key",
            nullable=False,
            business_key=True,
        ),
        SilverColumnMapping(
            mapping_id="SLV-006",
            source_table="brz_sobeys_transactions",
            source_column="loyalty_card_id",
            target_table="slv_transactions",
            target_column="loyalty_card_id_hashed",
            target_data_type="STRING",
            transformation_logic="SHA2(loyalty_card_id, 256)",
            nullable=True,
            pii_handling="SHA-256 Hash",
        ),
    ]
    return SchemaOutput(
        source_file="inputs/req2infra_source_target_mapping_template.xlsx",
        parsed_at=datetime(2025, 3, 19, 10, 0, 0),
        bronze_mappings=bronze,
        silver_mappings=silver,
    )


def _mock_llm(response: str = MOCK_ODCS_YAML):
    """Return a mock LLM callable that returns the given YAML string."""
    def _llm(prompt: str) -> str:
        return response
    return _llm


# ---------------------------------------------------------------------------
# Helper: run generate_contract with mocked LLM into tmp_path
# ---------------------------------------------------------------------------


def _run(requirements, schema, tmp_path, yaml_response=MOCK_ODCS_YAML):
    with patch(
        "agents.contract_agent._get_llm_client",
        return_value=_mock_llm(yaml_response),
    ):
        return generate_contract(requirements, schema, contracts_dir=tmp_path)


# ---------------------------------------------------------------------------
# ContractOutput fields
# ---------------------------------------------------------------------------


def test_returns_contract_output_instance(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert isinstance(result, ContractOutput)


def test_version_starts_at_1(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert result.version == 1


def test_source_count_matches_requirements(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert result.source_count == len(requirements.data_sources)


def test_entity_count_matches_requirements(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert result.entity_count == len(requirements.entities)


def test_yaml_content_is_nonempty_string(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert isinstance(result.yaml_content, str)
    assert len(result.yaml_content) > 0


# ---------------------------------------------------------------------------
# contract_path
# ---------------------------------------------------------------------------


def test_contract_path_is_in_contracts_dir(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert Path(result.contract_path).parent == tmp_path


def test_contract_path_is_yaml_file(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert result.contract_path.endswith(".yaml")


def test_contract_file_exists_on_disk(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert Path(result.contract_path).exists()


def test_contract_file_content_matches_output(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    on_disk = Path(result.contract_path).read_text(encoding="utf-8")
    assert on_disk == result.yaml_content


# ---------------------------------------------------------------------------
# YAML validity
# ---------------------------------------------------------------------------


def test_yaml_content_is_parseable(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    parsed = yaml.safe_load(result.yaml_content)
    assert isinstance(parsed, dict)


def test_yaml_contains_required_top_level_keys(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    parsed = yaml.safe_load(result.yaml_content)
    for key in ("odcsVersion", "name", "status", "dataSources", "schema", "deployment"):
        assert key in parsed, f"Missing top-level YAML key: '{key}'"


def test_yaml_deployment_target_is_community(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    parsed = yaml.safe_load(result.yaml_content)
    assert parsed["deployment"]["target"] == "community"


def test_yaml_status_is_draft(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    parsed = yaml.safe_load(result.yaml_content)
    assert parsed["status"] == "draft"


# ---------------------------------------------------------------------------
# Version auto-increment
# ---------------------------------------------------------------------------


def test_version_increments_when_v1_exists(requirements, schema, tmp_path):
    # First run produces v1
    result1 = _run(requirements, schema, tmp_path)
    assert result1.version == 1

    # Second run must produce v2
    result2 = _run(requirements, schema, tmp_path)
    assert result2.version == 2


def test_version_increments_correctly_across_three_runs(requirements, schema, tmp_path):
    for expected_version in (1, 2, 3):
        result = _run(requirements, schema, tmp_path)
        assert result.version == expected_version


def test_each_version_written_to_separate_file(requirements, schema, tmp_path):
    result1 = _run(requirements, schema, tmp_path)
    result2 = _run(requirements, schema, tmp_path)
    assert result1.contract_path != result2.contract_path
    assert Path(result1.contract_path).exists()
    assert Path(result2.contract_path).exists()


def test_filename_contains_version_number(requirements, schema, tmp_path):
    result = _run(requirements, schema, tmp_path)
    assert "_v1.yaml" in Path(result.contract_path).name


# ---------------------------------------------------------------------------
# Slug helper
# ---------------------------------------------------------------------------


def test_slugify_lowercases_and_replaces_spaces():
    assert _slugify("Canadian Sales & Promotions Data Platform") == \
        "canadian_sales_promotions_data_platform"


def test_slugify_collapses_special_chars():
    assert _slugify("Sales & Promotions — Platform") == "sales_promotions_platform"


def test_slugify_no_leading_trailing_underscores():
    slug = _slugify("  My Project  ")
    assert not slug.startswith("_")
    assert not slug.endswith("_")


# ---------------------------------------------------------------------------
# Version helper
# ---------------------------------------------------------------------------


def test_next_version_returns_1_when_dir_empty(tmp_path):
    assert _next_version(tmp_path, "my_project") == 1


def test_next_version_returns_2_when_v1_exists(tmp_path):
    (tmp_path / "my_project_v1.yaml").write_text("x")
    assert _next_version(tmp_path, "my_project") == 2


def test_next_version_skips_unrelated_files(tmp_path):
    (tmp_path / "other_project_v5.yaml").write_text("x")
    assert _next_version(tmp_path, "my_project") == 1


def test_next_version_finds_max_when_gaps_exist(tmp_path):
    (tmp_path / "my_project_v1.yaml").write_text("x")
    (tmp_path / "my_project_v3.yaml").write_text("x")
    assert _next_version(tmp_path, "my_project") == 4


# ---------------------------------------------------------------------------
# Markdown fence stripping
# ---------------------------------------------------------------------------


def test_fenced_yaml_response_is_accepted(requirements, schema, tmp_path):
    fenced = f"```yaml\n{MOCK_ODCS_YAML}\n```"
    result = _run(requirements, schema, tmp_path, yaml_response=fenced)
    assert isinstance(yaml.safe_load(result.yaml_content), dict)


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_invalid_yaml_raises_value_error(requirements, schema, tmp_path):
    # Value starts with "[" — sanitiser leaves it untouched; unclosed flow
    # sequence is still rejected by yaml.safe_load after both attempts.
    bad_yaml = "odcsVersion: [unclosed"
    with pytest.raises(ValueError, match="invalid YAML"):
        _run(requirements, schema, tmp_path, yaml_response=bad_yaml)


def test_invalid_yaml_does_not_write_file(requirements, schema, tmp_path):
    bad_yaml = "odcsVersion: [unclosed"
    with pytest.raises(ValueError):
        _run(requirements, schema, tmp_path, yaml_response=bad_yaml)
    # No .yaml files should have been written
    assert list(tmp_path.glob("*.yaml")) == []


# ---------------------------------------------------------------------------
# _sanitise_yaml — unit tests
# ---------------------------------------------------------------------------


def test_sanitise_value_with_colon_gets_quoted():
    raw = "description: Stored as string in Bronze. Format varies: YYYY-MM-DD"
    result = _sanitise_yaml(raw)
    assert result == 'description: "Stored as string in Bronze. Format varies: YYYY-MM-DD"'


def test_sanitise_already_double_quoted_unchanged():
    raw = 'description: "Format varies: YYYY-MM-DD"'
    assert _sanitise_yaml(raw) == raw


def test_sanitise_already_single_quoted_unchanged():
    raw = "description: 'Format varies: YYYY-MM-DD'"
    assert _sanitise_yaml(raw) == raw


def test_sanitise_true_not_quoted():
    assert _sanitise_yaml("nullable: true") == "nullable: true"


def test_sanitise_false_not_quoted():
    assert _sanitise_yaml("nullable: false") == "nullable: false"


def test_sanitise_null_not_quoted():
    assert _sanitise_yaml("value: null") == "value: null"


def test_sanitise_clean_value_without_colon_unchanged():
    raw = "name: Transaction"
    assert _sanitise_yaml(raw) == raw


def test_sanitise_multi_colon_value_quoted_once():
    raw = "cleansingRule: Reject rows where cast returns NULL: route to error table."
    result = _sanitise_yaml(raw)
    assert result == 'cleansingRule: "Reject rows where cast returns NULL: route to error table."'


# ---------------------------------------------------------------------------
# _fix_schema_field_names — unit tests
# ---------------------------------------------------------------------------


def test_fix_schema_field_names_renames_name_to_target_table():
    data = {
        "schema": {
            "bronze": [{"name": "brz_table", "targetColumn": "id"}],
            "silver": [{"name": "slv_table", "targetColumn": "id"}],
        }
    }
    _fix_schema_field_names(data)
    assert data["schema"]["bronze"][0]["targetTable"] == "brz_table"
    assert "name" not in data["schema"]["bronze"][0]
    assert data["schema"]["silver"][0]["targetTable"] == "slv_table"
    assert "name" not in data["schema"]["silver"][0]


def test_fix_schema_field_names_leaves_target_table_intact():
    data = {
        "schema": {
            "bronze": [{"targetTable": "brz_table", "name": "ignored"}],
        }
    }
    _fix_schema_field_names(data)
    assert data["schema"]["bronze"][0]["targetTable"] == "brz_table"
    # name is kept because targetTable was already present
    assert data["schema"]["bronze"][0]["name"] == "ignored"


def test_fix_schema_field_names_no_schema_key():
    data = {"odcsVersion": "2.2.2"}
    _fix_schema_field_names(data)
    assert "schema" not in data


def test_fix_schema_field_names_empty_layers():
    data = {"schema": {"bronze": [], "silver": []}}
    _fix_schema_field_names(data)
    assert data["schema"]["bronze"] == []
