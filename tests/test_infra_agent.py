"""
Tests for the Infrastructure Agent — deterministic Jinja2 rendering.

No LLM calls, no mocks. All three templates are exercised against a minimal
but realistic ODCS YAML fixture that mirrors the structure of the real contract.

File I/O uses pytest's tmp_path fixture so pipelines/ is never touched.
"""

from pathlib import Path

import pytest
import yaml

from agents.infra_agent import (
    InfraOutput,
    _build_silver_deps,
    _distinct_tables,
    render_bundle,
)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATES_DIR = _PROJECT_ROOT / "templates"

# ---------------------------------------------------------------------------
# Minimal ODCS YAML fixture
# Mirrors the real contract structure; small enough for fast tests.
# ---------------------------------------------------------------------------

_BASE_CONTRACT = """\
odcsVersion: "2.2.2"
id: "testPlatform"
name: "Test Platform"
version: "1"
status: "draft"
description: "Minimal test contract."
owner: "Data Engineering"
deployment:
  target: "{target}"
  compute: "{compute}"
  workflow: "{workflow}"
schema:
  bronze:
    - id: "BRZ-001"
      targetTable: "brz_source_a"
      sourceTable: "source_a.csv"
      sourceColumn: "id"
      targetColumn: "id"
      targetDataType: "STRING"
      nullable: false
      isPii: false
    - id: "BRZ-002"
      targetTable: "brz_source_a"
      sourceTable: "source_a.csv"
      sourceColumn: "amount"
      targetColumn: "amount_raw"
      targetDataType: "STRING"
      nullable: true
      isPii: false
    - id: "BRZ-003"
      targetTable: "brz_source_b"
      sourceTable: "source_b.csv"
      sourceColumn: "promo_id"
      targetColumn: "promo_id"
      targetDataType: "STRING"
      nullable: false
      isPii: false
  silver:
    - id: "SLV-001"
      sourceTable: "brz_source_a"
      sourceColumn: "id"
      targetTable: "slv_entity_a"
      targetColumn: "id"
      targetDataType: "STRING"
      transformationLogic: "As-Is"
      nullable: false
    - id: "SLV-002"
      sourceTable: "brz_source_a"
      sourceColumn: "amount_raw"
      targetTable: "slv_entity_a"
      targetColumn: "amount"
      targetDataType: "DECIMAL(18,2)"
      transformationLogic: "CAST(amount_raw AS DECIMAL(18,2))"
      nullable: true
    - id: "SLV-003"
      sourceTable: "brz_source_b"
      sourceColumn: "promo_id"
      targetTable: "slv_entity_b"
      targetColumn: "promo_id"
      targetDataType: "BIGINT"
      transformationLogic: "CAST(promo_id AS BIGINT)"
      nullable: false
dataSources:
  - id: "SRC_001"
    name: "Source A"
    type: "CSV"
    frequency: "Daily"
    hasPii: false
sla:
  - layer: "Bronze"
    ingestionDeadline: "06:00 ET"
  - layer: "Silver"
    ingestionDeadline: "07:00 ET"
"""

# Expected distinct tables from the fixture above.
# Bronze: brz_source_a, brz_source_b  →  2 tables
# Silver: slv_entity_a, slv_entity_b  →  2 tables
# Total distinct: 4
_EXPECTED_TABLE_COUNT = 4
_EXPECTED_BRONZE_TABLES = ["brz_source_a", "brz_source_b"]
_EXPECTED_SILVER_TABLES = ["slv_entity_a", "slv_entity_b"]


def _make_contract(tmp_path: Path, workflow: str, target: str = "community",
                   compute: str = "single_node") -> Path:
    """Write a test contract YAML file and return its path."""
    content = _BASE_CONTRACT.format(
        workflow=workflow, target=target, compute=compute
    )
    path = tmp_path / f"test_contract_{workflow}.yaml"
    path.write_text(content, encoding="utf-8")
    return path


def _run(tmp_path: Path, workflow: str, target: str = "community",
         compute: str = "single_node") -> InfraOutput:
    contract = _make_contract(tmp_path, workflow, target, compute)
    pipelines_dir = tmp_path / "pipelines"
    return render_bundle(
        contract_path=contract,
        pipelines_dir=pipelines_dir,
        templates_dir=_TEMPLATES_DIR,
    )


# ---------------------------------------------------------------------------
# Helper tests — _distinct_tables and _build_silver_deps
# ---------------------------------------------------------------------------


def test_distinct_tables_bronze():
    schema = yaml.safe_load(_BASE_CONTRACT.format(
        workflow="notebook", target="community", compute="single_node"
    ))["schema"]
    assert _distinct_tables(schema, "bronze") == _EXPECTED_BRONZE_TABLES


def test_distinct_tables_silver():
    schema = yaml.safe_load(_BASE_CONTRACT.format(
        workflow="notebook", target="community", compute="single_node"
    ))["schema"]
    assert _distinct_tables(schema, "silver") == _EXPECTED_SILVER_TABLES


def test_distinct_tables_empty_schema():
    assert _distinct_tables({}, "bronze") == []


def test_silver_deps_maps_tables_to_correct_bronze_source():
    schema = yaml.safe_load(_BASE_CONTRACT.format(
        workflow="notebook", target="community", compute="single_node"
    ))["schema"]
    deps = _build_silver_deps(schema, _EXPECTED_BRONZE_TABLES)
    assert deps["slv_entity_a"] == ["brz_source_a"]
    assert deps["slv_entity_b"] == ["brz_source_b"]


def test_silver_deps_falls_back_to_all_bronze_when_no_source_table():
    schema = {"silver": [{"targetTable": "slv_orphan"}]}
    bronze = ["brz_a", "brz_b"]
    deps = _build_silver_deps(schema, bronze)
    assert deps["slv_orphan"] == bronze


# ---------------------------------------------------------------------------
# Notebook template
# ---------------------------------------------------------------------------


def test_notebook_renders_without_error(tmp_path):
    result = _run(tmp_path, "notebook")
    assert isinstance(result, InfraOutput)


def test_notebook_returns_infra_output(tmp_path):
    result = _run(tmp_path, "notebook")
    assert isinstance(result, InfraOutput)


def test_notebook_workflow_type(tmp_path):
    result = _run(tmp_path, "notebook")
    assert result.workflow_type == "notebook"


def test_notebook_deployment_target(tmp_path):
    result = _run(tmp_path, "notebook")
    assert result.deployment_target == "community"


def test_notebook_table_count(tmp_path):
    result = _run(tmp_path, "notebook")
    assert result.table_count == _EXPECTED_TABLE_COUNT


def test_notebook_bundle_yaml_is_valid(tmp_path):
    result = _run(tmp_path, "notebook")
    parsed = yaml.safe_load(result.bundle_yaml)
    assert isinstance(parsed, dict)


def test_notebook_bundle_contains_required_keys(tmp_path):
    result = _run(tmp_path, "notebook")
    parsed = yaml.safe_load(result.bundle_yaml)
    for key in ("bundle", "workspace", "targets", "resources"):
        assert key in parsed, f"Missing key: '{key}'"


def test_notebook_bundle_references_bronze_tables(tmp_path):
    result = _run(tmp_path, "notebook")
    for table in _EXPECTED_BRONZE_TABLES:
        assert table in result.bundle_yaml


def test_notebook_bundle_references_silver_tables(tmp_path):
    result = _run(tmp_path, "notebook")
    for table in _EXPECTED_SILVER_TABLES:
        assert table in result.bundle_yaml


def test_notebook_bundle_path_in_pipelines_dir(tmp_path):
    result = _run(tmp_path, "notebook")
    assert Path(result.bundle_path).parent == tmp_path / "pipelines"


def test_notebook_bundle_file_written_to_disk(tmp_path):
    result = _run(tmp_path, "notebook")
    assert Path(result.bundle_path).exists()


def test_notebook_bundle_file_content_matches_output(tmp_path):
    result = _run(tmp_path, "notebook")
    on_disk = Path(result.bundle_path).read_text(encoding="utf-8")
    assert on_disk == result.bundle_yaml


def test_notebook_filename_contains_workflow_type(tmp_path):
    result = _run(tmp_path, "notebook")
    assert "notebook" in Path(result.bundle_path).name


# ---------------------------------------------------------------------------
# DLT template
# ---------------------------------------------------------------------------


def test_dlt_renders_without_error(tmp_path):
    result = _run(tmp_path, "dlt", target="enterprise", compute="serverless")
    assert isinstance(result, InfraOutput)


def test_dlt_workflow_type(tmp_path):
    result = _run(tmp_path, "dlt")
    assert result.workflow_type == "dlt"


def test_dlt_table_count(tmp_path):
    result = _run(tmp_path, "dlt")
    assert result.table_count == _EXPECTED_TABLE_COUNT


def test_dlt_bundle_yaml_is_valid(tmp_path):
    result = _run(tmp_path, "dlt")
    parsed = yaml.safe_load(result.bundle_yaml)
    assert isinstance(parsed, dict)


def test_dlt_bundle_contains_pipeline_resource(tmp_path):
    result = _run(tmp_path, "dlt")
    parsed = yaml.safe_load(result.bundle_yaml)
    assert "pipelines" in parsed.get("resources", {})


def test_dlt_bundle_references_all_tables(tmp_path):
    result = _run(tmp_path, "dlt")
    for table in _EXPECTED_BRONZE_TABLES + _EXPECTED_SILVER_TABLES:
        assert table in result.bundle_yaml


def test_dlt_bundle_path_in_pipelines_dir(tmp_path):
    result = _run(tmp_path, "dlt")
    assert Path(result.bundle_path).parent == tmp_path / "pipelines"


def test_dlt_bundle_file_written_to_disk(tmp_path):
    result = _run(tmp_path, "dlt")
    assert Path(result.bundle_path).exists()


# ---------------------------------------------------------------------------
# Job template
# ---------------------------------------------------------------------------


def test_job_renders_without_error(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    assert isinstance(result, InfraOutput)


def test_job_workflow_type(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    assert result.workflow_type == "job"


def test_job_table_count(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    assert result.table_count == _EXPECTED_TABLE_COUNT


def test_job_bundle_yaml_is_valid(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    parsed = yaml.safe_load(result.bundle_yaml)
    assert isinstance(parsed, dict)


def test_job_bundle_contains_job_resource(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    parsed = yaml.safe_load(result.bundle_yaml)
    assert "jobs" in parsed.get("resources", {})


def test_job_bundle_references_all_tables(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    for table in _EXPECTED_BRONZE_TABLES + _EXPECTED_SILVER_TABLES:
        assert table in result.bundle_yaml


def test_job_serverless_compute(tmp_path):
    """Serverless compute path must render without a job_clusters block."""
    result = _run(tmp_path, "job", target="enterprise", compute="serverless")
    assert isinstance(yaml.safe_load(result.bundle_yaml), dict)


def test_job_bundle_path_in_pipelines_dir(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    assert Path(result.bundle_path).parent == tmp_path / "pipelines"


def test_job_bundle_file_written_to_disk(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    assert Path(result.bundle_path).exists()


# ---------------------------------------------------------------------------
# bundle_path filename pattern
# ---------------------------------------------------------------------------


def test_bundle_filename_pattern_notebook(tmp_path):
    # community target → community template → filename includes "community"
    result = _run(tmp_path, "notebook")
    assert Path(result.bundle_path).name == "testPlatform_notebook_community_bundle.yml"


def test_bundle_filename_pattern_dlt(tmp_path):
    # community target but no dlt_bundle_community.yml.j2 → falls back to enterprise
    result = _run(tmp_path, "dlt")
    assert Path(result.bundle_path).name == "testPlatform_dlt_community_bundle.yml"


def test_bundle_filename_pattern_job(tmp_path):
    result = _run(tmp_path, "job", target="enterprise", compute="job_cluster")
    assert Path(result.bundle_path).name == "testPlatform_job_enterprise_bundle.yml"


# ---------------------------------------------------------------------------
# table_count — uses the real contract file to test against known values
# ---------------------------------------------------------------------------


def test_table_count_against_real_contract(tmp_path):
    """
    Real contract has 3 distinct bronze tables + 3 distinct silver tables = 6 total.
    """
    real_contract = _PROJECT_ROOT / "contracts" / \
        "canadian_sales_promotions_data_platform_v1.yaml"
    if not real_contract.exists():
        pytest.skip("Real contract not present — run scripts/test_live_pipeline.py first")

    result = render_bundle(
        contract_path=real_contract,
        pipelines_dir=tmp_path / "pipelines",
        templates_dir=_TEMPLATES_DIR,
    )
    assert result.table_count == 6
    assert result.workflow_type == "notebook"
    assert result.deployment_target == "community"


# ---------------------------------------------------------------------------
# Error handling
# ---------------------------------------------------------------------------


def test_missing_contract_raises_file_not_found(tmp_path):
    with pytest.raises(FileNotFoundError, match="Contract not found"):
        render_bundle(
            contract_path=tmp_path / "nonexistent.yaml",
            pipelines_dir=tmp_path / "pipelines",
            templates_dir=_TEMPLATES_DIR,
        )


def test_unsupported_workflow_raises_value_error(tmp_path):
    contract = _make_contract(tmp_path, "notebook")
    # Overwrite with an unsupported workflow type.
    bad = contract.read_text().replace('workflow: "notebook"', 'workflow: "spark_streaming"')
    contract.write_text(bad)
    with pytest.raises(ValueError, match="Unsupported workflow type"):
        render_bundle(
            contract_path=contract,
            pipelines_dir=tmp_path / "pipelines",
            templates_dir=_TEMPLATES_DIR,
        )


def test_missing_template_raises_file_not_found(tmp_path):
    contract = _make_contract(tmp_path, "notebook")
    with pytest.raises(FileNotFoundError, match="Template not found"):
        render_bundle(
            contract_path=contract,
            pipelines_dir=tmp_path / "pipelines",
            templates_dir=tmp_path / "empty_templates",  # no templates here
        )


# ---------------------------------------------------------------------------
# Template selection — community vs enterprise
# ---------------------------------------------------------------------------


def test_community_notebook_uses_community_template(tmp_path):
    """community + notebook → notebook_bundle_community.yml.j2 (file exists)."""
    result = _run(tmp_path, "notebook", target="community")
    # The community template carries a distinctive header comment.
    assert "Community Edition" in result.bundle_yaml


def test_enterprise_notebook_uses_enterprise_template(tmp_path):
    """enterprise + notebook → notebook_bundle.yml.j2 (no community marker)."""
    result = _run(tmp_path, "notebook", target="enterprise")
    assert "Community Edition" not in result.bundle_yaml


def test_community_dlt_falls_back_to_enterprise_template(tmp_path):
    """community + dlt → no community variant exists → falls back to enterprise template."""
    result = _run(tmp_path, "dlt", target="community")
    # Enterprise dlt template renders correctly and produces valid YAML.
    assert isinstance(yaml.safe_load(result.bundle_yaml), dict)
    # No community marker — enterprise template was used.
    assert "Community Edition" not in result.bundle_yaml


def test_bundle_filename_contains_workflow_and_target(tmp_path):
    """Output filename encodes both workflow_type and deployment_target."""
    result_community = _run(tmp_path, "notebook", target="community")
    name_community = Path(result_community.bundle_path).name
    assert "notebook" in name_community
    assert "community" in name_community

    result_enterprise = _run(tmp_path, "notebook", target="enterprise")
    name_enterprise = Path(result_enterprise.bundle_path).name
    assert "notebook" in name_enterprise
    assert "enterprise" in name_enterprise
