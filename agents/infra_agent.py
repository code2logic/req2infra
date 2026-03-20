"""
Infrastructure Agent — deterministic Jinja2 rendering of Databricks Asset Bundles.

No LLM calls. Every decision derives from the approved ODCS YAML contract.

Responsibilities:
  - Read a versioned ODCS YAML contract from contracts/
  - Select the Jinja2 template that matches BOTH deployment.workflow AND
    deployment.target (community vs enterprise).  Falls back to the enterprise
    template when no community variant exists for a given workflow.
  - Pre-compute rendering context (bronze tables, silver tables, dependency map)
  - Render the template → valid Databricks Asset Bundle YAML
  - Write the bundle to pipelines/{contract_id}_{workflow_type}_{target}_bundle.yml
  - Return an InfraOutput Pydantic model
"""

from pathlib import Path
from typing import Union

import yaml
from jinja2 import Environment, FileSystemLoader, TemplateNotFound
from pydantic import BaseModel

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_TEMPLATES_DIR = _PROJECT_ROOT / "templates"
_PIPELINES_DIR = _PROJECT_ROOT / "pipelines"

# Enterprise (default) templates — one per workflow type.
_ENTERPRISE_TEMPLATE_MAP: dict[str, str] = {
    "notebook": "notebook_bundle.yml.j2",
    "dlt":      "dlt_bundle.yml.j2",
    "job":      "job_bundle.yml.j2",
}

# Community-edition templates — created as needed.  When a community variant
# does not exist for a workflow, render_bundle falls back to the enterprise
# template so the pipeline can still run on Community Edition.
_COMMUNITY_TEMPLATE_MAP: dict[str, str] = {
    "notebook": "notebook_bundle_community.yml.j2",
    "dlt":      "dlt_bundle_community.yml.j2",
    "job":      "job_bundle_community.yml.j2",
}


# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------


class InfraOutput(BaseModel):
    bundle_path: str
    workflow_type: str
    deployment_target: str
    table_count: int
    bundle_yaml: str


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _load_contract(contract_path: Union[str, Path]) -> dict:
    """Parse an ODCS YAML contract file and return the dict."""
    contract_path = Path(contract_path)
    if not contract_path.exists():
        raise FileNotFoundError(f"Contract not found: {contract_path}")
    return yaml.safe_load(contract_path.read_text(encoding="utf-8"))


def _distinct_tables(schema: dict, layer: str) -> list[str]:
    """Return sorted list of distinct targetTable values for the given layer."""
    return sorted({
        row["targetTable"]
        for row in schema.get(layer, []) or []
        if row.get("targetTable")
    })


def _build_silver_deps(schema: dict, bronze_tables: list[str]) -> dict[str, list[str]]:
    """Map each silver target table to the bronze tables it reads from.

    Derived from the sourceTable field in each silver row.  Falls back to
    the full bronze_tables list if no sourceTable is recorded for a given
    silver table, keeping the pipeline safe regardless of contract completeness.
    """
    deps: dict[str, set[str]] = {}
    for row in schema.get("silver", []) or []:
        target = row.get("targetTable")
        source = row.get("sourceTable")
        if target:
            if source:
                deps.setdefault(target, set()).add(source)
            else:
                # No sourceTable recorded — ensure the key exists so the
                # fallback-to-all-bronze logic below applies.
                deps.setdefault(target, set())

    # Finalise: sort for deterministic template output; fall back to all bronze.
    return {
        table: sorted(sources) if sources else list(bronze_tables)
        for table, sources in deps.items()
    }


def _select_template(
    workflow_type: str,
    deployment_target: str,
    templates_dir: Path,
) -> str:
    """Return the template filename for a given workflow + deployment target.

    For a ``community`` target the community-specific template is preferred.
    If that file does not exist on disk (i.e. a community variant has not been
    created yet) the enterprise template is used as a fallback so the pipeline
    never hard-fails solely because of a missing community variant.

    For any other target (``enterprise``, etc.) the enterprise template is
    returned directly.

    Args:
        workflow_type:     Value of ``deployment.workflow`` from the contract.
        deployment_target: Value of ``deployment.target`` from the contract.
        templates_dir:     Directory that holds the Jinja2 template files.

    Returns:
        Template filename (basename only — relative to ``templates_dir``).
    """
    if deployment_target == "community":
        community_file = _COMMUNITY_TEMPLATE_MAP.get(workflow_type)
        if community_file and (templates_dir / community_file).exists():
            return community_file
    return _ENTERPRISE_TEMPLATE_MAP[workflow_type]


def _build_context(contract_data: dict) -> dict:
    """Assemble the full Jinja2 rendering context from a parsed contract dict."""
    schema = contract_data.get("schema", {}) or {}
    deployment = contract_data.get("deployment", {}) or {}

    bronze_tables = _distinct_tables(schema, "bronze")
    silver_tables = _distinct_tables(schema, "silver")
    silver_deps = _build_silver_deps(schema, bronze_tables)

    return {
        "contract":      contract_data,
        "name":          contract_data.get("name", ""),
        "contract_id":   contract_data.get("id", "bundle"),
        "description":   contract_data.get("description", ""),
        "deployment":    deployment,
        "bronze_tables": bronze_tables,
        "silver_tables": silver_tables,
        "all_tables":    sorted(set(bronze_tables) | set(silver_tables)),
        "silver_deps":   silver_deps,
        "data_sources":  contract_data.get("dataSources", []) or [],
        "sla":           contract_data.get("sla", []) or [],
        "pii_columns":   contract_data.get("piiColumns", []) or [],
    }


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def render_bundle(
    contract_path: Union[str, Path],
    pipelines_dir: Union[str, Path] = _PIPELINES_DIR,
    templates_dir: Union[str, Path] = _TEMPLATES_DIR,
) -> InfraOutput:
    """Entry point for the Infrastructure Agent.

    Reads the ODCS YAML contract at contract_path, selects the Jinja2 template
    matching deployment.workflow, renders it, validates the output as YAML, and
    writes the bundle to pipelines_dir.

    Args:
        contract_path:  Path to an approved ODCS YAML contract.
        pipelines_dir:  Directory to write the rendered bundle into.
                        Defaults to pipelines/ at the project root.
                        Override in tests to avoid touching the real directory.
        templates_dir:  Directory that holds the Jinja2 templates.
                        Defaults to templates/ at the project root.

    Returns:
        InfraOutput with bundle path, workflow/deployment metadata, and counts.

    Raises:
        FileNotFoundError: If the contract or a required template does not exist.
        ValueError: If deployment.workflow is unsupported or the rendered YAML
                    is not parseable.
    """
    contract_data = _load_contract(contract_path)

    deployment = contract_data.get("deployment", {}) or {}
    workflow_type = deployment.get("workflow", "notebook")
    deployment_target = deployment.get("target", "community")

    if workflow_type not in _ENTERPRISE_TEMPLATE_MAP:
        raise ValueError(
            f"Unsupported workflow type: '{workflow_type}'. "
            f"Supported values: {sorted(_ENTERPRISE_TEMPLATE_MAP)}"
        )

    templates_dir = Path(templates_dir)
    template_file = _select_template(workflow_type, deployment_target, templates_dir)

    env = Environment(
        loader=FileSystemLoader(str(templates_dir)),
        trim_blocks=True,
        lstrip_blocks=True,
    )

    try:
        template = env.get_template(template_file)
    except TemplateNotFound:
        raise FileNotFoundError(
            f"Template not found: {templates_dir / template_file}"
        )

    context = _build_context(contract_data)
    bundle_yaml = template.render(**context)

    # Validate the rendered output is parseable YAML before writing to disk.
    try:
        yaml.safe_load(bundle_yaml)
    except yaml.YAMLError as exc:
        raise ValueError(f"Rendered bundle is not valid YAML: {exc}") from exc

    pipelines_dir = Path(pipelines_dir)
    pipelines_dir.mkdir(parents=True, exist_ok=True)

    contract_id = contract_data.get("id", "bundle")
    bundle_path = pipelines_dir / f"{contract_id}_{workflow_type}_{deployment_target}_bundle.yml"
    bundle_path.write_text(bundle_yaml, encoding="utf-8")

    all_tables = context["all_tables"]

    return InfraOutput(
        bundle_path=str(bundle_path),
        workflow_type=workflow_type,
        deployment_target=deployment_target,
        table_count=len(all_tables),
        bundle_yaml=bundle_yaml,
    )
