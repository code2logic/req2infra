"""
Contract Agent — generates a versioned ODCS YAML data contract.

Responsibilities:
  - Accept RequirementsOutput + SchemaOutput as inputs
  - Serialize both into a structured prompt and send to the configured LLM
  - Ask the LLM to produce a valid ODCS-format YAML contract
  - Validate the YAML is parseable (PyYAML)
  - Auto-version and write to contracts/{slug}_v{n}.yaml
  - Return a ContractOutput Pydantic model

The LLM provider is read from LLM_PROVIDER env var — same swappable factory
pattern used by the Requirements Agent.
"""

import json
import os
import re
from pathlib import Path
from typing import Callable, Union

import yaml
from dotenv import load_dotenv
from pydantic import BaseModel

from agents.requirements_agent import RequirementsOutput
from agents.schema_agent import SchemaOutput

load_dotenv()

# Anchor to the project root (one level above agents/) so the default is
# correct regardless of the working directory the caller launched from.
_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_CONTRACTS_DIR = _PROJECT_ROOT / "contracts"

# ---------------------------------------------------------------------------
# Pydantic output model
# ---------------------------------------------------------------------------


class ContractOutput(BaseModel):
    contract_path: str
    version: int
    yaml_content: str
    source_count: int
    entity_count: int


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_CONTRACT_PROMPT = """\
You are a data engineering assistant specialising in data contracts.

You will be given structured data extracted from a business requirements \
document and a column-mapping Excel file. Combine them into a single, \
valid ODCS (Open Data Contract Standard) YAML contract.

Return ONLY the raw YAML — no markdown fences, no explanation.

CRITICAL YAML FORMATTING RULE: Every string value that contains a colon \
character (:) MUST be wrapped in double quotes. For example:
  description: "Stored as string in Bronze. Format varies: YYYY-MM-DD"
  cleansingRule: "Reject rows where cast returns NULL - route to error table."
Failure to quote strings containing colons will cause a fatal YAML parse error.

CRITICAL SCHEMA FIELD NAMES: In the schema.bronze and schema.silver \
sections, the column identifier field MUST be named 'targetTable' not \
'name'. This is mandatory — using 'name' will break downstream processing.

Guidelines:
- Top-level keys: odcsVersion, id, name, version, status, description,
  owner, domain, tags, provinceScope, dataSources, entities, sla,
  piiColumns, openQuestions, schema, deployment
- odcsVersion: "2.2.2"
- status: "draft"
- deployment.target: "community", deployment.compute: "single_node",
  deployment.workflow: "notebook"
- schema.bronze: list of bronze column mappings
- schema.silver: list of silver column mappings
- Use camelCase for all YAML keys
- Preserve all source data faithfully — do not invent or omit fields

=== REQUIREMENTS DATA (JSON) ===
{requirements_json}

=== SCHEMA DATA (JSON) ===
{schema_json}
"""


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _slugify(text: str) -> str:
    """Convert a project name to a filesystem-safe lowercase slug.

    e.g. "Canadian Sales & Promotions Data Platform" → "canadian_sales_promotions_data_platform"
    """
    text = text.lower()
    text = re.sub(r"[^a-z0-9]+", "_", text)
    text = text.strip("_")
    return text


def _next_version(contracts_dir: Path, slug: str) -> int:
    """Return the next available version integer for a given slug.

    Scans contracts_dir for files matching {slug}_v{n}.yaml and returns
    max(n) + 1, or 1 if no files exist yet.
    """
    pattern = re.compile(rf"^{re.escape(slug)}_v(\d+)\.yaml$")
    versions = []
    for f in contracts_dir.iterdir():
        m = pattern.match(f.name)
        if m:
            versions.append(int(m.group(1)))
    return max(versions) + 1 if versions else 1


def _clean_yaml(raw: str) -> str:
    """Strip markdown code fences that models add despite instructions."""
    text = raw.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(inner).strip()
    return text


# YAML structural values that must never be wrapped in quotes.
_YAML_STRUCTURAL_VALUES = frozenset({"true", "false", "null", "~"})


def _fix_schema_field_names(contract_data: dict) -> dict:
    """Rename 'name' → 'targetTable' in schema entries where targetTable is absent.

    Gemini occasionally uses 'name' instead of the required 'targetTable' key in
    schema.bronze and schema.silver entries.  This post-processor corrects that
    in-place so _distinct_tables() always finds the right field.
    """
    schema = contract_data.get("schema") or {}
    for layer in ("bronze", "silver"):
        for entry in schema.get(layer) or []:
            if isinstance(entry, dict) and "targetTable" not in entry and "name" in entry:
                entry["targetTable"] = entry.pop("name")
    return contract_data


def _sanitise_yaml(raw: str) -> str:
    """Wrap unquoted string values that contain colons in double quotes.

    Processes the YAML line by line.  For each line that has a key-value
    separator (``": "``), the value portion (everything after the first
    ``": "``) is inspected.  If the value:

    - contains a colon character, AND
    - is not already wrapped in double or single quotes, AND
    - is not a YAML structural value (true / false / null / ~), AND
    - does not start with ``-``, ``{``, or ``[`` (list item / inline mapping
      or sequence — structurally handled by the YAML parser itself)

    …then it is wrapped in double quotes (with any embedded double quotes
    escaped) so that ``yaml.safe_load`` can parse it correctly.

    Lines without a ``": "`` separator (comments, list-only lines, block
    scalar headers) are passed through unchanged.
    """
    lines = []
    for line in raw.splitlines():
        sep_idx = line.find(": ")
        if sep_idx == -1:
            lines.append(line)
            continue

        key_part = line[:sep_idx]
        value_part = line[sep_idx + 2:]
        stripped = value_part.strip()

        if (
            ":" not in stripped                                        # no colon → fine as-is
            or (stripped.startswith('"') and stripped.endswith('"'))   # already double-quoted
            or (stripped.startswith("'") and stripped.endswith("'"))   # already single-quoted
            or stripped.lower() in _YAML_STRUCTURAL_VALUES             # true / false / null / ~
            or stripped.startswith(("-", "{", "["))                    # structural YAML value
        ):
            lines.append(line)
            continue

        # Value has an unquoted colon — wrap it, escaping any embedded double quotes.
        escaped = stripped.replace('"', '\\"')
        lines.append(f'{key_part}: "{escaped}"')

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# LLM provider factory (same swappable pattern as requirements_agent)
# ---------------------------------------------------------------------------


def _get_llm_client() -> Callable[[str], str]:
    """Return a configured LLM callable based on the LLM_PROVIDER env var.

    Returns:
        A function ``fn(prompt: str) -> str``.

    Raises:
        EnvironmentError: If the required API key is not set.
        ValueError: If LLM_PROVIDER names an unsupported provider.
    """
    provider = os.getenv("LLM_PROVIDER", "gemini").lower()

    if provider == "gemini":
        from google import genai  # noqa: PLC0415

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise EnvironmentError(
                "GEMINI_API_KEY is not set. Add it to your .env file."
            )

        client = genai.Client(api_key=api_key)
        model_name = os.getenv("LLM_MODEL", "gemini-1.5-flash")

        def _call(prompt: str) -> str:
            return client.models.generate_content(
                model=model_name, contents=prompt
            ).text

        return _call

    raise ValueError(
        f"Unsupported LLM_PROVIDER: '{provider}'. Supported values: gemini"
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def generate_contract(
    requirements: RequirementsOutput,
    schema: SchemaOutput,
    contracts_dir: Union[str, Path] = _CONTRACTS_DIR,
) -> ContractOutput:
    """Entry point for the Contract Agent.

    Combines RequirementsOutput and SchemaOutput, sends them to the LLM to
    produce an ODCS YAML contract, validates it, auto-versions it, and writes
    it to contracts_dir.

    Args:
        requirements: Validated output from the Requirements Agent.
        schema:       Validated output from the Schema Agent.
        contracts_dir: Directory to write contracts into. Defaults to
                       contracts/ at the project root. Override in tests.

    Returns:
        ContractOutput with path, version, yaml content, and counts.

    Raises:
        ValueError: If the LLM returns YAML that cannot be parsed.
        EnvironmentError: If the required API key is not set.
    """
    contracts_dir = Path(contracts_dir)
    contracts_dir.mkdir(parents=True, exist_ok=True)

    # Serialize inputs to JSON for the prompt.
    # mode="json" ensures Pydantic converts datetime → ISO string, bool → true/false, etc.
    requirements_json = json.dumps(requirements.model_dump(mode="json"), indent=2)
    schema_json = json.dumps(schema.model_dump(mode="json"), indent=2)

    prompt = _CONTRACT_PROMPT.format(
        requirements_json=requirements_json,
        schema_json=schema_json,
    )

    llm = _get_llm_client()

    def _call_and_sanitise() -> str:
        """Single LLM call: fence-strip then sanitise colon-quoting."""
        return _sanitise_yaml(_clean_yaml(llm(prompt)))

    # Layer 2: sanitise after the first call.
    yaml_content = _call_and_sanitise()

    # Validate YAML is parseable before writing anything to disk.
    # Layer 3: if still broken, retry once with the (already hardened) prompt.
    try:
        contract_data = yaml.safe_load(yaml_content)
    except yaml.YAMLError:
        yaml_content = _call_and_sanitise()
        try:
            contract_data = yaml.safe_load(yaml_content)
        except yaml.YAMLError as exc:
            raise ValueError(
                f"LLM returned invalid YAML after retry: {exc}\n\nRaw response:\n{yaml_content}"
            ) from exc

    # Layer 4: normalise schema field names (name → targetTable).
    _fix_schema_field_names(contract_data)
    yaml_content = yaml.dump(
        contract_data, default_flow_style=False, allow_unicode=True, sort_keys=False
    )

    slug = _slugify(requirements.project_name)
    version = _next_version(contracts_dir, slug)
    filename = f"{slug}_v{version}.yaml"
    contract_path = contracts_dir / filename

    contract_path.write_text(yaml_content, encoding="utf-8")

    return ContractOutput(
        contract_path=str(contract_path),
        version=version,
        yaml_content=yaml_content,
        source_count=len(requirements.data_sources),
        entity_count=len(requirements.entities),
    )
