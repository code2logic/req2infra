"""
Manual smoke test — end-to-end pipeline:
Requirements → Schema → Contract → Infrastructure (DAB).

Usage:
    python scripts/test_live_pipeline.py

Requires a valid GEMINI_API_KEY in .env at the project root.
This script is NOT part of the pytest suite.
"""

import sys
from pathlib import Path

# All paths anchor to the project root so the script is CWD-independent.
PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from dotenv import load_dotenv

load_dotenv(PROJECT_ROOT / ".env")

from agents.contract_agent import generate_contract
from agents.infra_agent import render_bundle
from agents.requirements_agent import parse_requirements
from agents.schema_agent import parse_schema

BRD_PATH = PROJECT_ROOT / "inputs" / "req2infra_business_requirements.docx"
TRANSCRIPT_PATH = PROJECT_ROOT / "inputs" / "req2infra_teams_transcript.docx"
EXCEL_PATH = PROJECT_ROOT / "inputs" / "req2infra_source_target_mapping_template.xlsx"
CONTRACTS_DIR = PROJECT_ROOT / "contracts"

DIVIDER = "=" * 60


def _section(title: str) -> None:
    print(f"\n{DIVIDER}")
    print(f"  {title}")
    print(DIVIDER)


def main() -> None:
    print(DIVIDER)
    print("  req2infra — end-to-end pipeline smoke test")
    print(DIVIDER)

    # ------------------------------------------------------------------
    # Step 1 — Requirements Agent
    # ------------------------------------------------------------------
    _section("STEP 1 / 4  —  Requirements Agent  (Gemini API call)")
    print(f"  BRD:        {BRD_PATH}")
    print(f"  Transcript: {TRANSCRIPT_PATH}")
    print("\n  Calling Gemini... ", end="", flush=True)

    requirements = parse_requirements(BRD_PATH, TRANSCRIPT_PATH)
    print("done.")

    print(f"\n  project_name      : {requirements.project_name}")
    print(f"  source count      : {len(requirements.data_sources)}")
    print(f"  entity count      : {len(requirements.entities)}")
    print(f"  open question ct  : {len(requirements.open_questions)}")
    print(f"  province_scope    : {requirements.province_scope}")
    print(f"  sla count         : {len(requirements.slas)}")
    print(f"  pii_columns       : {requirements.pii_columns}")

    # ------------------------------------------------------------------
    # Step 2 — Schema Agent
    # ------------------------------------------------------------------
    _section("STEP 2 / 4  —  Schema Agent  (deterministic, no LLM)")
    print(f"  Excel: {EXCEL_PATH}")

    schema = parse_schema(EXCEL_PATH)

    print(f"\n  bronze mappings   : {len(schema.bronze_mappings)}")
    print(f"  silver mappings   : {len(schema.silver_mappings)}")

    # ------------------------------------------------------------------
    # Step 3 — Contract Agent
    # ------------------------------------------------------------------
    _section("STEP 3 / 4  —  Contract Agent  (Gemini API call)")
    print(f"  contracts dir: {CONTRACTS_DIR}")
    print("\n  Calling Gemini... ", end="", flush=True)

    contract = generate_contract(requirements, schema, contracts_dir=CONTRACTS_DIR)
    print("done.")

    print(f"\n  version           : {contract.version}")
    print(f"  contract_path     : {contract.contract_path}")
    print(f"  source_count      : {contract.source_count}")
    print(f"  entity_count      : {contract.entity_count}")
    print(f"  yaml length       : {len(contract.yaml_content)} chars")

    # ------------------------------------------------------------------
    # YAML preview — first 50 lines
    # ------------------------------------------------------------------
    _section("CONTRACT YAML  —  first 50 lines")
    lines = contract.yaml_content.splitlines()
    for line in lines[:50]:
        print(line)
    if len(lines) > 50:
        print(f"\n  ... ({len(lines) - 50} more lines — see {contract.contract_path})")

    # ------------------------------------------------------------------
    # Step 4 — Infrastructure Agent
    # ------------------------------------------------------------------
    _section("STEP 4 / 4  —  Infrastructure Agent  (deterministic, no LLM)")
    print(f"  contract: {contract.contract_path}")

    bundle = render_bundle(contract_path=contract.contract_path)
    print(f"\n  bundle_path       : {bundle.bundle_path}")
    print(f"  workflow_type     : {bundle.workflow_type}")
    print(f"  deployment_target : {bundle.deployment_target}")
    print(f"  table_count       : {bundle.table_count}")
    print(f"  bundle yaml length: {len(bundle.bundle_yaml)} chars")

    # ------------------------------------------------------------------
    # DAB YAML preview — first 30 lines
    # ------------------------------------------------------------------
    _section("DAB BUNDLE YAML  —  first 30 lines")
    dab_lines = bundle.bundle_yaml.splitlines()
    for line in dab_lines[:30]:
        print(line)
    if len(dab_lines) > 30:
        print(f"\n  ... ({len(dab_lines) - 30} more lines — see {bundle.bundle_path})")

    # ------------------------------------------------------------------
    # Final summary
    # ------------------------------------------------------------------
    _section("SUMMARY")
    print(f"  {'Requirements':20s}  project={requirements.project_name!r}")
    print(f"  {'':20s}  sources={len(requirements.data_sources)}  "
          f"entities={len(requirements.entities)}  "
          f"open_questions={len(requirements.open_questions)}")
    print(f"  {'Schema':20s}  bronze={len(schema.bronze_mappings)}  "
          f"silver={len(schema.silver_mappings)}")
    print(f"  {'Contract':20s}  v{contract.version}  →  {contract.contract_path}")
    print(f"  {'Infrastructure':20s}  workflow={bundle.workflow_type}  "
          f"tables={bundle.table_count}  →  {bundle.bundle_path}")
    print()


if __name__ == "__main__":
    main()
