"""
Manual smoke test — live Gemini API call.

Usage:
    python scripts/test_live_gemini.py

Requires a valid GEMINI_API_KEY in .env at the project root.
This script is NOT part of the pytest suite.
"""

import json
import sys
from pathlib import Path

# Allow imports from the project root regardless of where the script is invoked from.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from dotenv import load_dotenv

load_dotenv()

from agents.requirements_agent import parse_requirements

BRD_PATH = Path("inputs/req2infra_business_requirements.docx")
TRANSCRIPT_PATH = Path("inputs/req2infra_teams_transcript.docx")


def main() -> None:
    print("req2infra — Requirements Agent live smoke test")
    print("=" * 52)
    print(f"BRD:        {BRD_PATH}")
    print(f"Transcript: {TRANSCRIPT_PATH}")
    print()
    print("Calling Gemini API...")

    result = parse_requirements(BRD_PATH, TRANSCRIPT_PATH)

    print("Done.\n")
    print("--- RequirementsOutput ---")
    print(result.model_dump_json(indent=2))
    print()
    print("--- Summary ---")
    print(f"  data_sources   : {len(result.data_sources)}")
    print(f"  entities       : {len(result.entities)}")
    print(f"  open_questions : {len(result.open_questions)}")


if __name__ == "__main__":
    main()
