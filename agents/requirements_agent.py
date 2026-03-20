"""
Requirements Agent — LLM-powered extraction from Word docs and transcripts.

Responsibilities:
  - Extract text from the business requirements Word document (python-docx)
  - Extract text from the Teams transcript Word document (python-docx)
  - Send combined text to the configured LLM (Gemini by default)
  - Parse the JSON response into a validated RequirementsOutput Pydantic model

The LLM provider is read from the LLM_PROVIDER environment variable and
configured via a factory function — no specific LLM SDK is imported at the
top level, keeping the agent fully swappable.
"""

import json
import os
from pathlib import Path
from typing import Callable, List, Union

import docx
from dotenv import load_dotenv
from pydantic import BaseModel

load_dotenv()

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class DataSource(BaseModel):
    source_id: str
    source_name: str
    provider_type: str
    frequency: str
    pii_present: bool


class SLA(BaseModel):
    layer: str
    deadline_et: str


class RequirementsOutput(BaseModel):
    project_name: str
    business_objective: str
    data_sources: List[DataSource]
    entities: List[str]
    slas: List[SLA]
    pii_columns: List[str]
    open_questions: List[str]
    province_scope: str


# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

_EXTRACTION_PROMPT = """\
You are a data engineering assistant. Read the business requirements document \
and meeting transcript below carefully.

Extract the information and return ONLY a valid JSON object — no markdown fences, \
no explanation, no commentary. Raw JSON only.

The JSON must have exactly these fields:

{{
  "project_name": "short name of the data platform project",
  "business_objective": "one-to-two sentence summary of the business goal",
  "data_sources": [
    {{
      "source_id": "e.g. SRC_001",
      "source_name": "name of the source system or provider",
      "provider_type": "e.g. Grocery Chain, Third-Party Provider, Internal ERP",
      "frequency": "e.g. Daily, Weekly, Monthly",
      "pii_present": true or false
    }}
  ],
  "entities": ["list of key business entity names — e.g. Transaction, Store, Product"],
  "slas": [
    {{
      "layer": "Bronze, Silver, or Gold",
      "deadline_et": "e.g. 06:00 ET"
    }}
  ],
  "pii_columns": ["list of column names that contain PII"],
  "open_questions": ["list of unresolved questions or ambiguities in the documents"],
  "province_scope": "e.g. All 13 Canadian provinces and territories"
}}

Documents follow:
---
{combined_text}
---
"""


# ---------------------------------------------------------------------------
# Text extraction (deterministic — no LLM)
# ---------------------------------------------------------------------------


def extract_text(path: Union[str, Path]) -> str:
    """Extract all paragraph text from a Word document.

    Args:
        path: Path to the .docx file.

    Returns:
        Plain text with one paragraph per line, blank paragraphs omitted.

    Raises:
        FileNotFoundError: If the file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Document not found: {path}")
    doc = docx.Document(str(path))
    return "\n".join(p.text for p in doc.paragraphs if p.text.strip())


# ---------------------------------------------------------------------------
# LLM provider factory
# ---------------------------------------------------------------------------


def _get_llm_client() -> Callable[[str], str]:
    """Return a configured LLM callable based on the LLM_PROVIDER env var.

    Returns:
        A function with signature ``fn(prompt: str) -> str`` that sends the
        prompt to the active LLM and returns the raw text response.

    Raises:
        EnvironmentError: If the required API key is missing.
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
# JSON cleaning helper
# ---------------------------------------------------------------------------


def _clean_json(raw: str) -> str:
    """Strip markdown code fences that some models add despite instructions."""
    text = raw.strip()
    if text.startswith("```"):
        # Drop the opening fence line and the closing fence
        lines = text.splitlines()
        # First line is ```json or ```, last is ```
        inner = lines[1:-1] if lines[-1].strip() == "```" else lines[1:]
        text = "\n".join(inner).strip()
    return text


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_requirements(
    docx_path: Union[str, Path],
    transcript_path: Union[str, Path],
) -> RequirementsOutput:
    """Entry point for the Requirements Agent.

    Extracts text from both input documents, sends them to the configured LLM,
    and returns a validated RequirementsOutput Pydantic model.

    Args:
        docx_path: Path to the business requirements Word document (.docx).
        transcript_path: Path to the Teams meeting transcript Word document (.docx).

    Returns:
        RequirementsOutput with all extracted fields validated by Pydantic.

    Raises:
        FileNotFoundError: If either document does not exist.
        EnvironmentError: If the required API key is not set.
        ValueError: If the LLM returns non-parseable JSON.
    """
    brd_text = extract_text(docx_path)
    transcript_text = extract_text(transcript_path)

    combined = (
        "=== BUSINESS REQUIREMENTS DOCUMENT ===\n"
        + brd_text
        + "\n\n=== MEETING TRANSCRIPT ===\n"
        + transcript_text
    )

    llm = _get_llm_client()
    prompt = _EXTRACTION_PROMPT.format(combined_text=combined)
    raw_response = llm(prompt)

    cleaned = _clean_json(raw_response)

    try:
        data = json.loads(cleaned)
    except json.JSONDecodeError as exc:
        raise ValueError(
            f"LLM returned non-JSON content: {exc}\n\nRaw response:\n{raw_response}"
        ) from exc

    return RequirementsOutput(**data)
