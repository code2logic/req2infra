"""
Schema Agent — deterministic Excel parsing, no LLM calls.

Responsibilities (Phase 1):
  - Parse Bronze_Mappings sheet from the source-to-target Excel file
  - Normalize column names and filter out sub-header / blank rows
  - Validate every row against a Pydantic model before returning

LLM interpretation of ambiguous transformation logic is a future step;
this module stays purely deterministic until that layer is added.
"""

import re
from datetime import datetime
from pathlib import Path
from typing import Optional, Union

import pandas as pd
from pydantic import BaseModel, Field, field_validator

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

BRONZE_SHEET = "Bronze_Mappings"
SILVER_SHEET = "Silver_Mappings"

# Map raw Excel header strings → clean Python field names.
# "[REQUIRED]" suffixes, slashes, and spaces are all normalised away.
BRONZE_COLUMN_MAP: dict[str, str] = {
    "Mapping ID [REQUIRED]": "mapping_id",
    "Source ID [REQUIRED]": "source_id",
    "Source Table / File [REQUIRED]": "source_table",
    "Source Column [REQUIRED]": "source_column",
    "Source Data Type [REQUIRED]": "source_data_type",
    "Target Bronze Table [REQUIRED]": "target_table",
    "Target Column [REQUIRED]": "target_column",
    "Target Data Type [REQUIRED]": "target_data_type",
    "Nullable": "nullable",
    "PII Flag": "pii_flag",
    "Partition Column": "partition_column",
    "Load Pattern": "load_pattern",
    "Transformation Logic": "transformation_logic",
    "Notes / BA Comments": "notes",
}

# Required fields — rows missing any of these are rejected at parse time.
BRONZE_REQUIRED = {
    "mapping_id",
    "source_id",
    "source_table",
    "source_column",
    "source_data_type",
    "target_table",
    "target_column",
    "target_data_type",
}

SILVER_COLUMN_MAP: dict[str, str] = {
    "Mapping ID [REQUIRED]": "mapping_id",
    "Source Bronze Table [REQUIRED]": "source_table",
    "Source Column [REQUIRED]": "source_column",
    "Target Silver Table [REQUIRED]": "target_table",
    "Target Column [REQUIRED]": "target_column",
    "Target Data Type [REQUIRED]": "target_data_type",
    "Nullable": "nullable",
    "PII Handling": "pii_handling",
    "Business Key": "business_key",
    "SCD Type": "scd_type",
    "Transformation Logic [REQUIRED]": "transformation_logic",
    "Cleansing Rule": "cleansing_rule",
    "Lookup / Reference Table": "lookup_table",
    "Notes / BA Comments": "notes",
}

SILVER_REQUIRED = {
    "mapping_id",
    "source_table",
    "source_column",
    "target_table",
    "target_column",
    "target_data_type",
    "transformation_logic",
}

# Mapping ID pattern: BRZ-001, SLV-002, GLD-003, etc.
_MAPPING_ID_RE = re.compile(r"^[A-Z]{2,5}-\d+$")

# ---------------------------------------------------------------------------
# Pydantic models
# ---------------------------------------------------------------------------


class BronzeColumnMapping(BaseModel):
    """One row from the Bronze_Mappings sheet."""

    mapping_id: str
    source_id: str
    source_table: str
    source_column: str
    source_data_type: str
    target_table: str
    target_column: str
    target_data_type: str
    nullable: Optional[bool] = None
    pii_flag: Optional[bool] = None
    partition_column: Optional[str] = None
    load_pattern: Optional[str] = None
    transformation_logic: Optional[str] = None
    notes: Optional[str] = None

    @field_validator("nullable", "pii_flag", mode="before")
    @classmethod
    def coerce_yn_to_bool(cls, v: object) -> Optional[bool]:
        """Convert Excel Y/N strings to bool; pass bool/None through unchanged."""
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            upper = v.strip().upper()
            if upper == "Y":
                return True
            if upper == "N":
                return False
        raise ValueError(f"Expected 'Y', 'N', or None — got {v!r}")


class SilverColumnMapping(BaseModel):
    """One row from the Silver_Mappings sheet."""

    mapping_id: str
    source_table: str
    source_column: str
    target_table: str
    target_column: str
    target_data_type: str
    transformation_logic: str
    nullable: Optional[bool] = None
    pii_handling: Optional[str] = None
    business_key: Optional[bool] = None
    scd_type: Optional[str] = None
    cleansing_rule: Optional[str] = None
    lookup_table: Optional[str] = None
    notes: Optional[str] = None

    @field_validator("nullable", "business_key", mode="before")
    @classmethod
    def coerce_yn_to_bool(cls, v: object) -> Optional[bool]:
        """Convert Excel Y/N strings to bool; pass bool/None through unchanged."""
        if v is None:
            return None
        if isinstance(v, bool):
            return v
        if isinstance(v, str):
            upper = v.strip().upper()
            if upper == "Y":
                return True
            if upper == "N":
                return False
        raise ValueError(f"Expected 'Y', 'N', or None — got {v!r}")


class SchemaOutput(BaseModel):
    """Top-level output produced by this agent and consumed by the Contract Agent."""

    source_file: str
    parsed_at: datetime
    bronze_mappings: list[BronzeColumnMapping]
    silver_mappings: list[SilverColumnMapping] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------


def _is_data_row(mapping_id: object) -> bool:
    """Return True only for genuine data rows (e.g. 'BRZ-001').

    Filters out sub-header rows like '← SOURCE COLUMNS →' and blank rows.
    """
    if not mapping_id or not isinstance(mapping_id, str):
        return False
    return bool(_MAPPING_ID_RE.match(mapping_id.strip()))


def _clean_strings(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading/trailing whitespace from all string columns."""
    for col in df.select_dtypes(include="object").columns:
        df[col] = df[col].str.strip()
    return df


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def parse_bronze_mappings(file_path: Union[str, Path]) -> list[BronzeColumnMapping]:
    """Parse the Bronze_Mappings sheet and return a validated list of rows.

    Args:
        file_path: Path to the Excel source-to-target mapping file.

    Returns:
        List of BronzeColumnMapping Pydantic models, one per data row.

    Raises:
        ValueError: If a data row is missing a required field.
        FileNotFoundError: If the Excel file does not exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Excel file not found: {file_path}")

    df = pd.read_excel(file_path, sheet_name=BRONZE_SHEET, header=0)

    # Rename raw headers to clean field names; drop any unrecognised columns.
    df = df.rename(columns=BRONZE_COLUMN_MAP)
    known_columns = [c for c in BRONZE_COLUMN_MAP.values() if c in df.columns]
    df = df[known_columns]

    # Remove the visual sub-header row and any blank rows.
    df = df[df["mapping_id"].apply(_is_data_row)].copy()

    # Normalise strings and convert NaN → None.
    df = _clean_strings(df)
    df = df.where(pd.notna(df), other=None)

    rows = df.to_dict(orient="records")

    # Validate required fields before constructing Pydantic models.
    validated: list[BronzeColumnMapping] = []
    for raw in rows:
        missing = [f for f in BRONZE_REQUIRED if not raw.get(f)]
        if missing:
            raise ValueError(
                f"Row {raw.get('mapping_id', '?')} is missing required fields: {missing}"
            )
        validated.append(BronzeColumnMapping(**raw))

    return validated


def parse_silver_mappings(file_path: Union[str, Path]) -> list[SilverColumnMapping]:
    """Parse the Silver_Mappings sheet and return a validated list of rows.

    Unlike Bronze, Silver has no visual sub-header row — every row after the
    header is a data row, so no additional filtering is needed beyond the
    standard mapping-ID pattern check.

    Args:
        file_path: Path to the Excel source-to-target mapping file.

    Returns:
        List of SilverColumnMapping Pydantic models, one per data row.

    Raises:
        ValueError: If a data row is missing a required field.
        FileNotFoundError: If the Excel file does not exist.
    """
    file_path = Path(file_path)
    if not file_path.exists():
        raise FileNotFoundError(f"Excel file not found: {file_path}")

    df = pd.read_excel(file_path, sheet_name=SILVER_SHEET, header=0)

    df = df.rename(columns=SILVER_COLUMN_MAP)
    known_columns = [c for c in SILVER_COLUMN_MAP.values() if c in df.columns]
    df = df[known_columns]

    # Filter to genuine data rows (guards against any future sub-header additions).
    df = df[df["mapping_id"].apply(_is_data_row)].copy()

    df = _clean_strings(df)
    df = df.where(pd.notna(df), other=None)

    rows = df.to_dict(orient="records")

    validated: list[SilverColumnMapping] = []
    for raw in rows:
        missing = [f for f in SILVER_REQUIRED if not raw.get(f)]
        if missing:
            raise ValueError(
                f"Row {raw.get('mapping_id', '?')} is missing required fields: {missing}"
            )
        validated.append(SilverColumnMapping(**raw))

    return validated


def parse_schema(file_path: Union[str, Path]) -> SchemaOutput:
    """Entry point for the Schema Agent.

    Parses all supported sheets from the Excel mapping file and returns a
    SchemaOutput ready for the Contract Agent to consume.

    Args:
        file_path: Path to the Excel source-to-target mapping file.

    Returns:
        SchemaOutput containing bronze_mappings and silver_mappings.
    """
    file_path = Path(file_path)
    bronze = parse_bronze_mappings(file_path)
    silver = parse_silver_mappings(file_path)

    return SchemaOutput(
        source_file=str(file_path),
        parsed_at=datetime.utcnow(),
        bronze_mappings=bronze,
        silver_mappings=silver,
    )
