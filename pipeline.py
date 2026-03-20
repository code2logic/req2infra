"""
LangGraph orchestration entry point for req2infra.

Execution order:
  1. requirements_node  — RequirementsAgent: BRD + transcript → RequirementsOutput
  2. schema_node        — SchemaAgent: Excel mapping → SchemaOutput
  3. contract_node      — ContractAgent: Requirements + Schema → versioned ODCS YAML
  4. human_review_node  — pipeline suspends via interrupt(); human approves or rejects
       Approve → infra_node
       Reject  → loop back to requirements_node (new iteration)
  5. infra_node         — InfraAgent: approved ODCS YAML → Databricks Asset Bundle

Usage:
  python pipeline.py run --requirements inputs/brd.docx --transcript inputs/transcript.docx --excel inputs/mapping.xlsx
  python pipeline.py resume --thread-id <uuid> --decision approve
  python pipeline.py resume --thread-id <uuid> --decision reject --feedback "Add SLA for gold layer"
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import uuid
import warnings
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Union

# ---------------------------------------------------------------------------
# Project root — CWD-independent
# ---------------------------------------------------------------------------

_PROJECT_ROOT = Path(__file__).resolve().parent

if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from dotenv import load_dotenv  # noqa: E402

load_dotenv(_PROJECT_ROOT / ".env")

# ---------------------------------------------------------------------------
# LangGraph imports
# ---------------------------------------------------------------------------

from langgraph.graph import END, START, StateGraph  # noqa: E402
from langgraph.checkpoint.base import (  # noqa: E402
    BaseCheckpointSaver,
    Checkpoint,
    CheckpointMetadata,
    CheckpointTuple,
    ChannelVersions,
)
from langgraph.checkpoint.memory import MemorySaver  # noqa: E402
from langgraph.types import Command, interrupt  # noqa: E402

# ---------------------------------------------------------------------------
# Agent imports
# ---------------------------------------------------------------------------

from agents.requirements_agent import (  # noqa: E402
    RequirementsOutput,
    parse_requirements,
)
from agents.schema_agent import SchemaOutput, parse_schema  # noqa: E402
from agents.contract_agent import generate_contract  # noqa: E402
from agents.infra_agent import render_bundle  # noqa: E402

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------

_CHECKPOINTS_DIR = _PROJECT_ROOT / "checkpoints"

_DELTA_CHECKPOINTS_TABLE = str(_CHECKPOINTS_DIR / "pipeline_state_delta")
_DELTA_WRITES_TABLE = str(_CHECKPOINTS_DIR / "pipeline_writes_delta")

# ---------------------------------------------------------------------------
# PipelineState TypedDict
# ---------------------------------------------------------------------------

from typing import TypedDict  # noqa: E402  (stdlib in 3.8+)


class PipelineState(TypedDict):
    """Shared mutable state threaded through every LangGraph node.

    Fields
    ------
    input_files     Absolute file paths for the three input documents.
                    Keys: 'requirements' (BRD .docx), 'transcript' (.docx),
                    'excel' (source-to-target mapping .xlsx).
    requirements    Serialised RequirementsOutput dict (set by requirements_node).
    schema          Serialised SchemaOutput dict (set by schema_node).
    contract_path   Absolute path to the written ODCS YAML (set by contract_node).
    bundle_path     Absolute path to the written DAB YAML (set by infra_node).
    iteration       Human-review iteration counter (starts at 1, increments on reject).
    status          Pipeline lifecycle marker:
                      running | awaiting_review | approved | rejected | complete | error
    feedback        Human feedback text recorded on rejection.
    error           Exception message if any node raised an unhandled error.
    """

    input_files: Dict[str, str]
    requirements: Optional[Dict[str, Any]]
    schema: Optional[Dict[str, Any]]
    contract_path: Optional[str]
    bundle_path: Optional[str]
    iteration: int
    status: str
    feedback: str
    error: Optional[str]


# ---------------------------------------------------------------------------
# DeltaCheckpointer
# ---------------------------------------------------------------------------


class DeltaCheckpointer(BaseCheckpointSaver):
    """Delta Lake-backed LangGraph checkpointer.

    Persists graph state to two Delta tables via delta-spark:

      checkpoints/pipeline_state_delta
        thread_id, checkpoint_ns, checkpoint_id,
        checkpoint (JSON), metadata (JSON), created_at

      checkpoints/pipeline_writes_delta
        thread_id, checkpoint_ns, checkpoint_id,
        task_id, idx, channel, value (JSON), created_at

    Falls back to an in-memory MemorySaver with a RuntimeWarning if
    delta-spark or PySpark is unavailable, or if the Spark session cannot
    be initialised (e.g. Databricks Community without a running cluster).

    State is NOT persisted across process restarts when the fallback is active.
    """

    def __init__(self) -> None:
        super().__init__()
        self._spark = None
        self._fallback: Optional[MemorySaver] = None
        self._init_spark()

    # ------------------------------------------------------------------
    # Initialisation
    # ------------------------------------------------------------------

    def _init_spark(self) -> None:
        """Try to bring up a local Spark + Delta session; fall back on failure."""
        try:
            from pyspark.sql import SparkSession
            from delta import configure_spark_with_delta_pip

            builder = (
                SparkSession.builder.appName("req2infra-checkpointer")
                .config(
                    "spark.sql.extensions",
                    "io.delta.sql.DeltaSparkSessionExtension",
                )
                .config(
                    "spark.sql.catalog.spark_catalog",
                    "org.apache.spark.sql.delta.catalog.DeltaCatalog",
                )
                .master("local[*]")
            )
            self._spark = configure_spark_with_delta_pip(builder).getOrCreate()
            self._spark.sparkContext.setLogLevel("ERROR")
            _CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
            self._ensure_tables()
            logger.info("DeltaCheckpointer: Delta Lake backend initialised at %s", _CHECKPOINTS_DIR)
        except Exception as exc:  # broad — PySpark/delta not installed, or no JVM
            warnings.warn(
                f"DeltaCheckpointer: delta-spark unavailable ({exc}). "
                "Falling back to in-memory checkpointing (MemorySaver). "
                "State will NOT persist across process restarts.",
                RuntimeWarning,
                stacklevel=2,
            )
            self._fallback = MemorySaver()

    def _ensure_tables(self) -> None:
        """Create Delta tables (DDL) if they do not already exist."""
        self._spark.sql(
            f"""
            CREATE TABLE IF NOT EXISTS delta.`{_DELTA_CHECKPOINTS_TABLE}` (
                thread_id     STRING    NOT NULL,
                checkpoint_ns STRING    NOT NULL,
                checkpoint_id STRING    NOT NULL,
                checkpoint    STRING    NOT NULL,
                metadata      STRING    NOT NULL,
                created_at    TIMESTAMP NOT NULL
            )
            USING DELTA
            """
        )
        self._spark.sql(
            f"""
            CREATE TABLE IF NOT EXISTS delta.`{_DELTA_WRITES_TABLE}` (
                thread_id     STRING    NOT NULL,
                checkpoint_ns STRING    NOT NULL,
                checkpoint_id STRING    NOT NULL,
                task_id       STRING    NOT NULL,
                idx           INT       NOT NULL,
                channel       STRING    NOT NULL,
                value         STRING    NOT NULL,
                created_at    TIMESTAMP NOT NULL
            )
            USING DELTA
            """
        )

    # ------------------------------------------------------------------
    # BaseCheckpointSaver interface
    # ------------------------------------------------------------------

    def get_tuple(self, config: Dict[str, Any]) -> Optional[CheckpointTuple]:
        """Return the most recent (or a specific) checkpoint for a thread."""
        if self._fallback is not None:
            return self._fallback.get_tuple(config)

        try:
            from pyspark.sql import functions as F

            configurable = config.get("configurable", {})
            thread_id = configurable.get("thread_id", "")
            checkpoint_ns = configurable.get("checkpoint_ns", "")
            checkpoint_id = configurable.get("checkpoint_id")

            df = self._spark.read.format("delta").load(_DELTA_CHECKPOINTS_TABLE)
            df = df.filter(
                (F.col("thread_id") == thread_id)
                & (F.col("checkpoint_ns") == checkpoint_ns)
            )
            if checkpoint_id:
                df = df.filter(F.col("checkpoint_id") == checkpoint_id)
            else:
                df = df.orderBy(F.col("created_at").desc()).limit(1)

            rows = df.collect()
            if not rows:
                return None

            row = rows[0]
            checkpoint: Checkpoint = json.loads(row["checkpoint"])
            metadata: CheckpointMetadata = json.loads(row["metadata"])
            pending_writes = self._get_pending_writes(
                thread_id, checkpoint_ns, row["checkpoint_id"]
            )

            parent_id = metadata.get("parents", {}).get("", None)
            parent_config: Optional[Dict[str, Any]] = (
                {
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": parent_id,
                    }
                }
                if parent_id
                else None
            )

            return CheckpointTuple(
                config={
                    "configurable": {
                        "thread_id": thread_id,
                        "checkpoint_ns": checkpoint_ns,
                        "checkpoint_id": row["checkpoint_id"],
                    }
                },
                checkpoint=checkpoint,
                metadata=metadata,
                parent_config=parent_config,
                pending_writes=pending_writes,
            )
        except Exception as exc:
            logger.error("DeltaCheckpointer.get_tuple failed: %s", exc)
            return None

    def _get_pending_writes(
        self, thread_id: str, checkpoint_ns: str, checkpoint_id: str
    ) -> List[Tuple[str, str, Any]]:
        """Return pending writes for a specific checkpoint, ordered by task/idx."""
        try:
            from pyspark.sql import functions as F

            df = self._spark.read.format("delta").load(_DELTA_WRITES_TABLE)
            df = df.filter(
                (F.col("thread_id") == thread_id)
                & (F.col("checkpoint_ns") == checkpoint_ns)
                & (F.col("checkpoint_id") == checkpoint_id)
            ).orderBy("task_id", "idx")

            return [
                (row["task_id"], row["channel"], json.loads(row["value"]))
                for row in df.collect()
            ]
        except Exception:
            return []

    def put(
        self,
        config: Dict[str, Any],
        checkpoint: Checkpoint,
        metadata: CheckpointMetadata,
        new_versions: ChannelVersions,
    ) -> Dict[str, Any]:
        """Persist a checkpoint to the Delta table and return the updated config."""
        if self._fallback is not None:
            return self._fallback.put(config, checkpoint, metadata, new_versions)

        try:
            import datetime
            from pyspark.sql.types import (
                StringType,
                StructField,
                StructType,
                TimestampType,
            )

            configurable = config.get("configurable", {})
            thread_id = configurable.get("thread_id", "")
            checkpoint_ns = configurable.get("checkpoint_ns", "")
            checkpoint_id = checkpoint["id"]

            row = [
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    json.dumps(checkpoint),
                    json.dumps(metadata),
                    datetime.datetime.utcnow(),
                )
            ]

            schema = StructType(
                [
                    StructField("thread_id", StringType(), False),
                    StructField("checkpoint_ns", StringType(), False),
                    StructField("checkpoint_id", StringType(), False),
                    StructField("checkpoint", StringType(), False),
                    StructField("metadata", StringType(), False),
                    StructField("created_at", TimestampType(), False),
                ]
            )

            df = self._spark.createDataFrame(row, schema=schema)
            df.write.format("delta").mode("append").save(_DELTA_CHECKPOINTS_TABLE)

            return {
                "configurable": {
                    "thread_id": thread_id,
                    "checkpoint_ns": checkpoint_ns,
                    "checkpoint_id": checkpoint_id,
                }
            }
        except Exception as exc:
            logger.error("DeltaCheckpointer.put failed: %s", exc)
            return config

    def put_writes(
        self,
        config: Dict[str, Any],
        writes: Sequence[Tuple[str, Any]],
        task_id: str,
    ) -> None:
        """Persist pending channel writes for an in-progress checkpoint."""
        if self._fallback is not None:
            return self._fallback.put_writes(config, writes, task_id)

        if not writes:
            return

        try:
            import datetime
            from pyspark.sql.types import (
                IntegerType,
                StringType,
                StructField,
                StructType,
                TimestampType,
            )

            configurable = config.get("configurable", {})
            thread_id = configurable.get("thread_id", "")
            checkpoint_ns = configurable.get("checkpoint_ns", "")
            checkpoint_id = configurable.get("checkpoint_id", "")
            now = datetime.datetime.utcnow()

            rows = [
                (
                    thread_id,
                    checkpoint_ns,
                    checkpoint_id,
                    task_id,
                    idx,
                    channel,
                    json.dumps(value),
                    now,
                )
                for idx, (channel, value) in enumerate(writes)
            ]

            schema = StructType(
                [
                    StructField("thread_id", StringType(), False),
                    StructField("checkpoint_ns", StringType(), False),
                    StructField("checkpoint_id", StringType(), False),
                    StructField("task_id", StringType(), False),
                    StructField("idx", IntegerType(), False),
                    StructField("channel", StringType(), False),
                    StructField("value", StringType(), False),
                    StructField("created_at", TimestampType(), False),
                ]
            )

            df = self._spark.createDataFrame(rows, schema=schema)
            df.write.format("delta").mode("append").save(_DELTA_WRITES_TABLE)
        except Exception as exc:
            logger.error("DeltaCheckpointer.put_writes failed: %s", exc)

    def list(
        self,
        config: Optional[Dict[str, Any]],
        *,
        filter: Optional[Dict[str, Any]] = None,
        before: Optional[Dict[str, Any]] = None,
        limit: Optional[int] = None,
    ) -> Iterator[CheckpointTuple]:
        """Yield checkpoints for a thread, newest-first, with optional filters."""
        if self._fallback is not None:
            yield from self._fallback.list(
                config, filter=filter, before=before, limit=limit
            )
            return

        try:
            from pyspark.sql import functions as F

            df = self._spark.read.format("delta").load(_DELTA_CHECKPOINTS_TABLE)

            if config is not None:
                configurable = config.get("configurable", {})
                thread_id = configurable.get("thread_id")
                if thread_id:
                    df = df.filter(F.col("thread_id") == thread_id)
                checkpoint_ns = configurable.get("checkpoint_ns")
                if checkpoint_ns is not None:
                    df = df.filter(F.col("checkpoint_ns") == checkpoint_ns)

            if before is not None:
                before_id = before.get("configurable", {}).get("checkpoint_id")
                if before_id:
                    before_ts_rows = (
                        df.filter(F.col("checkpoint_id") == before_id)
                        .select("created_at")
                        .collect()
                    )
                    if before_ts_rows:
                        before_ts = before_ts_rows[0]["created_at"]
                        df = df.filter(F.col("created_at") < before_ts)

            df = df.orderBy(F.col("created_at").desc())

            if limit is not None:
                df = df.limit(limit)

            for row in df.collect():
                checkpoint_data: Checkpoint = json.loads(row["checkpoint"])
                metadata_data: CheckpointMetadata = json.loads(row["metadata"])
                pending_writes = self._get_pending_writes(
                    row["thread_id"], row["checkpoint_ns"], row["checkpoint_id"]
                )
                parent_id = metadata_data.get("parents", {}).get("", None)
                parent_config: Optional[Dict[str, Any]] = (
                    {
                        "configurable": {
                            "thread_id": row["thread_id"],
                            "checkpoint_ns": row["checkpoint_ns"],
                            "checkpoint_id": parent_id,
                        }
                    }
                    if parent_id
                    else None
                )
                yield CheckpointTuple(
                    config={
                        "configurable": {
                            "thread_id": row["thread_id"],
                            "checkpoint_ns": row["checkpoint_ns"],
                            "checkpoint_id": row["checkpoint_id"],
                        }
                    },
                    checkpoint=checkpoint_data,
                    metadata=metadata_data,
                    parent_config=parent_config,
                    pending_writes=pending_writes,
                )
        except Exception as exc:
            logger.error("DeltaCheckpointer.list failed: %s", exc)
            return


# ---------------------------------------------------------------------------
# Graph nodes
# ---------------------------------------------------------------------------


def requirements_node(state: PipelineState) -> Dict[str, Any]:
    """Parse BRD + transcript into a RequirementsOutput via the LLM-backed agent."""
    try:
        input_files = state["input_files"]
        result = parse_requirements(
            docx_path=input_files["requirements"],
            transcript_path=input_files["transcript"],
        )
        return {
            "requirements": result.model_dump(mode="json"),
            "status": "running",
            "error": None,
        }
    except Exception as exc:
        logger.error("requirements_node failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def schema_node(state: PipelineState) -> Dict[str, Any]:
    """Parse the Excel source-to-target mapping deterministically."""
    try:
        result = parse_schema(state["input_files"]["excel"])
        return {
            "schema": result.model_dump(mode="json"),
            "status": "running",
            "error": None,
        }
    except Exception as exc:
        logger.error("schema_node failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def contract_node(state: PipelineState) -> Dict[str, Any]:
    """Merge Requirements + Schema outputs into a versioned ODCS YAML contract."""
    try:
        requirements = RequirementsOutput.model_validate(state["requirements"])
        schema = SchemaOutput.model_validate(state["schema"])
        contract = generate_contract(requirements, schema)
        return {
            "contract_path": contract.contract_path,
            "status": "awaiting_review",
            "error": None,
        }
    except Exception as exc:
        logger.error("contract_node failed: %s", exc)
        return {"status": "error", "error": str(exc)}


def human_review_node(state: PipelineState) -> Dict[str, Any]:
    """Suspend pipeline execution and wait for a human approve/reject decision.

    Uses LangGraph's ``interrupt()`` to pause the graph.  Execution resumes
    when ``resume_pipeline()`` is called with a ``Command(resume=...)``.

    Resume value shape (dict):
        {"decision": "approve" | "reject", "feedback": "<optional text>"}
    """
    contract_path = state.get("contract_path", "")
    iteration = state.get("iteration", 1)

    print(f"\n{'=' * 60}")
    print(f"  HUMAN REVIEW REQUIRED — Iteration {iteration}")
    print(f"{'=' * 60}")
    print(f"  Contract : {contract_path}")
    print(f"\n  Open the ODCS YAML contract above and review it.")
    print(f"  Then resume the pipeline:\n")
    print(f"    # Approve and continue to DAB generation:")
    print(f"    python pipeline.py resume \\")
    print(f"        --thread-id <thread_id> --decision approve")
    print(f"\n    # Reject and trigger a new iteration:")
    print(f"    python pipeline.py resume \\")
    print(f"        --thread-id <thread_id> --decision reject \\")
    print(f'        --feedback "Your feedback here"')
    print(f"\n{'=' * 60}\n")

    # Suspend here — graph checkpoints state; execution resumes when
    # Command(resume={"decision": ..., "feedback": ...}) is received.
    decision_payload: Dict[str, str] = interrupt(
        {
            "contract_path": contract_path,
            "iteration": iteration,
            "prompt": "Approve or reject the ODCS contract? (approve / reject)",
        }
    )

    decision = decision_payload.get("decision", "reject")
    feedback = decision_payload.get("feedback", "")

    if decision == "approve":
        return {"status": "approved", "feedback": feedback, "error": None}

    # Rejected — bump iteration counter and clear the stale contract path so
    # contract_node will write a fresh version on the next loop.
    return {
        "status": "rejected",
        "feedback": feedback,
        "iteration": iteration + 1,
        "contract_path": None,
        "error": None,
    }


def infra_node(state: PipelineState) -> Dict[str, Any]:
    """Render the approved ODCS contract into a Databricks Asset Bundle."""
    try:
        bundle = render_bundle(contract_path=state["contract_path"])
        return {
            "bundle_path": bundle.bundle_path,
            "status": "complete",
            "error": None,
        }
    except Exception as exc:
        logger.error("infra_node failed: %s", exc)
        return {"status": "error", "error": str(exc)}


# ---------------------------------------------------------------------------
# Routing functions
# ---------------------------------------------------------------------------


def _after_requirements(state: PipelineState) -> str:
    """Abort on error; otherwise proceed to schema parsing."""
    return END if state.get("status") == "error" else "schema_node"


def _after_schema(state: PipelineState) -> str:
    """Abort on error; otherwise proceed to contract generation."""
    return END if state.get("status") == "error" else "contract_node"


def _after_contract(state: PipelineState) -> str:
    """Abort on error; otherwise enter the human review gate."""
    return END if state.get("status") == "error" else "human_review_node"


def _after_review(state: PipelineState) -> str:
    """Route based on the human's decision.

    approved → infra_node (DAB generation)
    rejected → requirements_node (new iteration with incremented counter)
    """
    if state.get("status") == "approved":
        return "infra_node"
    return "requirements_node"


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------


def _build_graph(checkpointer: BaseCheckpointSaver) -> Any:
    """Assemble and compile the LangGraph StateGraph."""
    graph = StateGraph(PipelineState)

    graph.add_node("requirements_node", requirements_node)
    graph.add_node("schema_node", schema_node)
    graph.add_node("contract_node", contract_node)
    graph.add_node("human_review_node", human_review_node)
    graph.add_node("infra_node", infra_node)

    graph.add_edge(START, "requirements_node")
    graph.add_conditional_edges("requirements_node", _after_requirements)
    graph.add_conditional_edges("schema_node", _after_schema)
    graph.add_conditional_edges("contract_node", _after_contract)
    graph.add_conditional_edges("human_review_node", _after_review)
    graph.add_edge("infra_node", END)

    return graph.compile(checkpointer=checkpointer)


# ---------------------------------------------------------------------------
# Public entry points
# ---------------------------------------------------------------------------


def run_pipeline(
    input_files: Dict[str, str],
    checkpointer: Optional[BaseCheckpointSaver] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Start a new pipeline run from the three input files.

    Args:
        input_files:  Dict with keys 'requirements' (BRD .docx),
                      'transcript' (.docx), and 'excel' (.xlsx).
                      Values must be absolute path strings.
        checkpointer: LangGraph checkpointer to use.  A ``DeltaCheckpointer``
                      is created automatically if this is omitted.

    Returns:
        ``(thread_id, state)`` tuple.

        If the pipeline suspends at the human review gate,
        ``state["status"]`` will be ``"awaiting_review"`` and the caller
        should invoke ``resume_pipeline(thread_id, decision, feedback)``.

        If the pipeline completes in one shot (no interruption),
        ``state["status"]`` will be ``"complete"``.

    Raises:
        Any exception not originating from an interrupt is re-raised.
    """
    if checkpointer is None:
        checkpointer = DeltaCheckpointer()

    thread_id = str(uuid.uuid4())
    config: Dict[str, Any] = {"configurable": {"thread_id": thread_id}}

    initial_state: PipelineState = {
        "input_files": input_files,
        "requirements": None,
        "schema": None,
        "contract_path": None,
        "bundle_path": None,
        "iteration": 1,
        "status": "running",
        "feedback": "",
        "error": None,
    }

    compiled = _build_graph(checkpointer)

    print(f"\n  Pipeline started.")
    print(f"  Thread ID : {thread_id}\n")

    try:
        result = compiled.invoke(initial_state, config=config)
    except Exception as exc:
        exc_name = type(exc).__name__
        if "interrupt" in exc_name.lower():
            snapshot = compiled.get_state(config)
            state_vals: Dict[str, Any] = (
                dict(snapshot.values) if snapshot is not None else {}
            )
            return thread_id, state_vals
        raise

    # invoke() may return without raising even when interrupted (version-dependent).
    snapshot = compiled.get_state(config)
    if snapshot is not None and snapshot.next:
        return thread_id, dict(snapshot.values)

    return thread_id, result if isinstance(result, dict) else {}


def resume_pipeline(
    thread_id: str,
    decision: str,
    feedback: str = "",
    checkpointer: Optional[BaseCheckpointSaver] = None,
) -> Tuple[str, Dict[str, Any]]:
    """Resume a pipeline that is suspended at the human review gate.

    Args:
        thread_id:    Thread ID returned by ``run_pipeline()``.
        decision:     ``"approve"`` or ``"reject"``.
        feedback:     Optional rejection feedback.  Stored in state and visible
                      to the contract agent on the next iteration.
        checkpointer: Same checkpointer instance used for the original run.
                      A fresh ``DeltaCheckpointer`` is created if omitted —
                      which works because Delta is durable across processes.

    Returns:
        ``(thread_id, state)`` tuple.

        If the contract was rejected and the pipeline has looped back and
        generated a new contract, ``state["status"]`` will again be
        ``"awaiting_review"``.

        If approved and the DAB bundle was generated successfully,
        ``state["status"]`` will be ``"complete"``.
    """
    if checkpointer is None:
        checkpointer = DeltaCheckpointer()

    config: Dict[str, Any] = {"configurable": {"thread_id": thread_id}}
    compiled = _build_graph(checkpointer)

    resume_value: Dict[str, str] = {"decision": decision, "feedback": feedback}

    try:
        result = compiled.invoke(Command(resume=resume_value), config=config)
    except Exception as exc:
        exc_name = type(exc).__name__
        if "interrupt" in exc_name.lower():
            snapshot = compiled.get_state(config)
            state_vals: Dict[str, Any] = (
                dict(snapshot.values) if snapshot is not None else {}
            )
            return thread_id, state_vals
        raise

    snapshot = compiled.get_state(config)
    if snapshot is not None and snapshot.next:
        return thread_id, dict(snapshot.values)

    return thread_id, result if isinstance(result, dict) else {}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def _build_cli() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="pipeline",
        description="req2infra — LangGraph pipeline orchestrator",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
examples:
  # Start a new pipeline run
  python pipeline.py run \\
      --requirements inputs/req2infra_business_requirements.docx \\
      --transcript   inputs/req2infra_teams_transcript.docx \\
      --excel        inputs/req2infra_source_target_mapping_template.xlsx

  # Approve the generated contract
  python pipeline.py resume --thread-id <uuid> --decision approve

  # Reject with feedback (triggers a new iteration)
  python pipeline.py resume --thread-id <uuid> --decision reject \\
      --feedback "Add SLA definition for the gold layer"
        """,
    )

    sub = parser.add_subparsers(dest="command", required=True)

    # ---- run ----
    run_p = sub.add_parser(
        "run",
        help="Start a new pipeline run from the three input files.",
    )
    run_p.add_argument(
        "--requirements",
        required=True,
        metavar="PATH",
        help="Business Requirements Document (.docx)",
    )
    run_p.add_argument(
        "--transcript",
        required=True,
        metavar="PATH",
        help="Stakeholder meeting transcript (.docx)",
    )
    run_p.add_argument(
        "--excel",
        required=True,
        metavar="PATH",
        help="Source-to-target column mapping (.xlsx)",
    )

    # ---- resume ----
    res_p = sub.add_parser(
        "resume",
        help="Resume a suspended pipeline after human contract review.",
    )
    res_p.add_argument(
        "--thread-id",
        required=True,
        metavar="THREAD_ID",
        help="Thread ID printed by the 'run' subcommand.",
    )
    res_p.add_argument(
        "--decision",
        required=True,
        choices=["approve", "reject"],
        help="Your review decision for the ODCS contract.",
    )
    res_p.add_argument(
        "--feedback",
        default="",
        metavar="TEXT",
        help="Rejection feedback (optional; used with --decision reject).",
    )

    return parser


def main() -> None:
    # Parse arguments first — before logging setup or any heavy imports fire —
    # so that argparse errors are reported immediately and cleanly.
    parser = _build_cli()
    args = parser.parse_args(sys.argv[1:])

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s  %(levelname)-8s  %(name)s — %(message)s",
        datefmt="%H:%M:%S",
    )

    # Sanity-check: echo back parsed arguments before running anything.
    print("\n  [CLI] Parsed arguments:")
    print(f"    command : {args.command}")
    if args.command == "run":
        print(f"    --requirements : {args.requirements}")
        print(f"    --transcript   : {args.transcript}")
        print(f"    --excel        : {args.excel}")
    elif args.command == "resume":
        print(f"    --thread-id : {args.thread_id}")
        print(f"    --decision  : {args.decision}")
        print(f"    --feedback  : {args.feedback!r}")
    print()

    if args.command == "run":
        input_files: Dict[str, str] = {
            "requirements": str(Path(args.requirements).resolve()),
            "transcript": str(Path(args.transcript).resolve()),
            "excel": str(Path(args.excel).resolve()),
        }

        thread_id, state = run_pipeline(input_files)
        _print_run_summary(thread_id, state)

    elif args.command == "resume":
        thread_id, state = resume_pipeline(
            thread_id=args.thread_id,
            decision=args.decision,
            feedback=args.feedback,
        )
        _print_resume_summary(thread_id, state)


def _print_run_summary(thread_id: str, state: Dict[str, Any]) -> None:
    status = state.get("status", "unknown")
    print(f"\n  Status    : {status}")
    print(f"  Thread ID : {thread_id}")

    if status == "awaiting_review":
        contract_path = state.get("contract_path", "")
        iteration = state.get("iteration", 1)
        print(f"\n  Contract  : {contract_path}")
        print(f"  Iteration : {iteration}")
        print(f"\n  The pipeline is paused at the human review gate.")
        print(f"  Review the ODCS YAML contract, then:\n")
        print(f"    python pipeline.py resume --thread-id {thread_id} --decision approve")
        print(f"    python pipeline.py resume --thread-id {thread_id} --decision reject --feedback \"...\"\n")

    elif status == "complete":
        print(f"  Bundle    : {state.get('bundle_path', '')}")
        print(f"\n  Pipeline completed. DAB bundle is ready for deployment.\n")

    elif status == "error":
        print(f"  Error     : {state.get('error', 'unknown error')}\n")
        sys.exit(1)


def _print_resume_summary(thread_id: str, state: Dict[str, Any]) -> None:
    status = state.get("status", "unknown")
    print(f"\n  Status    : {status}")
    print(f"  Thread ID : {thread_id}")

    if status == "awaiting_review":
        contract_path = state.get("contract_path", "")
        iteration = state.get("iteration", 1)
        print(f"\n  New contract generated (iteration {iteration}): {contract_path}")
        print(f"\n  Review and resume again:\n")
        print(f"    python pipeline.py resume --thread-id {thread_id} --decision approve")
        print(f"    python pipeline.py resume --thread-id {thread_id} --decision reject --feedback \"...\"\n")

    elif status == "complete":
        print(f"  Bundle    : {state.get('bundle_path', '')}")
        print(f"\n  Pipeline completed. DAB bundle is ready for deployment.\n")

    elif status == "error":
        print(f"  Error     : {state.get('error', 'unknown error')}\n")
        sys.exit(1)


if __name__ == "__main__":
    main()
