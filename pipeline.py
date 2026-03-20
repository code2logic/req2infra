# pipeline.py — LangGraph orchestration entry point
#
# This file defines the top-level StateGraph that wires all four agents together
# and inserts human-in-the-loop interrupt gates between pipeline stages.
#
# Execution order:
#
#   1. requirements_node  — runs RequirementsAgent on transcript / Word doc inputs
#   2. schema_node        — runs SchemaAgent on Excel mapping inputs
#   3. contract_node      — merges outputs, generates + validates ODCS YAML, writes to /contracts
#   4. [HUMAN GATE]       — pipeline suspends; BA or tech team approves / rejects via CLI or API
#                           • Approve → advance to infra_node
#                           • Reject  → log feedback, loop back to requirements_node
#   5. infra_node         — renders approved ODCS YAML through Jinja2 templates → DAB output
#
# LangGraph concepts used:
#   - StateGraph          — defines nodes and edges
#   - interrupt_before    — suspends graph execution for human review at the contract gate
#   - Checkpointer        — persists state between suspend / resume cycles (e.g. SqliteSaver)
#   - Conditional edges   — route approve / reject decisions back into the graph
#
# LLM provider is loaded from environment variables (LLM_PROVIDER, LLM_MODEL).
# Never import a specific LLM client directly — use the shared provider factory.
#
# Entry points:
#   CLI  : python pipeline.py --transcript inputs/x.txt --excel inputs/x.xlsx
#   API  : invoked by api/routes/pipeline.py via background task
