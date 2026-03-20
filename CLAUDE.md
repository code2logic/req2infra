# req2infra

## Vision
AI-powered platform that automates a data project from concept to deployed
Databricks infrastructure. Human provides requirements — platform produces
a working, deployed data application.

## Core Pipeline
```
Inputs (transcript / Word docs / Excel mapping)
        ↓
Requirements Agent  → extracts intent, entities, SLAs, PII classification
Schema Agent        → parses Excel mappings + LLM interprets ambiguity
Contract Agent      → generates versioned ODCS YAML
        ↓
Human Review Loop   → BA updates inputs OR tech team approves YAML via CLI
        ↓
Infrastructure Agent → ODCS YAML + Jinja2 → Databricks Asset Bundle
        ↓
Deployment          → DAB → Databricks
```

## Agents
- **Requirements Agent** — processes transcripts and Word docs, extracts
  business intent, entities, SLAs, refresh frequency, PII classification
- **Schema Agent** — deterministic Excel parsing (openpyxl/pandas) + LLM
  interpretation of ambiguous transformation logic and missing types
- **Contract Agent** — combines Requirements + Schema output, produces and
  versions ODCS YAML, enforces Pydantic schema validation at every stage
- **Infrastructure Agent** — renders ODCS YAML through Jinja2 templates into
  Databricks Asset Bundle YAML, respects deployment_target flag

## Human-in-the-Loop Model
- BA updates Excel/Word/transcript files and re-triggers pipeline
- Tech team reviews generated ODCS YAML via CLI or file
- Approve → pipeline proceeds to DAB generation
- Reject  → feedback logged, BA updates inputs, new iteration generated
- Every iteration of ODCS YAML is versioned via Git

## Tech Stack
- **LangGraph**        — agent orchestration, state management, human-in-loop
- **Gemini API**       — LLM layer (swappable via config, never hardcoded)
- **FastAPI**          — API layer (scaffolded from day 1, built incrementally)
- **Pydantic**         — ODCS schema validation at every pipeline stage
- **openpyxl/pandas**  — Excel parsing (local, deterministic, no Spark needed)
- **Jinja2**           — DAB template rendering (deterministic)
- **Git**              — versioning every ODCS YAML iteration
- **PySpark**          — inside generated DAB notebooks/pipelines only

## Deployment Target Strategy
Controlled via `deployment_target` flag in ODCS YAML:
```yaml
deployment:
  target: community        # or: enterprise
  compute: single_node     # or: job_cluster, serverless
  workflow: notebook       # or: dlt, job
```

- **Short term** — Delta Lake tables + Notebooks (Databricks Community)
- **Long term**  — Full Jobs + Workflows + Unity Catalog tagging in DAB

Same Jinja2 template, different rendering path. Zero rework when graduating
from Community to enterprise workspace.

## Architecture Principles
- **LLM for interpretation. Deterministic code for transformation.
  LangGraph for orchestration.**
- LLM is never used where deterministic code is sufficient
- Every pipeline stage is independently testable
- LLM layer is swappable via config — never import a specific LLM directly
- Pydantic validates all data at stage boundaries — no silent bad data
- Spec-first — no infrastructure generated without an approved ODCS YAML
- Human approval gate is mandatory before any deployment step
- pandas for local/small data. PySpark inside Databricks only.

## Project Structure
```
/agents          → one file per agent (requirements, schema, contract, infra)
/contracts       → versioned ODCS YAML output (git-tracked)
/templates       → Jinja2 templates for Databricks Asset Bundles
/inputs          → sample transcripts, Word docs, Excel mapping files
/api             → FastAPI entry points
/tests           → unit and integration tests per agent
/docs            → architecture decisions, ODCS schema reference
CLAUDE.md        → this file
.env.example     → all required environment variables documented
```

## Environment Variables
All secrets and config via environment variables. Never hardcoded.
```
LLM_PROVIDER=gemini          # gemini | claude | openai
LLM_MODEL=gemini-1.5-flash
GEMINI_API_KEY=
DATABRICKS_HOST=
DATABRICKS_TOKEN=
DEPLOYMENT_TARGET=community  # community | enterprise
```

## Current Status
Phase 1 — Core loop only
Target: working end-to-end demo on Databricks Community edition
LLM: Gemini API (free tier)

## Owner
Vijay Prakash Mishra — Senior Data Engineer
