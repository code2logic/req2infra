# ODCS YAML Schema Reference

Documents the Open Data Contract Standard (ODCS) schema used by the Contract Agent.
Covers all required and optional fields, allowed values, and validation rules enforced
by Pydantic at every pipeline stage boundary.

## Top-level fields

| Field        | Type   | Required | Description |
|--------------|--------|----------|-------------|
| version      | string | yes      | Semantic version of this contract iteration |
| name         | string | yes      | Human-readable contract / dataset name |
| deployment   | object | yes      | Target environment and compute strategy |
| schema       | list   | yes      | Column definitions produced by the Schema Agent |
| requirements | object | yes      | Business intent, SLAs, PII flags from the Requirements Agent |
