# Contract Agent
# Merges RequirementsOutput + SchemaOutput into a versioned ODCS YAML contract.
# Enforces Pydantic schema validation before writing to /contracts.
# Triggers the human review loop — pipeline halts until the contract is approved.
