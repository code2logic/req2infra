# Infrastructure Agent
# Reads an approved ODCS YAML contract from /contracts.
# Renders Jinja2 templates from /templates into a Databricks Asset Bundle (DAB).
# Rendering path is determined by the deployment_target flag in the contract.
# Output: a ready-to-deploy DAB directory — no deployment is triggered automatically.
