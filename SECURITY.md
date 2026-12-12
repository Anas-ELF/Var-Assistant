# Security

To report a vulnerability, please use GitHub's private reporting (Security tab, "Report a vulnerability") instead of a public issue.

## What is protected

- **Gemini quota**: the web app listens on 127.0.0.1. A public link needs `VAR_SHARE=1` plus a login (`VAR_APP_USER`, `VAR_APP_PASSWORD`). The queue is limited and Gradio's API is closed.
- **Input**: 10 to 1000 characters, control characters removed.
- **Prompt injection**: the incident is placed inside `<incident>` tags it cannot close, and every answer goes through the Python verifier. This reduces the risk but cannot remove it, so the tool must not be used for real decisions.
- **Output**: the model's rationale is shown as plain text, never rendered as Markdown or HTML. Errors shown to users are generic.
- **Secrets and data**: the API key is read from the environment or `.env` (ignored by git). The cache keeps answers, not prompts. Gradio analytics are turned off.

## Known issue

`orjson` 3.13.0, installed with Gradio, has four advisories (PYSEC-2026-4403 to 4406) with no fixed version yet (checked 2026-12-12). Gradio is only in `requirements-app.txt`, so the base install is not affected. CI ignores these four IDs only, and Dependabot will open the update when a fix is released.
