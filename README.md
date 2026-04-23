# Privacy Filter — OpenClaw Plugin

HIPAA-compliant de-identification for AI agents using [OpenAI's Privacy Filter](https://huggingface.co/openai/privacy-filter) model (1.5B params, Apache-2.0).

Strips PII/PHI from clinical text **locally** before sending to cloud LLMs. Data never leaves the machine.

## What it does

- Runs the OpenAI Privacy Filter model locally as an HTTP service
- Registers a `deidentify` MCP tool that any OpenClaw agent can call
- Merges model detections with a regex safety net for HIPAA's 18 identifiers
- Converts DOB → age (capped at 90+ per HIPAA Safe Harbor §164.514(b))
- Returns de-identified text + replacement map for re-identification

## Why it matters

When patient data is properly de-identified before leaving your infrastructure, the receiving service (Claude, GPT, Gemini, etc.) never handles PHI — meaning no BAA is required for that traffic.

## Requirements

- [uv](https://docs.astral.sh/uv/) (Python package manager)
- Python 3.10+
- ~1.5GB disk for model weights (downloaded on first run)
- [OpenClaw](https://github.com/jo-inc/openclaw) gateway

## Installation

1. Clone into your OpenClaw extensions directory:

```bash
cd ~/.openclaw/extensions
git clone https://github.com/jarvis-phw/privacy-filter.git
```

2. Add to `openclaw.json`:

```json
{
  "plugins": {
    "allow": ["privacy-filter"],
    "entries": {
      "privacy-filter": {
        "enabled": true,
        "config": {
          "port": 9378,
          "autoStart": true
        }
      }
    }
  }
}
```

3. Restart the gateway. The model loads on first request (~10s), then sub-second.

## Usage

Any agent can call the `deidentify` tool:

```
deidentify({
  text: "Patient John Smith, DOB 03/15/1978, MRN 12345678...",
  dob: "03/15/1978"  // optional — converts to age
})
```

Returns:

```json
{
  "deidentified_text": "[Patient age: 46] Patient [PRIVATE_PERSON], DOB [PRIVATE_DATE]...",
  "replacements": [...],
  "age": 46,
  "warnings": []
}
```

## What it catches

| Type | Examples |
|------|----------|
| Names | Patient names, provider names |
| DOB/Dates | Dates of birth, encounter dates |
| MRN | Medical record numbers |
| NPI | National Provider Identifiers |
| SSN | Social Security Numbers |
| Phone | Phone numbers |
| Email | Email addresses |
| Account numbers | Insurance IDs, other identifiers |

Clinical measurements (T-scores, BMI, A1c, lab values) are correctly preserved — no false positives.

## Configuration

| Option | Default | Description |
|--------|---------|-------------|
| `port` | `9378` | HTTP server port |
| `autoStart` | `true` | Start server automatically with the gateway |

## Standalone server

You can also run the server standalone without OpenClaw:

```bash
uv run --python 3.11 --with "transformers[torch]" --with torch python3 server.py
```

Then call it directly:

```bash
curl -X POST http://localhost:9378/deidentify \
  -H "Content-Type: application/json" \
  -d '{"text": "Patient John Smith, DOB 03/15/1978", "dob": "03/15/1978"}'
```

## License

MIT
