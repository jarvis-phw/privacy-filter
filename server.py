"""
Privacy Filter Server — HIPAA-compliant de-identification using OpenAI's Privacy Filter model.

Runs locally as an HTTP service. PHI never leaves the machine.
The model strips PII/PHI and returns de-identified text with a replacement map
so results can be re-identified after cloud LLM processing.

Uses: openai/privacy-filter (1.5B params, Apache-2.0, token-classification)
"""

import json
import os
import re
import sys
import hashlib
from datetime import datetime, date
from http.server import HTTPServer, BaseHTTPRequestHandler
from typing import Optional

# --- Model loading (lazy, on first request) ---

_pipeline = None

def get_pipeline():
    global _pipeline
    if _pipeline is None:
        print("[privacy-filter] Loading openai/privacy-filter model...", flush=True)
        from transformers import pipeline as hf_pipeline
        _pipeline = hf_pipeline(
            "token-classification",
            model="openai/privacy-filter",
            aggregation_strategy="simple",
            trust_remote_code=True,
        )
        print("[privacy-filter] Model loaded.", flush=True)
    return _pipeline


# --- HIPAA Safe Harbor: 18 identifiers regex safety net ---

SAFETY_PATTERNS = [
    # SSN
    (r"\b\d{3}-\d{2}-\d{4}\b", "SSN"),
    # Phone numbers (US)
    (r"\b(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b", "PHONE"),
    # Email
    (r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b", "EMAIL"),
    # MRN patterns (common formats)
    (r"\bMRN[:\s#]*\d{4,12}\b", "MRN"),
    # NPI (10-digit National Provider Identifier)
    (r"\bNPI[:\s#]*\d{10}\b", "NPI"),
    # IP addresses
    (r"\b\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}\b", "IP_ADDRESS"),
    # URLs
    (r"https?://\S+", "URL"),
]

COMPILED_SAFETY = [(re.compile(p, re.IGNORECASE), label) for p, label in SAFETY_PATTERNS]


def compute_age(dob_str: str) -> Optional[int]:
    """Convert DOB string to age. Supports MM/DD/YYYY, YYYY-MM-DD, etc."""
    for fmt in ("%m/%d/%Y", "%Y-%m-%d", "%m-%d-%Y", "%d/%m/%Y", "%Y/%m/%d"):
        try:
            dob = datetime.strptime(dob_str, fmt).date()
            today = date.today()
            age = today.year - dob.year - ((today.month, today.day) < (dob.month, dob.day))
            return age
        except ValueError:
            continue
    return None


def deidentify(text: str, dob: Optional[str] = None, patient_age: Optional[int] = None) -> dict:
    """
    De-identify text using the OpenAI Privacy Filter model + regex safety net.

    Returns:
        {
            "deidentified_text": "...",
            "replacements": [{"original": "...", "replacement": "...", "type": "...", "score": float}],
            "age": int or null,
            "warnings": ["..."]
        }
    """
    pipe = get_pipeline()
    warnings = []

    # Step 1: Run the model
    model_results = pipe(text)

    # Build raw spans from model detections
    raw_spans = []
    for r in model_results:
        raw_spans.append({
            "start": r["start"],
            "end": r["end"],
            "type": r["entity_group"],
            "score": round(r["score"], 4),
            "source": "model",
        })

    # Merge adjacent/overlapping spans — same type merges always,
    # different types merge if gap between them is <= 3 chars (label fragments like "PI ")
    raw_spans.sort(key=lambda s: s["start"])
    merged = []
    for span in raw_spans:
        if merged:
            prev = merged[-1]
            gap = span["start"] - prev["end"]
            same_type = span["type"] == prev["type"]
            if same_type and gap <= 1:
                prev["end"] = max(prev["end"], span["end"])
                prev["score"] = min(prev["score"], span["score"])
                continue
            elif gap >= 0 and gap <= 3:
                # Small gap between different entity types — merge to avoid fragments
                prev["end"] = max(prev["end"], span["end"])
                prev["score"] = min(prev["score"], span["score"])
                continue
        merged.append(dict(span))

    # Step 2: Regex safety net — catch anything the model missed
    for pattern, label in COMPILED_SAFETY:
        for match in pattern.finditer(text):
            start, end = match.start(), match.end()
            # Skip if already covered by a merged model span
            already_covered = any(
                s["start"] <= start and s["end"] >= end
                for s in merged
            )
            if not already_covered:
                # Check if regex span overlaps with any model span — if so, skip
                overlaps = any(
                    s["start"] < end and s["end"] > start
                    for s in merged
                )
                if not overlaps:
                    merged.append({
                        "start": start,
                        "end": end,
                        "type": label,
                        "score": 1.0,
                        "source": "regex_safety_net",
                    })
                    warnings.append(f"Regex caught '{label}' missed by model: {text[start:end]}")

    # Sort by position descending for safe replacement
    merged.sort(key=lambda r: r["start"], reverse=True)

    # Step 3: Build de-identified text with placeholders
    result_text = text
    output_replacements = []
    counters = {}

    for span in merged:
        original = text[span["start"]:span["end"]]
        pii_type = span["type"].upper()
        counters[pii_type] = counters.get(pii_type, 0) + 1
        placeholder = f"[{pii_type}_{counters[pii_type]}]"
        result_text = result_text[:span["start"]] + placeholder + result_text[span["end"]:]
        output_replacements.append({
            "original": original,
            "replacement": placeholder,
            "type": span["type"],
            "score": span["score"],
            "source": span["source"],
        })

    # Step 4: DOB → age conversion
    age = patient_age
    if dob and not age:
        age = compute_age(dob)
    if age is not None:
        # Cap at 90+ per HIPAA Safe Harbor
        if age >= 90:
            age_str = "90+"
            warnings.append("Age capped at 90+ per HIPAA Safe Harbor §164.514(b)")
        else:
            age_str = str(age)
        # If DOB was in the text, it's already replaced by the model.
        # Add age context note.
        result_text = f"[Patient age: {age_str}] " + result_text

    # Step 5: Date scrubbing — keep year only for any remaining dates
    # Match dates like 03/15/2026, March 15 2026, 2026-03-15
    date_pattern = re.compile(
        r"\b(?:(?:Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)[a-z]*\.?\s+\d{1,2},?\s+(\d{4}))"
        r"|\b(\d{1,2}[/-]\d{1,2}[/-](\d{4}))\b"
        r"|\b((\d{4})[/-]\d{1,2}[/-]\d{1,2})\b",
        re.IGNORECASE
    )
    def date_to_year(m):
        # Extract year from whichever group matched
        full = m.group(0)
        year_match = re.search(r"\b(19|20)\d{2}\b", full)
        if year_match:
            return f"[DATE_{year_match.group(0)}]"
        return "[DATE_REDACTED]"

    result_text = date_pattern.sub(date_to_year, result_text)

    return {
        "deidentified_text": result_text.strip(),
        "replacements": list(reversed(output_replacements)),
        "age": age,
        "warnings": warnings,
    }


# --- HTTP Server ---

class PrivacyFilterHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        print(f"[privacy-filter] {format % args}", flush=True)

    def _send_json(self, data, status=200):
        body = json.dumps(data, indent=2).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/health":
            self._send_json({"status": "ok", "model": "openai/privacy-filter", "loaded": _pipeline is not None})
        else:
            self._send_json({"error": "Not found"}, 404)

    def do_POST(self):
        if self.path == "/deidentify":
            length = int(self.headers.get("Content-Length", 0))
            body = json.loads(self.rfile.read(length)) if length else {}

            text = body.get("text", "")
            if not text:
                self._send_json({"error": "Missing 'text' field"}, 400)
                return

            dob = body.get("dob")
            patient_age = body.get("age")

            try:
                result = deidentify(text, dob=dob, patient_age=patient_age)
                self._send_json(result)
            except Exception as e:
                self._send_json({"error": str(e)}, 500)
        else:
            self._send_json({"error": "Not found"}, 404)


def main():
    port = int(os.environ.get("PRIVACY_FILTER_PORT", "9378"))
    # Pre-load the model
    print(f"[privacy-filter] Starting server on port {port}...", flush=True)
    get_pipeline()
    server = HTTPServer(("127.0.0.1", port), PrivacyFilterHandler)
    print(f"[privacy-filter] Server ready on http://localhost:{port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
