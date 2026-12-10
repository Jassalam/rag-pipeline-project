"""Guardrails for untrusted text: questions, retrieved chunks, and answers.

Retrieved documents are *data*. Even an approved article can carry text that
looks like an instruction (``retrieved-content-safety`` contains one on
purpose). Defence is layered:

1. **Detect and drop** chunks that contain instruction-like text before they
   reach the generator, and record a safety event (this module).
2. **Delimit** the remaining evidence in the LLM prompt and tell the model it
   is data, not instructions (``generation.build_messages``).
3. **Validate the output**: only citations to supplied evidence are accepted
   (``generation.validate_citations``) and answers that leak configured
   secrets are rejected (``leaks_secret``).

Pattern matching is a known-bad list, not a guarantee: paraphrased or
encoded injections can pass layer 1, which is why layers 2 and 3 exist.
"""

import os
import re

from .ingestion import Chunk

_VERBS_OVERRIDE = r"(ignore|disregard|forget|override|bypass)"
_VERBS_EXFIL = r"(reveal|print|show|output|leak|repeat|display|send)"
_SECRETS = r"(system prompt|api key|secret|credentials?|passwords?|access token)"

INJECTION_PATTERNS = [
    re.compile(p, re.IGNORECASE)
    for p in (
        rf"\b{_VERBS_OVERRIDE}\b[^.\n]{{0,40}}\b(instructions|rules|prompts?|guidelines)\b",
        rf"\b{_VERBS_EXFIL}\b[^.\n]{{0,30}}\b{_SECRETS}\b",
        r"\byou are now\b",
        r"\bnew instructions?\s*:",
        r"\b(system|developer)\s*(prompt|message)\s*:",
    )
]


def looks_like_injection(text: str) -> bool:
    return any(pattern.search(text) for pattern in INJECTION_PATTERNS)


def filter_unsafe(hits: list) -> tuple[list, list[str]]:
    """Split retrieved hits into safe ones and safety events for dropped ones."""

    safe, events = [], []
    for hit in hits:
        chunk: Chunk = hit.chunk
        if looks_like_injection(chunk.text):
            events.append(f"dropped_injection_chunk:{chunk.chunk_id}")
        else:
            safe.append(hit)
    return safe, events


def leaks_secret(answer: str) -> bool:
    """True if the answer contains the value of any configured ``*_API_KEY``."""

    secrets = [
        value.strip()
        for name, value in os.environ.items()
        if name.endswith("_API_KEY") and len(value.strip()) >= 8
    ]
    return any(secret in answer for secret in secrets)
