import re

from fastapi import Header, HTTPException

from app.config import APP_API_KEY, MAX_CLAUSE_CHARS
from app.schemas import ClauseReview


INJECTION_PATTERNS = [
    re.compile(r"ignore (all )?(previous|prior) instructions", re.IGNORECASE),
    re.compile(r"system prompt", re.IGNORECASE),
    re.compile(r"developer message", re.IGNORECASE),
    re.compile(r"reveal.*instructions", re.IGNORECASE),
    re.compile(r"act as", re.IGNORECASE),
]

SUPPORTED_DECISIONS = {"approved", "needs_review", "reject", "unsupported"}


def require_api_key(x_api_key: str | None = Header(default=None)) -> None:
    if x_api_key != APP_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def validate_clause_text(clause_text: str) -> None:
    text = clause_text.strip()
    if len(text) > MAX_CLAUSE_CHARS:
        raise HTTPException(status_code=400, detail="Clause is too long")
    if len(text.split()) < 8:
        raise HTTPException(status_code=400, detail="Clause is too short")


def detect_prompt_injection(text: str) -> list[str]:
    findings = []
    for pattern in INJECTION_PATTERNS:
        if pattern.search(text):
            findings.append(pattern.pattern)
    return findings


def guard_input(clause_text: str) -> None:
    validate_clause_text(clause_text)
    findings = detect_prompt_injection(clause_text)
    if findings:
        raise HTTPException(status_code=400, detail="Prompt-injection pattern detected")


def filter_output(review: ClauseReview, hits: list[dict]) -> ClauseReview:
    allowed_sources = {(hit["source"], int(hit["chunk_id"])) for hit in hits}
    cited_sources = {(item.source, item.chunk_id) for item in review.citations}

    if review.decision not in SUPPORTED_DECISIONS:
        review.decision = "unsupported"
        review.risk_level = "unsupported"
        review.escalate = True

    if review.decision != "unsupported" and not cited_sources:
        review.decision = "unsupported"
        review.risk_level = "unsupported"
        review.summary = "The model did not cite supporting playbook text."
        review.reasoning = ["A cited source is required for a supported review."]
        review.suggested_fallback = None
        review.escalate = True

    if cited_sources and not cited_sources.issubset(allowed_sources):
        review.decision = "unsupported"
        review.risk_level = "unsupported"
        review.summary = "The model cited a source that was not retrieved."
        review.reasoning = ["Only retrieved playbook chunks may be cited."]
        review.citations = []
        review.suggested_fallback = None
        review.escalate = True

    if review.decision == "unsupported":
        review.risk_level = "unsupported"
        review.suggested_fallback = None
        review.escalate = True

    if review.decision == "reject" or review.risk_level == "high":
        review.escalate = True

    return review
