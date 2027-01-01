from typing import Literal

from pydantic import BaseModel, Field


ClauseType = Literal[
    "confidentiality",
    "data-processing",
    "liability",
    "renewal",
    "termination",
    "other",
]

RiskLevel = Literal["low", "medium", "high", "unsupported"]
Decision = Literal["approved", "needs_review", "reject", "unsupported"]
RetrievalMode = Literal["dense", "hybrid", "hybrid_rerank"]


class ReviewRequest(BaseModel):
    clause_text: str = Field(min_length=20, max_length=6000)
    clause_type: ClauseType
    vendor_name: str | None = Field(default=None, max_length=120)
    user_id: str = Field(min_length=3, max_length=120)
    retrieval_mode: RetrievalMode | None = None


class Citation(BaseModel):
    source: str
    chunk_id: int


class ClauseReview(BaseModel):
    clause_type: ClauseType
    risk_level: RiskLevel
    decision: Decision
    summary: str
    reasoning: list[str]
    citations: list[Citation]
    suggested_fallback: str | None = None
    escalate: bool


class ReviewResponse(ClauseReview):
    request_id: str
    retrieval_mode: RetrievalMode
    latency_ms: int
    prompt_tokens: int
    completion_tokens: int
    estimated_cost_usd: float
