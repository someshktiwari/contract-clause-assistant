import time
import uuid

from fastapi import Depends, FastAPI, HTTPException
from openai import (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    OpenAI,
    RateLimitError,
)
from tenacity import (
    retry,
    retry_if_exception_type,
    stop_after_attempt,
    wait_exponential,
)

from app.config import (
    CHAT_MODEL,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    LLM_API_KEY,
    LLM_BASE_URL,
    REQUEST_BUDGET_USD,
)
from app.monitor import estimate_cost, log_event
from app.prompts import build_review_messages
from app.safety import filter_output, guard_input, require_api_key
from app.schemas import ClauseReview, ReviewRequest, ReviewResponse
from app.store import retrieve_playbook


app = FastAPI(title="Contract Clause Assistant")

# Disable SDK-level retries so tenacity owns the exact retry budget.
llm_client = OpenAI(
    api_key=LLM_API_KEY,
    base_url=LLM_BASE_URL,
    timeout=20.0,
    max_retries=0,
)

RETRYABLE_ERRORS = (
    APIConnectionError,
    APITimeoutError,
    InternalServerError,
    RateLimitError,
)


@retry(
    retry=retry_if_exception_type(RETRYABLE_ERRORS),
    wait=wait_exponential(multiplier=1, min=1, max=8),
    stop=stop_after_attempt(3),
    reraise=True,
)
def call_llm(messages: list[dict]):
    return llm_client.chat.completions.parse(
        model=CHAT_MODEL,
        messages=messages,
        response_format=ClauseReview,
    )


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/review", response_model=ReviewResponse)
def review_clause(
    request: ReviewRequest,
    _auth: None = Depends(require_api_key),
) -> ReviewResponse:
    request_id = f"req_{uuid.uuid4().hex[:12]}"
    retrieval_mode = request.retrieval_mode or DEFAULT_RETRIEVAL_MODE
    started = time.perf_counter()

    guard_input(request.clause_text)
    hits, embedding_tokens = retrieve_playbook(
        query=f"{request.clause_type}\n{request.clause_text}",
        clause_type=request.clause_type,
        top_k=DEFAULT_TOP_K,
        mode=retrieval_mode,
    )

    if not hits:
        latency_ms = int((time.perf_counter() - started) * 1000)
        cost = estimate_cost(embedding_tokens, 0, 0)
        log_event(
            "review",
            {
                "request_id": request_id,
                "user_id": request.user_id,
                "clause_type": request.clause_type,
                "retrieval_mode": retrieval_mode,
                "decision": "unsupported",
                "pre_llm_abstain": True,
                "latency_ms": latency_ms,
                "estimated_cost_usd": cost,
                "retrieval_hits": 0,
            },
        )
        return ReviewResponse(
            request_id=request_id,
            retrieval_mode=retrieval_mode,
            clause_type=request.clause_type,
            risk_level="unsupported",
            decision="unsupported",
            summary="No relevant playbook guidance was retrieved.",
            reasoning=["The system needs playbook evidence before giving a review."],
            citations=[],
            suggested_fallback=None,
            escalate=True,
            latency_ms=latency_ms,
            prompt_tokens=0,
            completion_tokens=0,
            estimated_cost_usd=cost,
        )

    messages = build_review_messages(request.clause_text, request.clause_type, hits)
    try:
        response = call_llm(messages)
    except RETRYABLE_ERRORS as exc:
        log_event(
            "llm_upstream_error",
            {"request_id": request_id, "error": str(exc)},
        )
        raise HTTPException(
            status_code=503,
            detail="Upstream LLM provider temporarily unavailable",
        ) from exc
    except Exception as exc:
        log_event(
            "invalid_review_json",
            {"request_id": request_id, "error": str(exc)},
        )
        raise HTTPException(status_code=502, detail="Model returned invalid review JSON") from exc

    review = response.choices[0].message.parsed
    if review is None:
        raw = response.choices[0].message.content or "{}"
        try:
            review = ClauseReview.model_validate_json(raw)
        except Exception as exc:
            log_event(
                "invalid_review_json",
                {"request_id": request_id, "raw": raw, "error": str(exc)},
            )
            raise HTTPException(status_code=502, detail="Model returned invalid review JSON") from exc

    review = filter_output(review, hits)
    usage = response.usage
    prompt_tokens = usage.prompt_tokens if usage else 0
    completion_tokens = usage.completion_tokens if usage else 0
    cost = estimate_cost(embedding_tokens, prompt_tokens, completion_tokens)
    if cost > REQUEST_BUDGET_USD:
        review.escalate = True
        review.reasoning.append("The request exceeded the configured cost budget.")

    latency_ms = int((time.perf_counter() - started) * 1000)
    log_event(
        "review",
        {
            "request_id": request_id,
            "user_id": request.user_id,
            "clause_type": request.clause_type,
            "retrieval_mode": retrieval_mode,
            "decision": review.decision,
            "risk_level": review.risk_level,
            "pre_llm_abstain": False,
            "latency_ms": latency_ms,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "embedding_tokens": embedding_tokens,
            "estimated_cost_usd": cost,
            "retrieval_hits": len(hits),
            "top_dense_score": hits[0].get("dense_score"),
            "top_rerank_score": hits[0].get("rerank_score"),
            "sources": [f"{hit['source']}#chunk-{hit['chunk_id']}" for hit in hits],
        },
    )

    return ReviewResponse(
        request_id=request_id,
        retrieval_mode=retrieval_mode,
        **review.model_dump(),
        latency_ms=latency_ms,
        prompt_tokens=prompt_tokens,
        completion_tokens=completion_tokens,
        estimated_cost_usd=cost,
    )
