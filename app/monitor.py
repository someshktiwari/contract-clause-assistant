import json
import logging
import time

from app.config import CHAT_INPUT_COST_PER_1K, CHAT_OUTPUT_COST_PER_1K, EMBED_COST_PER_1K


logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("contract-clause-assistant")


def now_ms() -> int:
    return int(time.time() * 1000)


def estimate_cost(
    embedding_tokens: int,
    prompt_tokens: int,
    completion_tokens: int,
) -> float:
    return round(
        (embedding_tokens / 1000) * EMBED_COST_PER_1K
        + (prompt_tokens / 1000) * CHAT_INPUT_COST_PER_1K
        + (completion_tokens / 1000) * CHAT_OUTPUT_COST_PER_1K,
        6,
    )


def log_event(event: str, payload: dict) -> None:
    record = {"event": event, **payload}
    logger.info(json.dumps(record, sort_keys=True))
