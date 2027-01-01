import re
from collections.abc import Iterable

import chromadb
from rank_bm25 import BM25Okapi
from sentence_transformers import CrossEncoder, SentenceTransformer

from app.config import (
    CANDIDATE_POOL_K,
    CHROMA_PATH,
    DEFAULT_RETRIEVAL_MODE,
    DEFAULT_TOP_K,
    DENSE_MIN_SIMILARITY,
    EMBEDDING_MODEL,
    RERANK_MIN_SCORE,
    RERANKER_MODEL,
    RRF_K,
)


COLLECTION_NAME = "contract_playbook"
COLLECTION_METADATA = {"hnsw:space": "cosine"}
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
VALID_MODES = {"dense", "hybrid", "hybrid_rerank"}

embedder = SentenceTransformer(EMBEDDING_MODEL)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)


def get_collection():
    return chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata=COLLECTION_METADATA,
    )


collection = get_collection()

_reranker: CrossEncoder | None = None
_bm25_cache: dict | None = None


def _tokenize(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def get_reranker() -> CrossEncoder:
    global _reranker
    if _reranker is None:
        _reranker = CrossEncoder(RERANKER_MODEL)
    return _reranker


def _invalidate_bm25_cache() -> None:
    global _bm25_cache
    _bm25_cache = None


def _get_bm25_index(col=None) -> dict:
    global _bm25_cache
    col = col or get_collection()
    cache_key = (str(col.id), col.count())
    if _bm25_cache is not None and _bm25_cache["key"] == cache_key:
        return _bm25_cache

    stored = col.get(include=["documents", "metadatas"])
    ids = stored.get("ids") or []
    documents = stored.get("documents") or []
    metadatas = stored.get("metadatas") or []

    records = []
    tokenized_corpus = []
    for doc_id, text, metadata in zip(ids, documents, metadatas):
        records.append(
            {
                "id": doc_id,
                "text": text,
                "source": metadata["source"],
                "chunk_id": int(metadata["chunk_id"]),
                "clause_type": metadata["clause_type"],
                "section": metadata.get("section", "General"),
            }
        )
        tokenized_corpus.append(_tokenize(text))

    bm25 = BM25Okapi(tokenized_corpus) if tokenized_corpus else None
    _bm25_cache = {"key": cache_key, "records": records, "bm25": bm25}
    return _bm25_cache


def batched(items: list[dict], size: int) -> Iterable[list[dict]]:
    for index in range(0, len(items), size):
        yield items[index : index + size]


def embed_texts(texts: list[str], is_query: bool = False) -> tuple[list[list[float]], int]:
    if not texts:
        return [], 0
    prepared = [f"{BGE_QUERY_PREFIX}{text}" for text in texts] if is_query else texts
    vectors = embedder.encode(prepared, normalize_embeddings=True).tolist()
    return vectors, 0


def reset_collection() -> None:
    existing = get_collection()
    if existing.count() > 0:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    globals()["collection"] = get_collection()
    _invalidate_bm25_cache()


def upsert_chunks(chunks: list[dict], batch_size: int = 64) -> int:
    col = get_collection()
    total_tokens = 0
    for batch in batched(chunks, batch_size):
        texts = [chunk["text"] for chunk in batch]
        embeddings, token_count = embed_texts(texts, is_query=False)
        total_tokens += token_count
        col.upsert(
            ids=[chunk["id"] for chunk in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "clause_type": chunk["clause_type"],
                    "section": chunk.get("section", "General"),
                }
                for chunk in batch
            ],
        )
    _invalidate_bm25_cache()
    return total_tokens


def _dense_search(
    query: str,
    clause_type: str,
    limit: int,
) -> tuple[list[dict], int]:
    col = get_collection()
    index = _get_bm25_index(col)
    scoped_count = sum(
        1
        for rec in index["records"]
        if clause_type == "other" or rec["clause_type"] == clause_type
    )
    if scoped_count == 0:
        return [], 0

    vectors, token_count = embed_texts([query], is_query=True)
    result = col.query(
        query_embeddings=[vectors[0]],
        n_results=min(limit, scoped_count),
        where={"clause_type": clause_type} if clause_type != "other" else None,
        include=["documents", "metadatas", "distances"],
    )

    ids = result.get("ids", [[]])[0]
    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    hits = []
    for doc_id, text, metadata, dist in zip(ids, documents, metadatas, distances):
        similarity = round(1.0 - float(dist), 4)
        hits.append(
            {
                "id": doc_id,
                "text": text,
                "source": metadata["source"],
                "chunk_id": int(metadata["chunk_id"]),
                "clause_type": metadata["clause_type"],
                "section": metadata.get("section", "General"),
                "distance": round(float(dist), 4),
                "dense_score": similarity,
                "bm25_score": 0.0,
                "rrf_score": 0.0,
                "rerank_score": None,
            }
        )
    return hits, token_count


def _bm25_search(query: str, clause_type: str, limit: int) -> list[dict]:
    index = _get_bm25_index()
    bm25 = index["bm25"]
    if bm25 is None:
        return []

    query_tokens = _tokenize(query)
    if not query_tokens:
        return []

    scores = bm25.get_scores(query_tokens)
    scored = []
    for rec, score in zip(index["records"], scores):
        if clause_type != "other" and rec["clause_type"] != clause_type:
            continue
        if score > 0:
            scored.append((float(score), rec))

    scored.sort(key=lambda item: item[0], reverse=True)
    hits = []
    for score, rec in scored[:limit]:
        hits.append(
            {
                **rec,
                "distance": None,
                "dense_score": 0.0,
                "bm25_score": round(score, 4),
                "rrf_score": 0.0,
                "rerank_score": None,
            }
        )
    return hits


def _reciprocal_rank_fusion(
    dense_hits: list[dict],
    bm25_hits: list[dict],
    k: int = RRF_K,
) -> list[dict]:
    fused: dict[str, dict] = {}

    for rank, hit in enumerate(dense_hits, start=1):
        entry = fused.setdefault(hit["id"], {**hit})
        entry["dense_score"] = hit["dense_score"]
        entry["distance"] = hit["distance"]
        entry["rrf_score"] += 1.0 / (k + rank)

    for rank, hit in enumerate(bm25_hits, start=1):
        entry = fused.setdefault(hit["id"], {**hit})
        entry["bm25_score"] = hit["bm25_score"]
        entry["rrf_score"] += 1.0 / (k + rank)

    ranked = list(fused.values())
    for item in ranked:
        item["rrf_score"] = round(item["rrf_score"], 6)
    ranked.sort(key=lambda item: (item["rrf_score"], item["dense_score"]), reverse=True)
    return ranked


def retrieve_playbook(
    query: str,
    clause_type: str,
    top_k: int = DEFAULT_TOP_K,
    mode: str = DEFAULT_RETRIEVAL_MODE,
) -> tuple[list[dict], int]:
    if mode not in VALID_MODES:
        raise ValueError(f"Unsupported retrieval mode: {mode}")

    pool_k = max(top_k, CANDIDATE_POOL_K)
    dense_hits, token_count = _dense_search(query, clause_type, limit=pool_k)
    if not dense_hits:
        return [], token_count

    if mode == "dense":
        gated = [h for h in dense_hits if h["dense_score"] >= DENSE_MIN_SIMILARITY]
        return gated[:top_k], token_count

    bm25_hits = _bm25_search(query, clause_type, limit=pool_k)
    fused = _reciprocal_rank_fusion(dense_hits, bm25_hits, k=RRF_K)

    if mode == "hybrid":
        if max(h["dense_score"] for h in fused) < DENSE_MIN_SIMILARITY:
            return [], token_count
        return fused[:top_k], token_count

    # mode == "hybrid_rerank"
    candidates = fused[:pool_k]
    reranker = get_reranker()
    pairs = [(query, hit["text"]) for hit in candidates]
    scores = reranker.predict(pairs)

    for hit, score in zip(candidates, scores):
        hit["rerank_score"] = round(float(score), 4)

    candidates.sort(key=lambda item: item["rerank_score"], reverse=True)
    gated = [h for h in candidates if h["rerank_score"] >= RERANK_MIN_SCORE]
    return gated[:top_k], token_count
