from collections.abc import Iterable

import chromadb
from sentence_transformers import SentenceTransformer

from app.config import CHROMA_PATH, EMBEDDING_MODEL


COLLECTION_NAME = "contract_playbook"
COLLECTION_METADATA = {"hnsw:space": "cosine"}
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

embedder = SentenceTransformer(EMBEDDING_MODEL)
chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
collection = chroma_client.get_or_create_collection(
    name=COLLECTION_NAME,
    metadata=COLLECTION_METADATA,
)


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
    existing = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata=COLLECTION_METADATA,
    )
    if existing.count() > 0:
        chroma_client.delete_collection(name=COLLECTION_NAME)
    globals()["collection"] = chroma_client.get_or_create_collection(
        name=COLLECTION_NAME,
        metadata=COLLECTION_METADATA,
    )


def upsert_chunks(chunks: list[dict], batch_size: int = 64) -> int:
    total_tokens = 0
    for batch in batched(chunks, batch_size):
        texts = [chunk["text"] for chunk in batch]
        embeddings, token_count = embed_texts(texts, is_query=False)
        total_tokens += token_count
        collection.upsert(
            ids=[chunk["id"] for chunk in batch],
            documents=texts,
            embeddings=embeddings,
            metadatas=[
                {
                    "source": chunk["source"],
                    "chunk_id": chunk["chunk_id"],
                    "clause_type": chunk["clause_type"],
                }
                for chunk in batch
            ],
        )
    return total_tokens


def retrieve_playbook(query: str, clause_type: str, top_k: int) -> tuple[list[dict], int]:
    vectors, token_count = embed_texts([query], is_query=True)
    result = collection.query(
        query_embeddings=[vectors[0]],
        n_results=top_k,
        where={"clause_type": clause_type} if clause_type != "other" else None,
    )

    documents = result.get("documents", [[]])[0]
    metadatas = result.get("metadatas", [[]])[0]
    distances = result.get("distances", [[]])[0]

    hits = []
    for index, text in enumerate(documents):
        metadata = metadatas[index]
        hits.append(
            {
                "text": text,
                "source": metadata["source"],
                "chunk_id": metadata["chunk_id"],
                "clause_type": metadata["clause_type"],
                "distance": distances[index] if distances else None,
            }
        )
    return hits, token_count
