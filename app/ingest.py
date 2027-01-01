import argparse
import hashlib
import re
from pathlib import Path

from app.store import reset_collection, upsert_chunks


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n")
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def infer_clause_type(path: Path) -> str:
    return path.stem.lower().replace("_", "-")


def chunk_words(text: str, chunk_size: int, overlap: int) -> list[tuple[int, int, str]]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    chunks = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        chunks.append((start, end, " ".join(words[start:end])))
        if end == len(words):
            break
        start = end - overlap
    return chunks


def build_chunks(playbook_dir: Path, chunk_size: int, overlap: int) -> list[dict]:
    chunks = []
    for path in sorted(playbook_dir.glob("*.md")):
        text = clean_text(path.read_text(encoding="utf-8"))
        if not text:
            continue
        clause_type = infer_clause_type(path)
        for chunk_id, (_start, _end, chunk_text) in enumerate(
            chunk_words(text, chunk_size, overlap)
        ):
            digest = hashlib.sha1(f"{path.name}:{chunk_id}:{chunk_text}".encode()).hexdigest()[:12]
            chunks.append(
                {
                    "id": f"{path.name}#{digest}",
                    "source": path.name,
                    "chunk_id": chunk_id,
                    "clause_type": clause_type,
                    "text": chunk_text,
                }
            )
    return chunks


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--playbook-dir", default="data/playbook")
    parser.add_argument("--chunk-size", type=int, default=180)
    parser.add_argument("--overlap", type=int, default=35)
    args = parser.parse_args()

    chunks = build_chunks(Path(args.playbook_dir), args.chunk_size, args.overlap)
    if not chunks:
        raise SystemExit("No playbook chunks found")

    reset_collection()
    tokens = upsert_chunks(chunks)
    print(f"Indexed {len(chunks)} chunks")
    print(f"Embedding tokens: {tokens}")


if __name__ == "__main__":
    main()
