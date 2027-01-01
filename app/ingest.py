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


def split_words(text: str, chunk_size: int, overlap: int) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    words = text.split()
    if not words:
        return []
    if len(words) <= chunk_size:
        return [text.strip()]

    parts = []
    start = 0
    while start < len(words):
        end = min(start + chunk_size, len(words))
        parts.append(" ".join(words[start:end]))
        if end == len(words):
            break
        start = end - overlap
    return parts


def split_markdown_sections(text: str) -> tuple[str, list[tuple[str, str]]]:
    doc_title = ""
    sections: list[tuple[str, str]] = []
    current_heading = "General"
    buffer: list[str] = []

    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("# ") and not doc_title:
            doc_title = stripped[2:].strip()
            continue
        if stripped.startswith("## "):
            body = "\n".join(buffer).strip()
            if body:
                sections.append((current_heading, body))
            current_heading = stripped[3:].strip()
            buffer = []
            continue
        buffer.append(line)

    tail = "\n".join(buffer).strip()
    if tail:
        sections.append((current_heading, tail))

    return doc_title, sections


def build_chunks(
    playbook_dir: Path,
    chunk_size: int = 180,
    overlap: int = 35,
) -> list[dict]:
    chunks = []
    for path in sorted(playbook_dir.glob("*.md")):
        text = clean_text(path.read_text(encoding="utf-8"))
        if not text:
            continue

        clause_type = infer_clause_type(path)
        doc_title, sections = split_markdown_sections(text)
        header_doc = f"# {doc_title}\n" if doc_title else ""

        chunk_id = 0
        for section_title, body in sections:
            header = f"{header_doc}## {section_title}"
            for part in split_words(body, chunk_size, overlap):
                chunk_text = f"{header}\n{part}".strip()
                digest = hashlib.sha1(
                    f"{path.name}:{chunk_id}:{chunk_text}".encode("utf-8")
                ).hexdigest()[:12]
                chunks.append(
                    {
                        "id": f"{path.name}#{digest}",
                        "source": path.name,
                        "chunk_id": chunk_id,
                        "clause_type": clause_type,
                        "section": section_title,
                        "text": chunk_text,
                    }
                )
                chunk_id += 1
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
