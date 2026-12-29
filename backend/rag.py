import os
from pathlib import Path
from typing import Any, Dict, Generator, List, Optional

import chromadb
from dotenv import load_dotenv

from gemini_client import embed_texts, generate_from_messages, stream_messages
from indexer import make_collection_name

load_dotenv()

CHROMA_PERSIST_DIR = os.getenv("CHROMA_PERSIST_DIR", str(Path(__file__).parent / "chroma_db"))


def resolve_collection_name(
    collection_name: Optional[str] = None,
    session_id: Optional[str] = None,
    project_path: Optional[str] = None,
) -> str:
    if collection_name:
        return collection_name
    if session_id:
        return make_collection_name("", session_id=session_id)
    if project_path:
        return make_collection_name(project_path)
    raise ValueError("Provide collection_name, session_id, or project_path.")


def retrieve(
    query: str,
    collection_name: str,
    top_k: int = 5,
) -> List[Dict[str, Any]]:
    """
    Embed the query using Gemini embeddings and search ChromaDB
    for the top-K most relevant code chunks.
    """
    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    collection = chroma_client.get_collection(name=collection_name)

    total_docs = collection.count()
    if total_docs == 0:
        return []

    n_results = min(max(1, top_k), total_docs)

    query_vector = embed_texts([query])[0]

    results = collection.query(
        query_embeddings=[query_vector],
        n_results=n_results,
        include=["documents", "metadatas", "distances"],
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]
    dists = results.get("distances", [[]])[0]

    chunks: List[Dict[str, Any]] = []
    for doc, meta, dist in zip(docs, metas, dists):
        similarity = round(1.0 / (1.0 + float(dist)), 4) if dist is not None else None
        chunks.append({
            "text": doc,
            "file_path": meta.get("file_path", "unknown"),
            "language": meta.get("language", "text"),
            "chunk_type": meta.get("chunk_type", "module"),
            "name": meta.get("name", "unknown"),
            "start_line": meta.get("start_line", 1),
            "end_line": meta.get("end_line", 1),
            "distance": round(float(dist), 4) if dist is not None else None,
            "similarity": similarity,
        })

    return chunks


def build_prompt(question: str, chunks: List[Dict[str, Any]]) -> List[Dict[str, str]]:
    """
    Format retrieved code chunks into a clean context block and return
    chat messages with a viva examiner system instruction for Google Gemini.
    """
    system_prompt = (
        "You are a friendly, clear software architecture guide helping a developer understand their project. "
        "Use ONLY the provided code context from their project.\n\n"
        "Formatting rules so the answer is easy and enjoyable to read:\n"
        "1. Start with a short 1–2 sentence **Summary** giving the main takeaway.\n"
        "2. Use **short, scannable sections** (at most 3–4 `###` headings) with concise bullet points (1–2 lines each).\n"
        "3. Avoid deep nested sub-bullets or walls of text.\n"
        "4. Mention exact file paths and symbol names naturally in inline code (e.g. `App.tsx`, `PartnerModal`).\n"
        "5. If the provided context does not contain enough information, state clearly what is missing."
    )

    if not chunks:
        context_block = "(No matching code chunks were found in the indexed project.)"
    else:
        sections = []
        for idx, c in enumerate(chunks, start=1):
            header = (
                f"[{idx}] File: {c['file_path']} "
                f"(lines {c['start_line']}-{c['end_line']}) | "
                f"{c['chunk_type']}: {c['name']}"
            )
            sections.append(f"{header}\n```{c['language']}\n{c['text']}\n```")
        context_block = "\n\n".join(sections)

    user_prompt = (
        f"### Project Code Context\n{context_block}\n\n"
        f"### Question\n{question}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


def stream_llm(messages: List[Dict[str, str]], model: Optional[str] = None) -> Generator[str, None, None]:
    """Stream response tokens from Google Gemini."""
    yield from stream_messages(messages, model=model)


def ask_llm(messages: List[Dict[str, str]], model: Optional[str] = None) -> str:
    """Non-streaming call to Google Gemini."""
    return generate_from_messages(messages, model=model)
