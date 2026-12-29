import os
import re
import subprocess
from pathlib import Path
from typing import List, Optional
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
import chromadb

from gemini_client import GEMINI_EMBED_MODEL, GEMINI_MODEL, get_gemini_api_key
from indexer import CHROMA_PERSIST_DIR, index_project, index_uploaded_files
from rag import ask_llm, build_prompt, resolve_collection_name, retrieve, stream_llm
from session import end_session, get_session, list_saved_sessions, record_answer, start_session
from viva import evaluate_answer, generate_question, list_collection_topics, reset_viva_history

# Load environment variables
load_dotenv()

app = FastAPI(
    title="Viva Simulator Backend",
    description="RAG-powered Viva Simulator using Tree-sitter, ChromaDB, and Google Gemini",
    version="0.2.0"
)

# Enable CORS for React frontend (any localhost / 127.0.0.1 Vite port)
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ],
    allow_origin_regex=r"http://(localhost|127\.0\.0\.1)(:\d+)?",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class IndexPathRequest(BaseModel):
    project_path: str
    session_id: Optional[str] = None
    re_index: bool = True


class UploadedFileItem(BaseModel):
    path: str
    content: str


class IndexFilesRequest(BaseModel):
    project_name: str
    files: List[UploadedFileItem]
    session_id: Optional[str] = None
    re_index: bool = True


class AskRequest(BaseModel):
    question: str
    collection_name: Optional[str] = None
    session_id: Optional[str] = None
    project_path: Optional[str] = None
    top_k: int = 5
    stream: bool = True


class EvaluateRequest(BaseModel):
    student_answer: str
    question_id: Optional[str] = None
    session_id: Optional[str] = None
    question: Optional[str] = None
    code_chunk: Optional[str] = None
    file_path: str = ""
    symbol_name: str = ""


class StartSessionRequest(BaseModel):
    project_path: Optional[str] = None
    project_name: Optional[str] = None
    files: Optional[List[UploadedFileItem]] = None
    collection_name: Optional[str] = None
    re_index: bool = True


class CloneRequest(BaseModel):
    repo_url: str


@app.get("/")
def read_root():
    return {
        "app": "Viva Simulator Backend",
        "status": "running",
        "docs_url": "/docs"
    }


@app.get("/health")
def health_check():
    """
    Checks backend status and verifies that GEMINI_API_KEY is configured.
    """
    has_key = bool(get_gemini_api_key())
    if has_key:
        return {
            "status": "online",
            "gemini": {
                "connected": True,
                "target_llm": {
                    "name": GEMINI_MODEL,
                    "ready": True,
                },
                "target_embed": {
                    "name": GEMINI_EMBED_MODEL,
                    "ready": True,
                },
            },
        }
    return {
        "status": "degraded",
        "gemini": {
            "connected": False,
            "error": "GEMINI_API_KEY is not set in backend/.env",
            "target_llm": {
                "name": GEMINI_MODEL,
                "ready": False,
            },
            "target_embed": {
                "name": GEMINI_EMBED_MODEL,
                "ready": False,
            },
        },
    }


@app.post("/index")
def index_folder_endpoint(req: IndexPathRequest):
    """
    Parse a local project folder with Tree-sitter, embed chunks with Gemini embeddings,
    and store them in ChromaDB.
    """
    try:
        result = index_project(
            project_path=req.project_path,
            session_id=req.session_id,
            re_index=req.re_index,
        )
        return result
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


@app.post("/index/files")
def index_uploaded_files_endpoint(req: IndexFilesRequest):
    """
    Parse files uploaded from the React frontend with Tree-sitter,
    embed with Gemini embeddings, and store in ChromaDB.
    """
    try:
        file_dicts = [{"path": f.path, "content": f.content} for f in req.files]
        result = index_uploaded_files(
            project_name=req.project_name,
            files=file_dicts,
            session_id=req.session_id,
            re_index=req.re_index,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Indexing failed: {str(e)}")


@app.get("/collections")
def list_collections():
    """List all ChromaDB collections currently persisted on disk."""
    chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
    cols = chroma_client.list_collections()
    result = []
    for c in cols:
        name = c.name if hasattr(c, "name") else str(c)
        col_obj = chroma_client.get_collection(name=name)
        metas = col_obj.get(include=["metadatas"]).get("metadatas") or []
        files_set = {m.get("file_path") for m in metas if m and m.get("file_path")}
        langs = sorted({m.get("language") for m in metas if m and m.get("language")})
        result.append({
            "name": name,
            "count": col_obj.count(),
            "files_count": len(files_set),
            "languages": langs,
            "metadata": col_obj.metadata,
        })
    return {"collections": result}


@app.get("/collections/{collection_name}/topics")
def collection_topics_endpoint(collection_name: str):
    """List distinct topics (file + symbol) indexed in a ChromaDB collection."""
    try:
        return {"collection_name": collection_name, "topics": list_collection_topics(collection_name)}
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Failed to load topics: {str(e)}")


@app.delete("/collections/{collection_name}")
def delete_collection_endpoint(collection_name: str):
    """Delete an indexed ChromaDB collection from disk."""
    try:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        chroma_client.delete_collection(name=collection_name)
        reset_viva_history(collection_name)
        return {"status": "deleted", "collection_name": collection_name}
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Collection not found: {str(e)}")


@app.post("/retrieve")
def retrieve_chunks_endpoint(req: AskRequest):
    """Retrieve the top-K relevant code chunks from ChromaDB without calling the LLM."""
    try:
        col_name = resolve_collection_name(
            collection_name=req.collection_name,
            session_id=req.session_id,
            project_path=req.project_path,
        )
        chunks = retrieve(query=req.question, collection_name=col_name, top_k=req.top_k)
        return {
            "collection_name": col_name,
            "query": req.question,
            "chunks": chunks,
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retrieval failed: {str(e)}")


@app.post("/ask")
def ask_endpoint(req: AskRequest):
    """
    RAG pipeline:
    1. Retrieve top-K code chunks from ChromaDB using Gemini embeddings
    2. Build grounded prompt with exact file paths & line numbers
    3. Stream (or return) answer from Google Gemini
    """
    try:
        col_name = resolve_collection_name(
            collection_name=req.collection_name,
            session_id=req.session_id,
            project_path=req.project_path,
        )
        chunks = retrieve(query=req.question, collection_name=col_name, top_k=req.top_k)
        messages = build_prompt(question=req.question, chunks=chunks)

        if req.stream:
            return StreamingResponse(
                stream_llm(messages),
                media_type="text/plain; charset=utf-8",
            )

        answer = ask_llm(messages)
        return {
            "collection_name": col_name,
            "question": req.question,
            "answer": answer,
            "sources": [
                {
                    "file_path": c["file_path"],
                    "name": c["name"],
                    "chunk_type": c["chunk_type"],
                    "lines": f"{c['start_line']}-{c['end_line']}",
                    "similarity": c["similarity"],
                }
                for c in chunks
            ],
        }
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"RAG query failed: {str(e)}")


@app.get("/viva/question")
def viva_question_endpoint(
    collection_name: Optional[str] = None,
    session_id: Optional[str] = None,
    project_path: Optional[str] = None,
    focus_topic: Optional[str] = None,
    difficulty: Optional[str] = None,
    question_type: Optional[str] = None,
):
    """
    Generate a fresh viva question from an unasked code chunk in ChromaDB using Google Gemini.
    Optionally target a specific weak topic via `focus_topic`, `difficulty`, and `question_type`.
    """
    try:
        col_name = resolve_collection_name(
            collection_name=collection_name,
            session_id=session_id,
            project_path=project_path,
        )
        return generate_question(
            collection_name=col_name,
            session_id=session_id,
            focus_topic=focus_topic,
            difficulty=difficulty,
            question_type=question_type,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Question generation failed: {str(e)}")


@app.post("/viva/evaluate")
def viva_evaluate_endpoint(req: EvaluateRequest):
    """
    Evaluate the student's answer against the code chunk using Google Gemini.
    Returns score (0-10), verdict, feedback, and ideal_answer.
    Also records the result into the active session if session_id is present.
    """
    try:
        result = evaluate_answer(
            question=req.question,
            student_answer=req.student_answer,
            code_chunk=req.code_chunk,
            question_id=req.question_id,
            session_id=req.session_id,
            file_path=req.file_path,
            symbol_name=req.symbol_name,
        )
        sid = req.session_id or result.get("session_id")
        if sid:
            record_answer(sid, result, req.student_answer)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Evaluation failed: {str(e)}")


@app.post("/viva/reset")
def viva_reset_endpoint(session_key: str):
    """Reset asked-question history for a session or collection."""
    reset_viva_history(session_key)
    return {"status": "reset", "session_key": session_key}


@app.post("/session/start")
def session_start_endpoint(req: StartSessionRequest):
    """Create a new viva session, index the project, and return session_id."""
    try:
        file_dicts = (
            [{"path": f.path, "content": f.content} for f in req.files]
            if req.files is not None
            else None
        )
        return start_session(
            project_path=req.project_path,
            project_name=req.project_name,
            files=file_dicts,
            collection_name=req.collection_name,
            re_index=req.re_index,
        )
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to start session: {str(e)}")


@app.get("/sessions")
def list_sessions_endpoint():
    """List all saved viva session reports."""
    return {"sessions": list_saved_sessions()}


@app.get("/session/{session_id}")
def get_session_endpoint(session_id: str):
    """Return current state of an active or saved session."""
    try:
        return get_session(session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))


@app.post("/session/{session_id}/end")
def end_session_endpoint(session_id: str):
    """Finalize session, generate summary report, and save JSON report to disk."""
    try:
        return end_session(session_id)
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to end session: {str(e)}")


def _get_desktop_dir() -> Path:
    onedrive_desktop = Path.home() / "OneDrive" / "Desktop"
    if onedrive_desktop.exists():
        return onedrive_desktop
    desktop = Path.home() / "Desktop"
    desktop.mkdir(parents=True, exist_ok=True)
    return desktop


def _read_dir_nodes(dir_path: Path) -> List[dict]:
    entries = []
    try:
        items = list(dir_path.iterdir())
    except OSError as e:
        raise HTTPException(status_code=400, detail=f"Cannot read directory: {e}")

    items.sort(key=lambda p: (not p.is_dir(), p.name.lower()))
    for item in items:
        if item.is_dir():
            entries.append({
                "id": str(item),
                "name": item.name,
                "path": str(item),
                "kind": "directory",
                "children": None,
                "loaded": False,
                "isBackendNode": True,
            })
        else:
            entries.append({
                "id": str(item),
                "name": item.name,
                "path": str(item),
                "kind": "file",
                "isBackendNode": True,
            })
    return entries


@app.post("/clone")
def clone_repository_endpoint(req: CloneRequest):
    """Clone a GitHub/Git repository directly into the user's Desktop folder."""
    url = req.repo_url.strip()
    if not url:
        raise HTTPException(status_code=400, detail="Repository URL cannot be empty.")

    if not re.match(r"^(https?://|git@|ssh://)", url):
        if "github.com/" in url:
            url = f"https://{url}"
        else:
            raise HTTPException(status_code=400, detail="Please enter a valid Git repository URL.")

    raw_name = url.rstrip("/").split("/")[-1]
    repo_name = re.sub(r"\.git$", "", raw_name) or "cloned-repo"
    repo_name = re.sub(r"[^a-zA-Z0-9._-]", "-", repo_name)

    desktop = _get_desktop_dir()
    target_dir = desktop / repo_name
    counter = 2
    while target_dir.exists():
        target_dir = desktop / f"{repo_name}-{counter}"
        counter += 1

    try:
        proc = subprocess.run(
            ["git", "clone", url, str(target_dir)],
            capture_output=True,
            text=True,
            timeout=180,
        )
    except subprocess.TimeoutExpired:
        raise HTTPException(status_code=504, detail="Git clone timed out after 3 minutes.")
    except FileNotFoundError:
        raise HTTPException(status_code=500, detail="Git is not installed or not on PATH.")

    if proc.returncode != 0:
        err_msg = (proc.stderr or proc.stdout or "Git clone failed.").strip()
        raise HTTPException(status_code=400, detail=err_msg)

    return {
        "status": "cloned",
        "repo_name": target_dir.name,
        "cloned_path": str(target_dir),
    }


@app.get("/workspace/tree")
def workspace_tree_endpoint(path: str):
    """Return the root workspace node with top-level children for ExplorerSidebar."""
    root = Path(path).resolve()
    if not root.exists() or not root.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {path}")
    return {
        "id": str(root),
        "name": root.name,
        "path": str(root),
        "kind": "directory",
        "children": _read_dir_nodes(root),
        "loaded": True,
        "isBackendNode": True,
    }


@app.get("/workspace/children")
def workspace_children_endpoint(path: str):
    """Return direct children of a directory on disk."""
    target = Path(path).resolve()
    if not target.exists() or not target.is_dir():
        raise HTTPException(status_code=404, detail=f"Folder not found: {path}")
    return {"children": _read_dir_nodes(target)}


@app.get("/workspace/file")
def workspace_file_endpoint(path: str):
    """Return text content of a file on disk."""
    target = Path(path).resolve()
    if not target.exists() or not target.is_file():
        raise HTTPException(status_code=404, detail=f"File not found: {path}")
    if target.stat().st_size > 2 * 1024 * 1024:
        return {"content": f"// File is too large to preview ({target.name})"}
    return {"content": target.read_text(encoding="utf-8", errors="replace")}


if __name__ == "__main__":
    import uvicorn
    port = int(os.getenv("PORT", 8000))
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run("main:app", host=host, port=port, reload=True)
