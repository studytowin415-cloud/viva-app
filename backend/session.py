import json
import os
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

import chromadb
from dotenv import load_dotenv

from gemini_client import generate_text
from indexer import CHROMA_PERSIST_DIR, index_project, index_uploaded_files
from viva import reset_viva_history

load_dotenv()

SESSIONS_DIR = Path(__file__).parent / "sessions"
SESSIONS_DIR.mkdir(parents=True, exist_ok=True)

# In-memory active session store keyed by session_id
_SESSIONS: Dict[str, Dict[str, Any]] = {}


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _compute_stats(qa_list: List[Dict[str, Any]]) -> Dict[str, Any]:
    total = len(qa_list)
    if total == 0:
        return {
            "total_questions": 0,
            "average_score": 0.0,
            "strong_topics": [],
            "weak_topics": [],
        }

    avg = round(sum(item["score"] for item in qa_list) / total, 2)
    strong = []
    weak = []
    for item in qa_list:
        label = f"{item.get('file_path', 'unknown')} ({item.get('symbol_name', 'symbol')})"
        if item["score"] >= 7:
            if label not in strong:
                strong.append(label)
        else:
            if label not in weak:
                weak.append(label)

    return {
        "total_questions": total,
        "average_score": avg,
        "strong_topics": strong,
        "weak_topics": weak,
    }


def start_session(
    project_path: Optional[str] = None,
    project_name: Optional[str] = None,
    files: Optional[List[Dict[str, str]]] = None,
    collection_name: Optional[str] = None,
    re_index: bool = True,
) -> Dict[str, Any]:
    """
    Create a new viva session (UUID), index the project via Tree-sitter + ChromaDB
    (or attach to an existing indexed ChromaDB collection), and store initial session state.
    """
    session_id = str(uuid.uuid4())[:12]

    if files is not None:
        label = project_name or "Uploaded Workspace"
        index_result = index_uploaded_files(
            project_name=label,
            files=files,
            session_id=session_id,
            re_index=re_index,
        )
    elif project_path:
        index_result = index_project(
            project_path=project_path,
            session_id=session_id,
            re_index=re_index,
        )
    elif collection_name:
        chroma_client = chromadb.PersistentClient(path=CHROMA_PERSIST_DIR)
        col = chroma_client.get_collection(name=collection_name)
        metas = col.get(include=["metadatas"]).get("metadatas") or []
        files_set = {m.get("file_path") for m in metas if m and m.get("file_path")}
        langs: Dict[str, int] = {}
        for m in metas:
            if m and m.get("language"):
                lang = m["language"]
                langs[lang] = langs.get(lang, 0) + 1
        meta_label = (col.metadata or {}).get("project_path") or project_name or collection_name
        index_result = {
            "project_path": meta_label,
            "collection_name": collection_name,
            "total_files": len(files_set),
            "chunks_indexed": col.count(),
            "languages": langs,
            "time_taken_sec": 0.0,
        }
    else:
        raise ValueError("Provide `project_path`, `files`, or `collection_name` to start a session.")

    session_data = {
        "session_id": session_id,
        "status": "active",
        "project_path": index_result["project_path"],
        "collection_name": index_result["collection_name"],
        "started_at": _now_iso(),
        "ended_at": None,
        "index_summary": {
            "total_files": index_result["total_files"],
            "chunks_indexed": index_result["chunks_indexed"],
            "languages": index_result["languages"],
            "time_taken_sec": index_result["time_taken_sec"],
        },
        "qa_history": [],
        "average_score": 0.0,
        "report": None,
    }

    _SESSIONS[session_id] = session_data
    return session_data


def get_session(session_id: str) -> Dict[str, Any]:
    """Return session state from memory or persisted JSON file."""
    if session_id in _SESSIONS:
        return _SESSIONS[session_id]

    file_path = SESSIONS_DIR / f"{session_id}.json"
    if file_path.exists():
        return json.loads(file_path.read_text(encoding="utf-8"))

    raise FileNotFoundError(f"Session '{session_id}' not found.")


def record_answer(session_id: str, evaluation: Dict[str, Any], student_answer: str) -> Dict[str, Any]:
    """Append an evaluated Q&A entry to an active session and update running score."""
    if session_id not in _SESSIONS:
        return evaluation

    session = _SESSIONS[session_id]
    entry = {
        "question_id": evaluation.get("question_id"),
        "question": evaluation.get("question", ""),
        "file_path": evaluation.get("file_path", ""),
        "symbol_name": evaluation.get("symbol_name", ""),
        "student_answer": student_answer,
        "score": evaluation.get("score", 0),
        "verdict": evaluation.get("verdict", ""),
        "feedback": evaluation.get("feedback", ""),
        "ideal_answer": evaluation.get("ideal_answer", ""),
        "answered_at": _now_iso(),
    }
    session["qa_history"].append(entry)
    stats = _compute_stats(session["qa_history"])
    session["average_score"] = stats["average_score"]
    return session


def _generate_recommendation(qa_history: List[Dict[str, Any]], stats: Dict[str, Any]) -> str:
    """Use Google Gemini to write a concise overall recommendation for the viva report."""
    if not qa_history:
        return "No questions were answered during this session. Complete at least one question to receive personalized feedback."

    summary_lines = [
        f"- {q['file_path']} ({q['symbol_name']}): {q['score']}/10 ({q['verdict']})"
        for q in qa_history
    ]
    prompt = (
        f"A student completed a code viva with an average score of {stats['average_score']}/10 "
        f"across {stats['total_questions']} questions.\n"
        f"Results:\n" + "\n".join(summary_lines) + "\n\n"
        "Write a concise 2-3 sentence overall recommendation highlighting strengths and what to study next."
    )

    try:
        text = generate_text(
            "You are a helpful technical viva examiner writing a brief final report.",
            prompt,
        )
        if text:
            return text
    except Exception:
        pass

    if stats["average_score"] >= 7:
        return "Strong understanding of the codebase. Review any edge cases in lower-scoring modules."
    return "Focus on explaining the purpose and data flow of core functions and state helpers in your project."


def _generate_learning_recommendations(qa_history: List[Dict[str, Any]], stats: Dict[str, Any]) -> List[str]:
    """Generate actionable, topic-specific study recommendations from actual weak topics."""
    weak_topics = stats.get("weak_topics", [])
    if not qa_history or not weak_topics:
        return []

    weak_details = [
        f"- {q.get('file_path', 'unknown')} ({q.get('symbol_name', 'symbol')}): "
        f"score {q.get('score', 0)}/10 — {q.get('feedback', '')}"
        for q in qa_history
        if q.get("score", 0) < 7
    ]
    prompt = (
        "Based on these weak viva results from a student's project, write 2 to 4 concise, "
        "actionable study recommendations referencing the exact files/symbols. "
        "Return ONLY a JSON array of strings.\n\n"
        + "\n".join(weak_details)
    )

    try:
        raw = generate_text(
            "You are a helpful technical mentor. Output only a JSON array of strings.",
            prompt,
            json_mode=True,
        )
        parsed = json.loads(raw)
        if isinstance(parsed, list):
            items = [str(x).strip() for x in parsed if str(x).strip()]
            if items:
                return items[:4]
    except Exception:
        pass

    return [
        f"Review `{topic}`: trace its inputs, state changes, and edge-case handling."
        for topic in weak_topics[:4]
    ]


def end_session(session_id: str) -> Dict[str, Any]:
    """
    Finalize a viva session, generate the summary report,
    and persist the full session JSON to backend/sessions/<session_id>.json.
    """
    session = get_session(session_id)
    stats = _compute_stats(session.get("qa_history", []))
    recommendation = _generate_recommendation(session.get("qa_history", []), stats)
    learning_recommendations = _generate_learning_recommendations(session.get("qa_history", []), stats)

    report = {
        "total_questions": stats["total_questions"],
        "average_score": stats["average_score"],
        "strong_topics": stats["strong_topics"],
        "weak_topics": stats["weak_topics"],
        "recommendation": recommendation,
        "learning_recommendations": learning_recommendations,
    }

    session["status"] = "ended"
    session["ended_at"] = _now_iso()
    session["average_score"] = stats["average_score"]
    session["report"] = report

    out_path = SESSIONS_DIR / f"{session_id}.json"
    out_path.write_text(json.dumps(session, indent=2), encoding="utf-8")
    session["saved_to"] = str(out_path)

    reset_viva_history(session_id)
    return session


def list_saved_sessions() -> List[Dict[str, Any]]:
    """List all saved session reports from backend/sessions/."""
    items = []
    for fpath in sorted(SESSIONS_DIR.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
        try:
            data = json.loads(fpath.read_text(encoding="utf-8"))
            report = data.get("report") or {}
            items.append({
                "session_id": data.get("session_id"),
                "project_path": data.get("project_path"),
                "collection_name": data.get("collection_name"),
                "status": data.get("status"),
                "started_at": data.get("started_at"),
                "ended_at": data.get("ended_at"),
                "average_score": data.get("average_score", 0.0),
                "total_questions": len(data.get("qa_history", [])),
                "strong_topics": report.get("strong_topics", []),
                "weak_topics": report.get("weak_topics", []),
                "recommendation": report.get("recommendation", ""),
                "learning_recommendations": report.get("learning_recommendations", []),
            })
        except Exception:
            continue
    return items
