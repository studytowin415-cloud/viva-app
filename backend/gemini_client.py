import os
import time
from pathlib import Path
from typing import Dict, Generator, List, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load backend/.env without overriding already-set process env vars
load_dotenv(dotenv_path=Path(__file__).parent / ".env")
load_dotenv()

GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
GEMINI_EMBED_MODEL = os.getenv("GEMINI_EMBED_MODEL", "gemini-embedding-001")


def get_gemini_api_key() -> str:
    """Return GEMINI_API_KEY from environment/.env without exposing or hardcoding it."""
    return os.getenv("GEMINI_API_KEY", "").strip()


def get_gemini_client() -> genai.Client:
    """Create an official Google GenAI SDK client using GEMINI_API_KEY."""
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is not configured. Set it in backend/.env.")
    return genai.Client(api_key=api_key)


def _split_messages(messages: List[Dict[str, str]]) -> tuple[Optional[str], str]:
    """Extract system instruction and concatenated user content from chat messages."""
    system_parts: List[str] = []
    user_parts: List[str] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if not content:
            continue
        if role == "system":
            system_parts.append(content)
        else:
            user_parts.append(content)
    system_instruction = "\n\n".join(system_parts) if system_parts else None
    user_content = "\n\n".join(user_parts)
    return system_instruction, user_content


def generate_text(
    system_prompt: Optional[str],
    user_prompt: str,
    *,
    json_mode: bool = False,
    model: Optional[str] = None,
) -> str:
    """Generate a complete text (or JSON) response via Google Gemini."""
    client = get_gemini_client()
    config_kwargs: Dict[str, object] = {}
    if system_prompt:
        config_kwargs["system_instruction"] = system_prompt
    if json_mode:
        config_kwargs["response_mime_type"] = "application/json"

    resp = client.models.generate_content(
        model=model or GEMINI_MODEL,
        contents=user_prompt,
        config=types.GenerateContentConfig(**config_kwargs) if config_kwargs else None,
    )
    return (resp.text or "").strip()


def stream_messages(
    messages: List[Dict[str, str]],
    *,
    model: Optional[str] = None,
) -> Generator[str, None, None]:
    """Stream text chunks from Google Gemini given chat-style messages."""
    system_instruction, user_content = _split_messages(messages)
    client = get_gemini_client()
    config = (
        types.GenerateContentConfig(system_instruction=system_instruction)
        if system_instruction
        else None
    )

    stream = client.models.generate_content_stream(
        model=model or GEMINI_MODEL,
        contents=user_content,
        config=config,
    )
    for chunk in stream:
        text = getattr(chunk, "text", None)
        if text:
            yield text


def generate_from_messages(
    messages: List[Dict[str, str]],
    *,
    model: Optional[str] = None,
) -> str:
    """Non-streaming completion from chat-style messages via Google Gemini."""
    system_instruction, user_content = _split_messages(messages)
    return generate_text(system_instruction, user_content, model=model)


def embed_texts(texts: List[str], *, model: Optional[str] = None) -> List[List[float]]:
    """Generate embeddings for a list of strings using Google Gemini with token-safe batching."""
    if not texts:
        return []
    client = get_gemini_client()
    target_model = model or GEMINI_EMBED_MODEL

    # Keep each individual string within gemini-embedding-001's 2,048-token limit
    sanitized = [(t if t and t.strip() else " ")[:6000] for t in texts]

    all_vectors: List[List[float]] = []
    batch: List[str] = []
    batch_chars = 0

    def _flush(items: List[str]) -> List[List[float]]:
        last_err: Optional[Exception] = None
        for attempt in range(3):
            try:
                resp = client.models.embed_content(model=target_model, contents=items)
                return [list(emb.values) for emb in resp.embeddings]
            except Exception as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"Gemini embedding request failed: {last_err}")

    for item in sanitized:
        item_len = len(item)
        if batch and (len(batch) >= 10 or batch_chars + item_len > 12000):
            all_vectors.extend(_flush(batch))
            batch = []
            batch_chars = 0
        batch.append(item)
        batch_chars += item_len

    if batch:
        all_vectors.extend(_flush(batch))

    return all_vectors

