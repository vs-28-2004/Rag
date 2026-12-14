"""All the RAG logic in one small file: load -> split -> index -> search -> answer."""

from __future__ import annotations

import io
import os
from pathlib import Path

from dotenv import load_dotenv
from pypdf import PdfReader
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

CHUNK_SIZE = 700
CHUNK_OVERLAP = 120


# ---------- 1. load ----------
def load_file(name: str, data: bytes) -> list[dict]:
    """Return a list of pages: {"text", "source", "page"}."""
    ext = name.rsplit(".", 1)[-1].lower() if "." in name else ""
    if ext == "pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [
            {"text": (p.extract_text() or "").strip(), "source": name, "page": i}
            for i, p in enumerate(reader.pages, start=1)
        ]
        pages = [p for p in pages if p["text"]]
        if not pages:
            raise ValueError("No text found (scanned PDFs are not supported).")
        return pages
    if ext in ("txt", "md", "csv"):
        text = data.decode("utf-8", errors="ignore").strip()
        if not text:
            raise ValueError("File is empty.")
        return [{"text": text, "source": name, "page": 1}]
    raise ValueError("Unsupported file type. Use pdf, txt, md or csv.")


# ---------- 2. split ----------
def split_text(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Cut text into overlapping pieces, preferring paragraph/sentence/word breaks."""
    if size <= overlap:
        raise ValueError("size must be bigger than overlap")
    text, chunks, start = text.strip(), [], 0
    while start < len(text):
        end = min(start + size, len(text))
        if end < len(text):
            for sep in ("\n\n", "\n", ". ", " "):
                cut = text.rfind(sep, start + size // 2, end)
                if cut != -1:
                    end = cut + len(sep)
                    break
        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)
        if end >= len(text):
            break
        start = max(end - overlap, start + 1)
        while start < len(text) and not text[start - 1].isspace():
            start += 1  # don't begin a chunk in the middle of a word
    return chunks


# ---------- 3. index + search ----------
class Index:
    """Keeps all chunks and finds the best ones for a question (TF-IDF, no API needed)."""

    def __init__(self):
        self.chunks: list[dict] = []
        self._vec = None
        self._matrix = None

    def sources(self) -> list[str]:
        return sorted({c["source"] for c in self.chunks})

    def add_file(self, name: str, data: bytes) -> int:
        if name in self.sources():
            raise ValueError("Already added.")
        new = [
            {"text": piece, "source": p["source"], "page": p["page"]}
            for p in load_file(name, data)
            for piece in split_text(p["text"])
        ]
        self.chunks += new
        self._rebuild()
        return len(new)

    def remove_file(self, name: str) -> None:
        self.chunks = [c for c in self.chunks if c["source"] != name]
        self._rebuild()

    def _rebuild(self) -> None:
        if not self.chunks:
            self._vec = self._matrix = None
            return
        self._vec = TfidfVectorizer(stop_words="english", ngram_range=(1, 2), sublinear_tf=True)
        self._matrix = self._vec.fit_transform(c["text"] for c in self.chunks)

    def search(self, question: str, top_k: int = 3) -> list[dict]:
        """Best chunks first. Chunks with no word in common with the question are dropped."""
        if self._vec is None:
            return []
        scores = linear_kernel(self._vec.transform([question]), self._matrix).ravel()
        best = scores.argsort()[::-1][:top_k]
        return [{**self.chunks[i], "score": float(scores[i])} for i in best if scores[i] > 0]


# ---------- 4. answer with Gemini (optional) ----------
SYSTEM_PROMPT = (
    "Answer the question using ONLY the context below. If the answer is not in the "
    "context, say you could not find it in the documents. Be short and clear. "
    "Mention the source like [file.pdf, p.2]."
)


def build_prompt(question: str, chunks: list[dict]) -> str:
    context = "\n\n".join(f"[{c['source']}, p.{c['page']}]\n{c['text']}" for c in chunks)
    return f"Context:\n{context}\n\nQuestion: {question}"


def ask_gemini(api_key: str, model: str, question: str, chunks: list[dict]) -> str:
    from google import genai
    from google.genai import types

    client = genai.Client(api_key=api_key.strip(), vertexai=False)
    reply = client.models.generate_content(
        model=model,
        contents=build_prompt(question, chunks),
        config=types.GenerateContentConfig(system_instruction=SYSTEM_PROMPT, temperature=0.2),
    )
    return (reply.text or "").strip()


# ---------- 5. answer with Groq (optional) ----------
def ask_groq(api_key: str, model: str, question: str, chunks: list[dict]) -> str:
    from groq import Groq

    client = Groq(api_key=api_key.strip())
    reply = client.chat.completions.create(
        model=model,
        temperature=0.2,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": build_prompt(question, chunks)},
        ],
    )
    return (reply.choices[0].message.content or "").strip()


PROVIDERS = {
    "Groq": {"ask": ask_groq, "model": "openai/gpt-oss-120b",
             "help": "Free key: https://console.groq.com/keys"},
    "Gemini": {"ask": ask_gemini, "model": "gemini-2.5-flash",
               "help": "Free key: https://aistudio.google.com/apikey"},
}


def ask_llm(provider: str, api_key: str, model: str, question: str, chunks: list[dict]) -> str:
    return PROVIDERS[provider]["ask"](api_key, model, question, chunks)


def list_models(provider: str, api_key: str) -> list[str]:
    """Ask the provider which chat models this key can use (names change over time)."""
    if provider == "Groq":
        from groq import Groq

        ids = [m.id for m in Groq(api_key=api_key.strip()).models.list().data]
        skip = ("whisper", "guard", "tts", "orpheus", "embed")
        return sorted(i for i in ids if not any(w in i for w in skip))
    from google import genai

    client = genai.Client(api_key=api_key.strip(), vertexai=False)
    return sorted(
        m.name.removeprefix("models/")
        for m in client.models.list()
        if "generateContent" in (m.supported_actions or [])
    )


# ---------- 6. settings from the .env file ----------
ENV_FILE = Path(__file__).resolve().parent / ".env"  # always next to rag.py, wherever you run from


def _clean(value: str | None) -> str:
    value = (value or "").strip().strip("\"'").strip()
    return "" if value.lower().startswith("your_") else value  # ignore the placeholder


def load_settings(env_file: Path | str = ENV_FILE) -> dict:
    """Read provider, key and model from .env.

    LLM_PROVIDER=groq|gemini picks the provider. If it is empty, whichever key is filled in is used.
    Returns {"provider", "api_key", "model", "env_found", "problem"}.
    """
    env_found = Path(env_file).exists()
    load_dotenv(env_file, override=True)
    keys = {"Groq": _clean(os.getenv("GROQ_API_KEY")), "Gemini": _clean(os.getenv("GEMINI_API_KEY"))}
    wanted = (os.getenv("LLM_PROVIDER") or "").strip().lower()

    provider, problem = "", ""
    if wanted:
        match = next((p for p in PROVIDERS if p.lower() == wanted), None)
        if match is None:
            problem = f"LLM_PROVIDER must be groq or gemini (you wrote '{wanted}')."
        else:
            provider = match
    else:
        provider = next((p for p in PROVIDERS if keys[p]), "")

    api_key = keys.get(provider, "")
    if not problem and not api_key:
        problem = (f"No API key found in .env for {provider}." if provider
                   else "No API key found in .env (set GROQ_API_KEY or GEMINI_API_KEY).")
    model = ""
    if provider:
        model = _clean(os.getenv(f"{provider.upper()}_MODEL")) or PROVIDERS[provider]["model"]
    return {"provider": provider, "api_key": api_key, "model": model,
            "env_found": env_found, "problem": problem}
