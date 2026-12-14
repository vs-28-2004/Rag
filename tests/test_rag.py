import pytest

from rag import Index, build_prompt, load_file, split_text

TEXT = (b"Jupiter is the largest planet in the solar system.\n\n"
        b"Venus is the hottest planet because of its thick atmosphere.\n\n"
        b"Bananas are yellow fruits that grow in tropical places.")


def test_split():
    chunks = split_text(" ".join(f"w{i}" for i in range(800)), size=200, overlap=40)
    assert len(chunks) > 5 and all(len(c) <= 200 for c in chunks)
    assert split_text("   ") == []
    with pytest.raises(ValueError):
        split_text("x", size=5, overlap=5)


def test_load_errors():
    with pytest.raises(ValueError):
        load_file("a.exe", b"x")
    with pytest.raises(ValueError):
        load_file("a.txt", b"  ")


def test_search_add_remove():
    idx = Index()
    assert idx.search("anything") == []
    idx.add_file("space.txt", TEXT)
    idx.add_file("other.txt", b"Cars have four wheels and an engine.")
    top = idx.search("which planet is hottest?", 1)[0]
    assert "Venus" in top["text"] and top["source"] == "space.txt"
    assert idx.search("zzzz qqqq") == []
    with pytest.raises(ValueError):
        idx.add_file("space.txt", TEXT)
    idx.remove_file("space.txt")
    assert idx.sources() == ["other.txt"]
    assert "wheels" in idx.search("wheels")[0]["text"]
    idx.remove_file("other.txt")
    assert idx.chunks == [] and idx.search("wheels") == []


def test_prompt():
    p = build_prompt("Q?", [{"text": "T", "source": "s.pdf", "page": 2}])
    assert "[s.pdf, p.2]" in p and "Question: Q?" in p


def test_groq_call_shape():
    from types import SimpleNamespace
    from unittest.mock import patch

    from rag import ask_llm

    fake = SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content=" Hi "))])
    with patch("groq.resources.chat.completions.Completions.create", return_value=fake) as m:
        out = ask_llm("Groq", "gsk_x", "llama", "Q?", [{"text": "T", "source": "s.txt", "page": 1}])
    assert out == "Hi"
    msgs = m.call_args.kwargs["messages"]
    assert msgs[0]["role"] == "system" and "Question: Q?" in msgs[1]["content"]


def test_list_models_filters_non_chat():
    from types import SimpleNamespace
    from unittest.mock import patch

    from rag import list_models

    data = [SimpleNamespace(id=i) for i in ("whisper-large-v3", "openai/gpt-oss-120b", "llama-guard-4", "qwen/x")]
    with patch("groq.resources.models.Models.list", return_value=SimpleNamespace(data=data)):
        assert list_models("Groq", "k") == ["openai/gpt-oss-120b", "qwen/x"]


def test_load_settings(tmp_path, monkeypatch):
    from rag import load_settings

    for v in ("LLM_PROVIDER", "GROQ_API_KEY", "GEMINI_API_KEY", "GROQ_MODEL", "GEMINI_MODEL"):
        monkeypatch.delenv(v, raising=False)

    def cfg(text):
        f = tmp_path / ".env"
        f.write_text(text)
        return load_settings(f)

    c = cfg("GROQ_API_KEY=gsk_abc\nGEMINI_API_KEY=your_key_here\n")  # auto-detect, placeholder ignored
    assert (c["provider"], c["api_key"], c["model"], c["problem"]) == ("Groq", "gsk_abc", "openai/gpt-oss-120b", "")
    c = cfg('LLM_PROVIDER=gemini\nGEMINI_API_KEY="AQ.xyz"\nGEMINI_MODEL=m1\n')  # quotes removed
    assert (c["provider"], c["api_key"], c["model"]) == ("Gemini", "AQ.xyz", "m1")
    assert "No API key" in cfg("LLM_PROVIDER=groq\nGROQ_API_KEY=your_key_here\n")["problem"]
    assert "No API key" in cfg("")["problem"]
    assert "must be groq or gemini" in cfg("LLM_PROVIDER=openai\n")["problem"]
    assert load_settings(tmp_path / "missing.env")["env_found"] is False
