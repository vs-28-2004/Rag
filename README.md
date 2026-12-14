# 📚 Simple RAG Chatbot (Groq or Gemini)

Upload your documents (PDF, TXT, MD, CSV), ask questions, and get answers **from your files only**,
with the source file and page shown.

You choose the AI in a `.env` file: **Groq** or **Gemini**. Without a working key the app still runs and
shows the most relevant passages from your documents, so it never crashes on a bad key.

Built with Python, Streamlit and scikit-learn. About 250 lines of code.

---

## What is RAG?

**R**etrieval-**A**ugmented **G**eneration = *look up first, then answer.*

```
Your files ─► split into chunks ─► index (TF-IDF)
                                        │
Your question ─► find the best chunks ◄─┘
                        │
        question + best chunks ─► Groq or Gemini ─► short answer + sources
```

Search uses **TF-IDF**: it scores chunks by the important words they share with your question. It is
simple, fast and needs no internet or embeddings. Limit: it matches *words*, not *meaning*, so ask
with words that appear in your documents.

---

## Project structure

```
rag-chatbot-simple/
├── app.py            # Streamlit screen (sidebar + chat)
├── rag.py            # all logic: load, split, search, Groq/Gemini calls, .env settings
├── check_setup.py    # tests your .env and key before you start the app
├── .env.example      # template for your settings
├── tests/test_rag.py # tests (no internet or key needed)
├── sample_docs/      # a small file to try
└── requirements.txt
```

---

## Setup

Python 3.10 or newer is required.

**1. Install**

```bash
cd rag-chatbot-simple
python -m venv venv
venv\Scripts\activate          # Windows
# source venv/bin/activate     # Mac / Linux
pip install -r requirements.txt
```

**2. Get ONE free API key**
- Groq: <https://console.groq.com/keys>
- Gemini: <https://aistudio.google.com/apikey> (use the **Copy key** button; the list shows a shortened key)

**3. Create the `.env` file** (same folder as `app.py`)

```bash
copy .env.example .env         # Windows
# cp .env.example .env         # Mac / Linux
```

**4. Fill in `.env`.** Example for Groq:

```
LLM_PROVIDER=groq
GROQ_API_KEY=gsk_your_real_key
GROQ_MODEL=openai/gpt-oss-120b
```

Example for Gemini:

```
LLM_PROVIDER=gemini
GEMINI_API_KEY=your_real_key
GEMINI_MODEL=gemini-2.5-flash
```

Rules: no quotes, no spaces around `=`, and the file must be named exactly `.env` (on Windows make sure
it is not `.env.txt`). You only need one key. If `LLM_PROVIDER` is empty, the app uses whichever key is
filled in. Lines with `your_key_here` are ignored.

**5. Test your setup**

```bash
python check_setup.py
```

It shows which provider and model are used, checks the key, lists the models your key can use, and asks a
test question. It never prints your full key.

**6. Run**

```bash
streamlit run app.py
```

The app opens at <http://localhost:8501>. After changing `.env`, stop the app (Ctrl+C) and start it again.

---

## How to use

1. In the sidebar, upload files (try `sample_docs/solar_system.txt`) and click **Add to knowledge base**.
2. Check that the sidebar shows a green box like `Groq · openai/gpt-oss-120b`.
3. Ask in the chat, for example *"Which planet is the hottest?"*
4. Open **Sources** under an answer to see where it came from.

Limits: documents are kept in memory (they reset when you refresh the page), and scanned PDFs (images
only) are not supported.

---

## Run the tests

```bash
pytest
```

---

## Troubleshooting

| Problem | Fix |
|---|---|
| Sidebar says "No API key found in .env" | `.env` is missing, misnamed (`.env.txt`), in the wrong folder, or still has `your_key_here`. Then restart the app |
| `400 API key not valid` | Key is wrong or incomplete. Copy it again (no quotes, no spaces) and restart |
| `404 model does not exist` | The model was retired. Run `python check_setup.py`, pick a name from its list and put it in `GROQ_MODEL` / `GEMINI_MODEL` |
| `429` / quota error | Free-tier limit reached. Wait a minute |
| "No text found" for a PDF | It is a scan (images). Use a text-based PDF |
| "I couldn't find anything related" | Use words that appear in the document |
| Warning "Groq/Gemini failed, showing passages instead" | See the error text in the warning, then use the rows above |

Never share your `.env` file or post your key. `.gitignore` already keeps `.env` out of git.

---

## Ideas to extend

Semantic search with embeddings · save the index to disk · OCR for scanned PDFs · DOCX support ·
deploy on Streamlit Community Cloud (put the keys under *Secrets*).
