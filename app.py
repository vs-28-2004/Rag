"""Simple RAG chatbot. Reads GROQ_API_KEY or GEMINI_API_KEY from the .env file."""

import streamlit as st

from rag import Index, ask_llm, load_settings

st.set_page_config(page_title="Simple RAG Chatbot", page_icon="📚")
st.title("📚 Simple RAG Chatbot")

if "index" not in st.session_state:
    st.session_state.index = Index()
    st.session_state.messages = []
index: Index = st.session_state.index
cfg = load_settings()

# ---------------- sidebar ----------------
with st.sidebar:
    st.header("1. Add documents")
    files = st.file_uploader("PDF, TXT, MD or CSV", type=["pdf", "txt", "md", "csv"],
                             accept_multiple_files=True)
    if st.button("Add to knowledge base", type="primary", disabled=not files):
        for f in files:
            try:
                n = index.add_file(f.name, f.getvalue())
                st.success(f"{f.name}: {n} chunks")
            except Exception as err:
                st.error(f"{f.name}: {err}")

    for name in index.sources():
        c1, c2 = st.columns([4, 1])
        c1.write(f"📄 {name}")
        if c2.button("🗑", key=f"del-{name}"):
            index.remove_file(name)
            st.rerun()

    st.header("2. AI model (from .env)")
    if cfg["problem"]:
        st.warning(cfg["problem"] + " Showing passages only. See README step 4.")
    else:
        st.success(f"{cfg['provider']} · {cfg['model']}")
    top_k = st.slider("Passages to use", 1, 8, 3)
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

# ---------------- chat ----------------
for m in st.session_state.messages:
    with st.chat_message(m["role"]):
        st.markdown(m["content"])

if not index.chunks:
    st.info("👈 Add a document in the sidebar to start.")

question = st.chat_input("Ask a question about your documents")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        if not index.chunks:
            reply = "Please add a document first (sidebar)."
        else:
            found = index.search(question, top_k)
            if not found:
                reply = "I couldn't find anything related to that in the documents."
            else:
                reply = ""
                if cfg["api_key"]:
                    try:
                        with st.spinner("Writing answer..."):
                            reply = ask_llm(cfg["provider"], cfg["api_key"], cfg["model"], question, found)
                    except Exception as err:
                        st.warning(f"{cfg['provider']} failed, showing passages instead. ({str(err)[:150]})")
                if not reply:
                    reply = "**Most relevant passages:**\n\n" + "\n\n".join(
                        f"> {c['text']}\n\n— *{c['source']}, p.{c['page']}*" for c in found
                    )
        st.markdown(reply)
        if index.chunks and found:
            with st.expander("Sources"):
                for c in found:
                    st.markdown(f"**{c['source']} · p.{c['page']}** (match {c['score']:.2f})")
    st.session_state.messages.append({"role": "assistant", "content": reply})
