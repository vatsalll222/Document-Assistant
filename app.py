"""
app.py
------
Streamlit user interface. Run with:  streamlit run app.py

Streamlit re-runs this whole file every time you click something, so anything
we want to remember (chat history, the vector store) lives in st.session_state.
"""

from pathlib import Path

import streamlit as st

from document_processor import (
    DEFAULT_CHUNK_OVERLAP,
    DEFAULT_CHUNK_SIZE,
    DocumentProcessingError,
    process_pdf,
    save_uploaded_file,
)
from rag_pipeline import DEFAULT_TOP_K, LLM_MODEL, RAGPipeline
from vector_store import EMBEDDING_MODEL, VectorStoreError, VectorStoreManager

UPLOAD_DIR = Path("data/uploads")

st.set_page_config(page_title="Local PDF Assistant", page_icon="📄", layout="wide")


def check_ollama() -> tuple[bool, str]:
    """Check that Ollama is running and both models are downloaded."""
    try:
        import ollama
        installed = str(ollama.Client().list())
    except Exception:
        return False, "Ollama is not running. Start the Ollama app (or run `ollama serve`)."
    missing = [m for m in (EMBEDDING_MODEL, LLM_MODEL.split(":")[0]) if m not in installed]
    if missing:
        commands = " and ".join(f"`ollama pull {m}`" for m in missing)
        return False, f"Missing model(s). Run {commands} in a terminal."
    return True, "Ollama is running and models are available."


def init_session_state() -> None:
    """Create the objects we keep between Streamlit re-runs."""
    if "vector_manager" not in st.session_state:
        manager = VectorStoreManager()
        try:
            manager.load()  # reuse a previously saved index if present
        except VectorStoreError as error:
            st.session_state.load_error = str(error)
        st.session_state.vector_manager = manager
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("pipeline", None)
    st.session_state.setdefault("pipeline_top_k", None)


def get_pipeline(top_k: int) -> RAGPipeline:
    """Create the RAG pipeline once, and update top_k when the slider changes."""
    if st.session_state.pipeline is None:
        st.session_state.pipeline = RAGPipeline(st.session_state.vector_manager, top_k=top_k)
    st.session_state.pipeline.top_k = top_k
    return st.session_state.pipeline


def process_uploaded_files(uploaded_files, chunk_size: int, chunk_overlap: int) -> None:
    """Read each uploaded PDF, chunk it, embed it and save it to the index."""
    manager: VectorStoreManager = st.session_state.vector_manager
    already_indexed = set(manager.list_sources())

    with st.status("Processing documents...", expanded=True) as status:
        for uploaded in uploaded_files:
            if uploaded.name in already_indexed:
                st.write(f"⏭️ {uploaded.name}: already indexed, skipped.")
                continue
            try:
                path = save_uploaded_file(uploaded.name, uploaded.getvalue(), UPLOAD_DIR)
                chunks, page_count = process_pdf(path, chunk_size, chunk_overlap)
                manager.add_documents(chunks)
                st.write(f"✅ {uploaded.name}: {page_count} pages, {len(chunks)} chunks indexed.")
            except (DocumentProcessingError, VectorStoreError, ValueError) as error:
                st.write(f"❌ {uploaded.name}: {error}")
        try:
            manager.save()
        except Exception as error:
            st.write(f"⚠️ Could not save the index to disk: {error}")
        status.update(label="Processing finished", state="complete", expanded=True)


def render_sources(sources) -> None:
    """Show citations under an answer."""
    with st.expander(f"📚 Sources ({len(sources)})"):
        for source in sources:
            st.markdown(f"**{source.file_name}**, page {source.page}")
            st.caption(f"{source.snippet}...")


def render_sidebar() -> tuple[int, int, int]:
    """Draw the sidebar and return (chunk_size, chunk_overlap, top_k)."""
    manager: VectorStoreManager = st.session_state.vector_manager

    with st.sidebar:
        st.header("📁 Documents")
        uploaded_files = st.file_uploader("Upload PDF files", type=["pdf"], accept_multiple_files=True)

        st.subheader("⚙️ Settings")
        chunk_size = st.slider("Chunk size (characters)", 300, 2000, DEFAULT_CHUNK_SIZE, 100)
        chunk_overlap = st.slider("Chunk overlap (characters)", 0, 500, DEFAULT_CHUNK_OVERLAP, 50)
        top_k = st.slider("Chunks retrieved per question", 1, 10, DEFAULT_TOP_K)
        st.caption("Chunk settings apply to PDFs processed after you change them.")

        if st.button("Process documents", type="primary", use_container_width=True,
                     disabled=not uploaded_files):
            if chunk_overlap >= chunk_size:
                st.error("Overlap must be smaller than chunk size.")
            else:
                process_uploaded_files(uploaded_files, chunk_size, chunk_overlap)

        st.subheader("🗂️ Indexed documents")
        sources = manager.list_sources()
        if sources:
            for name in sources:
                st.write(f"• {name}")
        else:
            st.caption("No documents indexed yet.")

        col_chat, col_docs = st.columns(2)
        if col_chat.button("Clear chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()
        if col_docs.button("Reset docs", use_container_width=True):
            manager.clear()
            for file in UPLOAD_DIR.glob("*.pdf"):
                file.unlink(missing_ok=True)
            st.session_state.messages = []
            st.rerun()

    return chunk_size, chunk_overlap, top_k


def main() -> None:
    init_session_state()
    st.title("📄 Local PDF Assistant")
    st.caption("Ask questions about your PDFs. Everything runs on your computer.")

    ollama_ok, ollama_message = check_ollama()
    if not ollama_ok:
        st.error(ollama_message)
    if "load_error" in st.session_state:
        st.warning(st.session_state.load_error)

    _, _, top_k = render_sidebar()

    # Show the conversation so far.
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                render_sources(message["sources"])

    question = st.chat_input("Ask a question about your documents...",
                             disabled=not ollama_ok)
    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):
            with st.spinner("Searching documents and thinking..."):
                try:
                    result = get_pipeline(top_k).ask(question)
                except VectorStoreError as error:
                    result = None
                    st.error(str(error))
            if result:
                st.markdown(result.answer)
                if result.sources:
                    render_sources(result.sources)
                st.session_state.messages.append(
                    {"role": "assistant", "content": result.answer, "sources": result.sources}
                )


if __name__ == "__main__":
    main()
