"""
vector_store.py
---------------
Manages embeddings and the FAISS vector database.

Embedding  = a list of numbers that represents the MEANING of a text.
FAISS      = a library that quickly finds which stored embeddings are closest
             to the embedding of your question.
"""

import shutil
from pathlib import Path

from langchain_community.vectorstores import FAISS
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings

EMBEDDING_MODEL = "nomic-embed-text"
VECTORSTORE_DIR = Path("vectorstore")
INDEX_NAME = "index"


class VectorStoreError(Exception):
    """Raised when embedding or index operations fail."""


class VectorStoreManager:
    """Creates, updates, saves, loads and searches a FAISS index."""

    def __init__(self, store_dir: Path = VECTORSTORE_DIR, embeddings=None):
        self.store_dir = Path(store_dir)
        # `embeddings` can be injected for testing; by default use Ollama.
        self.embeddings = embeddings or OllamaEmbeddings(model=EMBEDDING_MODEL)
        self._index: FAISS | None = None

    @property
    def is_ready(self) -> bool:
        """True when documents have been indexed."""
        return self._index is not None

    def add_documents(self, chunks: list[Document]) -> None:
        """Embed chunks and add them to the index (creating it if needed)."""
        if not chunks:
            raise VectorStoreError("There are no text chunks to index.")
        try:
            if self._index is None:
                # normalize_L2=True makes distances behave like cosine similarity.
                self._index = FAISS.from_documents(
                    chunks, self.embeddings, normalize_L2=True
                )
            else:
                self._index.add_documents(chunks)
        except Exception as error:
            raise VectorStoreError(
                "Embedding failed. Is Ollama running and is the "
                f"'{EMBEDDING_MODEL}' model downloaded? Details: {error}"
            ) from error

    def search(self, question: str, top_k: int = 4) -> list[tuple[Document, float]]:
        """Return the top_k most similar chunks as (Document, distance) pairs.

        A SMALLER distance means a MORE similar chunk.
        """
        if self._index is None:
            return []
        try:
            return self._index.similarity_search_with_score(question, k=top_k)
        except Exception as error:
            raise VectorStoreError(f"Similarity search failed: {error}") from error

    def save(self) -> None:
        """Write the index to disk so it survives app restarts."""
        if self._index is None:
            return
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self._index.save_local(str(self.store_dir), index_name=INDEX_NAME)

    def load(self) -> bool:
        """Load a saved index from disk. Returns True if one was found."""
        index_file = self.store_dir / f"{INDEX_NAME}.faiss"
        if not index_file.exists():
            return False
        try:
            # The pickle file was created by this app on this machine, so
            # allowing deserialization is safe here. Never load files from
            # untrusted sources with this flag.
            self._index = FAISS.load_local(
                str(self.store_dir),
                self.embeddings,
                index_name=INDEX_NAME,
                allow_dangerous_deserialization=True,
                normalize_L2=True,
            )
            return True
        except Exception as error:
            raise VectorStoreError(f"Could not load saved index: {error}") from error

    def list_sources(self) -> list[str]:
        """Return the sorted list of PDF filenames present in the index."""
        if self._index is None:
            return []
        names = {doc.metadata.get("source", "unknown") for doc in self._index.docstore._dict.values()}
        return sorted(names)

    def clear(self) -> None:
        """Delete the in-memory index and the files on disk."""
        self._index = None
        if self.store_dir.exists():
            shutil.rmtree(self.store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        (self.store_dir / ".gitkeep").touch()
