"""
Offline tests: no Ollama needed. We use a tiny fake embedding class so we can
check chunking, metadata, FAISS save/load and error handling.

Run from the project root:   python -m unittest discover tests -v
"""

import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings
from pypdf import PdfWriter

from document_processor import DocumentProcessingError, clean_text, extract_pages, process_pdf, split_documents
from rag_pipeline import NOT_FOUND_MESSAGE, RAGPipeline
from vector_store import VectorStoreManager


class FakeEmbeddings(Embeddings):
    """Turns text into a 26-number letter-frequency vector (good enough for tests)."""

    def _embed(self, text: str) -> list[float]:
        text = text.lower()
        return [float(text.count(c)) + 0.01 for c in "abcdefghijklmnopqrstuvwxyz"]

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)


def make_text_pdf(path: Path, pages: list[str]) -> None:
    """Create a small text PDF by hand (no extra libraries needed)."""
    objects = [b"<< /Type /Catalog /Pages 2 0 R >>"]
    kids = " ".join(f"{3 + i * 2} 0 R" for i in range(len(pages)))
    objects.append(f"<< /Type /Pages /Kids [{kids}] /Count {len(pages)} >>".encode())
    font_id = 3 + len(pages) * 2
    for i, text in enumerate(pages):
        content_id = 4 + i * 2
        objects.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents {content_id} 0 R "
            f"/Resources << /Font << /F1 {font_id} 0 R >> >> >>".encode()
        )
        stream = f"BT /F1 12 Tf 50 700 Td ({text}) Tj ET".encode()
        objects.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objects.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")

    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for number, body in enumerate(objects, start=1):
        offsets.append(len(out))
        out += f"{number} 0 obj\n".encode() + body + b"\nendobj\n"
    xref_pos = len(out)
    out += f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode()
    for offset in offsets:
        out += f"{offset:010d} 00000 n \n".encode()
    out += (f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
            f"startxref\n{xref_pos}\n%%EOF").encode()
    path.write_bytes(bytes(out))


class DocumentProcessorTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())

    def test_extracts_pages_with_metadata(self):
        pdf = self.tmp / "sample.pdf"
        make_text_pdf(pdf, ["Python is a programming language created by Guido.",
                            "FAISS is a library for similarity search of vectors."])
        pages = extract_pages(pdf)
        self.assertEqual([p.metadata["page"] for p in pages], [1, 2])
        self.assertEqual(pages[0].metadata["source"], "sample.pdf")

    def test_chunk_metadata_preserved(self):
        pdf = self.tmp / "long.pdf"
        make_text_pdf(pdf, ["word " * 60])
        chunks, _ = process_pdf(pdf, chunk_size=100, chunk_overlap=20)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(c.metadata["page"] == 1 and c.metadata["source"] == "long.pdf" for c in chunks))

    def test_invalid_file_raises(self):
        bad = self.tmp / "fake.pdf"
        bad.write_text("this is not a pdf")
        with self.assertRaises(DocumentProcessingError):
            extract_pages(bad)

    def test_blank_pdf_raises(self):
        blank = self.tmp / "blank.pdf"
        writer = PdfWriter()
        writer.add_blank_page(width=200, height=200)
        with open(blank, "wb") as handle:
            writer.write(handle)
        with self.assertRaises(DocumentProcessingError):
            extract_pages(blank)

    def test_bad_chunk_settings(self):
        with self.assertRaises(ValueError):
            split_documents([], chunk_size=100, chunk_overlap=100)

    def test_clean_text(self):
        self.assertEqual(clean_text("infor-\nmation   here\n\n\n\nnext"), "information here\n\nnext")


class VectorStoreTests(unittest.TestCase):
    def test_search_save_load_clear(self):
        tmp = Path(tempfile.mkdtemp())
        pdf = tmp / "doc.pdf"
        make_text_pdf(pdf, ["zebra zebra zebra stripes", "apple banana cherry fruit"])
        chunks, _ = process_pdf(pdf)

        manager = VectorStoreManager(store_dir=tmp / "vs", embeddings=FakeEmbeddings())
        self.assertFalse(manager.is_ready)
        manager.add_documents(chunks)
        manager.save()

        results = manager.search("zebra", top_k=1)
        self.assertEqual(results[0][0].metadata["page"], 1)

        reloaded = VectorStoreManager(store_dir=tmp / "vs", embeddings=FakeEmbeddings())
        self.assertTrue(reloaded.load())
        self.assertEqual(reloaded.list_sources(), ["doc.pdf"])

        reloaded.clear()
        self.assertFalse(reloaded.is_ready)


class PipelineHelperTests(unittest.TestCase):
    def test_sources_deduplicated(self):
        docs = [(Document(page_content="a", metadata={"source": "x.pdf", "page": 2}), 0.1),
                (Document(page_content="b", metadata={"source": "x.pdf", "page": 2}), 0.2),
                (Document(page_content="c", metadata={"source": "x.pdf", "page": 3}), 0.3)]
        sources = RAGPipeline.build_sources(docs)
        self.assertEqual([(s.file_name, s.page) for s in sources], [("x.pdf", 2), ("x.pdf", 3)])
        self.assertIn("[Source: x.pdf, page 2]", RAGPipeline.build_context(docs))

    def test_not_found_message_constant(self):
        self.assertTrue(NOT_FOUND_MESSAGE.startswith("I could not find"))


if __name__ == "__main__":
    unittest.main()
