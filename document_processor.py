"""
document_processor.py
---------------------
Everything related to turning a PDF file into small, searchable chunks.

Pipeline steps handled here:
    PDF file -> text extraction (page by page) -> text cleaning -> chunking

Each chunk is a LangChain `Document` object that carries:
    - page_content: the chunk text
    - metadata["source"]: the PDF filename (used for citations)
    - metadata["page"]: the 1-based page number (used for citations)
"""

import re
from pathlib import Path

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader
from pypdf.errors import PdfReadError

DEFAULT_CHUNK_SIZE = 1000     # max characters per chunk
DEFAULT_CHUNK_OVERLAP = 200   # characters shared between neighbouring chunks
MIN_PAGE_CHARACTERS = 20      # pages with less text than this count as "empty"


class DocumentProcessingError(Exception):
    """Raised when a PDF cannot be read or contains no usable text."""


def save_uploaded_file(file_name: str, file_bytes: bytes, upload_dir: Path) -> Path:
    """Save an uploaded file to disk and return its path.

    Path(file_name).name strips any folder parts, so a malicious name such as
    '../../secret.pdf' cannot write outside the upload folder.
    """
    upload_dir.mkdir(parents=True, exist_ok=True)
    safe_name = Path(file_name).name
    destination = upload_dir / safe_name
    destination.write_bytes(file_bytes)
    return destination


def clean_text(raw_text: str) -> str:
    """Tidy text extracted from a PDF.

    PDFs often contain odd spacing, hyphenated line breaks and blank lines.
    We fix the most common issues so the embedding model sees cleaner text.
    """
    text = raw_text.replace("\x00", " ")           # remove null characters
    text = re.sub(r"-\n(\w)", r"\1", text)         # join words split with a hyphen at a line end
    text = re.sub(r"[ \t]+", " ", text)            # collapse repeated spaces/tabs
    text = re.sub(r"\n{3,}", "\n\n", text)         # collapse many blank lines into one
    return text.strip()


def extract_pages(pdf_path: Path) -> list[Document]:
    """Read a PDF and return one Document per page that contains text.

    Raises:
        DocumentProcessingError: if the file is not a valid PDF, is password
        protected, or has no extractable text (for example a scanned PDF).
    """
    try:
        reader = PdfReader(str(pdf_path))
        if reader.is_encrypted:
            # Many "encrypted" PDFs open with an empty password.
            if reader.decrypt("") == 0:
                raise DocumentProcessingError(
                    f"'{pdf_path.name}' is password protected and cannot be read."
                )
        total_pages = len(reader.pages)
    except DocumentProcessingError:
        raise
    except (PdfReadError, OSError, ValueError, KeyError) as error:
        raise DocumentProcessingError(
            f"'{pdf_path.name}' is not a valid PDF file ({error})."
        ) from error
    except Exception as error:  # pypdf can raise many different error types
        raise DocumentProcessingError(
            f"Could not open '{pdf_path.name}': {error}"
        ) from error

    if total_pages == 0:
        raise DocumentProcessingError(f"'{pdf_path.name}' has no pages.")

    page_documents: list[Document] = []
    for page_index, page in enumerate(reader.pages):
        try:
            page_text = clean_text(page.extract_text() or "")
        except Exception:
            continue  # skip a single broken page instead of failing the whole file
        if len(page_text) >= MIN_PAGE_CHARACTERS:
            page_documents.append(
                Document(
                    page_content=page_text,
                    metadata={"source": pdf_path.name, "page": page_index + 1},
                )
            )

    if not page_documents:
        raise DocumentProcessingError(
            f"'{pdf_path.name}' contains no extractable text. It may be a scanned "
            "PDF (images of text). OCR is not supported in this version."
        )
    return page_documents


def split_documents(
    page_documents: list[Document],
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[Document]:
    """Split page-level Documents into smaller overlapping chunks.

    The splitter tries to break text at paragraph boundaries first, then
    lines, then spaces, then single characters. Metadata (source and page)
    is copied automatically onto every chunk.
    """
    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than 0.")
    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("chunk_overlap must be 0 or more and smaller than chunk_size.")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", " ", ""],
    )
    return splitter.split_documents(page_documents)


def process_pdf(
    pdf_path: Path,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    chunk_overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> tuple[list[Document], int]:
    """Full processing for one PDF.

    Returns:
        (chunks, number_of_pages_with_text)
    """
    pages = extract_pages(pdf_path)
    chunks = split_documents(pages, chunk_size, chunk_overlap)
    return chunks, len(pages)
