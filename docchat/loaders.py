"""Turn uploaded files into LangChain Documents.

Each Document keeps the metadata needed to cite it later: the file name and, for PDFs, the page.
"""

from io import BytesIO
from pathlib import PurePath

from docx import Document as open_docx
from docx.table import Table
from langchain_core.documents import Document
from pypdf import PdfReader

from docchat import config


class DocumentError(ValueError):
    """A file cannot be used. The message is safe to show to the user."""


def load_document(filename: str, data: bytes) -> list[Document]:
    """Extract the text of a file, choosing the parser by extension."""
    extension = PurePath(filename).suffix.lower()
    loader = _LOADERS.get(extension)
    if loader is None:
        supported = ", ".join(SUPPORTED_EXTENSIONS)
        raise DocumentError(f"{filename}: unsupported file type. Use one of: {supported}.")
    if len(data) > config.MAX_FILE_MB * 1024 * 1024:
        raise DocumentError(f"{filename}: larger than the {config.MAX_FILE_MB} MB limit.")

    try:
        sections = loader(data)
    except DocumentError as error:
        raise DocumentError(f"{filename}: {error}") from error
    except Exception as error:  # Parsers raise many different errors on corrupted files.
        raise DocumentError(f"{filename}: the file is corrupted or could not be read.") from error

    documents = [
        Document(page_content=text, metadata={"source": filename, **metadata})
        for raw_text, metadata in sections
        if (text := _clean(raw_text))
    ]
    if not documents:
        raise DocumentError(f"{filename}: no text found. Scanned documents are not supported yet.")
    return documents


def _clean(text: str) -> str:
    """Remove characters that PDFs sometimes contain and Postgres cannot store."""
    return text.replace("\x00", "").encode("utf-8", errors="ignore").decode("utf-8").strip()


def _load_pdf(data: bytes) -> list[tuple[str, dict]]:
    reader = PdfReader(BytesIO(data))
    # Some PDFs are encrypted with an empty password and open normally.
    if reader.is_encrypted and not reader.decrypt(""):
        raise DocumentError("the PDF is password-protected.")
    return [
        (page.extract_text() or "", {"page": number})
        for number, page in enumerate(reader.pages, start=1)
    ]


def _load_docx(data: bytes) -> list[tuple[str, dict]]:
    blocks = []
    for block in open_docx(BytesIO(data)).iter_inner_content():
        if isinstance(block, Table):
            blocks.extend(" | ".join(cell.text for cell in row.cells) for row in block.rows)
        else:
            blocks.append(block.text)
    return [("\n".join(blocks), {})]


def _load_text(data: bytes) -> list[tuple[str, dict]]:
    try:
        return [(data.decode("utf-8-sig"), {})]
    except UnicodeDecodeError:
        return [(data.decode("cp1252", errors="replace"), {})]


_LOADERS = {
    ".pdf": _load_pdf,
    ".docx": _load_docx,
    ".txt": _load_text,
    ".md": _load_text,
}
SUPPORTED_EXTENSIONS = tuple(_LOADERS)
