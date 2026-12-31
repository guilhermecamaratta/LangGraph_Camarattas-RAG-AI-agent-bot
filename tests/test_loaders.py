from io import BytesIO

import docx
import pytest
from conftest import make_pdf
from pypdf import PdfReader, PdfWriter

from docchat import config
from docchat.loaders import DocumentError, load_document


def test_pdf_keeps_page_numbers():
    documents = load_document("report.pdf", make_pdf("First page", "Second page"))

    assert [d.page_content for d in documents] == ["First page", "Second page"]
    assert [d.metadata for d in documents] == [
        {"source": "report.pdf", "page": 1},
        {"source": "report.pdf", "page": 2},
    ]


def test_docx_includes_paragraphs_and_tables():
    file = docx.Document()
    file.add_paragraph("Price list")
    table = file.add_table(rows=1, cols=2)
    table.cell(0, 0).text, table.cell(0, 1).text = "Widget", "10 USD"
    buffer = BytesIO()
    file.save(buffer)

    [document] = load_document("prices.docx", buffer.getvalue())

    assert document.page_content == "Price list\nWidget | 10 USD"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252"])
def test_text_encodings(encoding):
    [document] = load_document("notes.TXT", "Informação".encode(encoding))

    assert document.page_content == "Informação"


def test_password_protected_pdf():
    writer = PdfWriter(clone_from=PdfReader(BytesIO(make_pdf("Secret"))))
    writer.encrypt("password", algorithm="RC4-128")
    buffer = BytesIO()
    writer.write(buffer)

    with pytest.raises(DocumentError, match="password-protected"):
        load_document("secret.pdf", buffer.getvalue())


def test_characters_that_postgres_rejects_are_removed():
    [document] = load_document("notes.txt", b"null\x00 byte")

    assert document.page_content == "null byte"


@pytest.mark.parametrize(
    ("filename", "data", "message"),
    [
        ("image.png", b"data", "unsupported file type"),
        ("broken.pdf", b"not a pdf", "could not be read"),
        ("broken.docx", b"not a docx", "could not be read"),
        ("scanned.pdf", make_pdf(""), "no text found"),
        ("empty.txt", b"  \n", "no text found"),
        ("big.txt", b"a" * (config.MAX_FILE_MB * 1024 * 1024 + 1), "MB limit"),
    ],
)
def test_unusable_files_explain_why(filename, data, message):
    with pytest.raises(DocumentError, match=message) as error:
        load_document(filename, data)
    assert str(error.value).startswith(filename)
