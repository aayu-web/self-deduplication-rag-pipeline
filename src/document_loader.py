
from pathlib import Path
import fitz
from docx import Document


def load_txt(file_path: Path) -> list[dict]:
    text = file_path.read_text(encoding="utf-8", errors="replace")

    return [
        {
            "page_number": 1,
            "text": text
        }
    ]


def load_pdf(file_path: Path) -> list[dict]:
    pages = []

    with fitz.open(file_path) as pdf:
        for page_number, page in enumerate(pdf, start=1):
            text = page.get_text("text")

            pages.append({
                "page_number": page_number,
                "text": text
            })

    return pages


def load_docx(file_path: Path) -> list[dict]:
    document = Document(file_path)

    paragraphs = [
        paragraph.text
        for paragraph in document.paragraphs
        if paragraph.text.strip()
    ]

    text = "\n".join(paragraphs)

    return [
        {
            "page_number": 1,
            "text": text
        }
    ]


def load_document(file_path: Path) -> list[dict]:

    extension = file_path.suffix.lower()

    if extension == ".txt":
        return load_txt(file_path)

    elif extension == ".pdf":
        return load_pdf(file_path)

    elif extension == ".docx":
        return load_docx(file_path)

    else:
        raise ValueError(
            f"Unsupported file format: {extension}"
        )
