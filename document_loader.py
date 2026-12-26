"""Read PDF/TXT files and split them into token-sized chunks with metadata."""
import hashlib
import io
import re
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from pypdf import PdfReader

CHUNK_TOKENS = 200     # target chunk size, measured in model tokens
OVERLAP_TOKENS = 40    # tokens repeated between neighbouring chunks

# Numbered headings such as "4 Incident Management" or "4.2 Severity Levels"
HEADING = re.compile(r"^(\d+(?:\.\d+)?) ([A-Z][^\n]{2,80})$", re.MULTILINE)


def file_hash(data: bytes) -> str:
    """SHA-256 of the file bytes: identical files get identical hashes."""
    return hashlib.sha256(data).hexdigest()


def extract_pages(filename: str, data: bytes):
    """Return a list of {"page": int | None, "text": str}.

    PDFs keep their real page numbers. TXT files have no pages, so page is None."""
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf":
        reader = PdfReader(io.BytesIO(data))
        pages = [{"page": i, "text": page.extract_text() or ""}
                 for i, page in enumerate(reader.pages, start=1)]
    elif suffix == ".txt":
        try:
            text = data.decode("utf-8")
        except UnicodeDecodeError:
            text = data.decode("latin-1")
        pages = [{"page": None, "text": text}]
    else:
        raise ValueError(f"Unsupported file type '{suffix}'. Upload a PDF or TXT file.")

    if not any(p["text"].strip() for p in pages):
        raise ValueError(f"No extractable text found in {filename}. "
                         "Scanned PDFs need OCR, which this app does not do.")
    return pages


def make_splitter(tokenizer):
    """RecursiveCharacterTextSplitter that measures length in model tokens.

    It tries to split on paragraphs first, then lines, then words, so chunks
    break at natural boundaries whenever possible."""
    return RecursiveCharacterTextSplitter.from_huggingface_tokenizer(
        tokenizer,
        chunk_size=CHUNK_TOKENS,
        chunk_overlap=OVERLAP_TOKENS,
        separators=["\n\n", "\n", ". ", " ", ""],
    )


def chunk_document(filename: str, data: bytes, tokenizer):
    """Split a document into chunks. Each chunk carries its source metadata:
    document name, page number, nearest section heading and token count."""
    doc_hash = file_hash(data)
    splitter = make_splitter(tokenizer)
    chunks = []
    current_section = ""  # headings carry over from one page to the next

    for page in extract_pages(filename, data):
        text = page["text"]
        headings = [(m.start(), f"{m.group(1)} {m.group(2).strip()}")
                    for m in HEADING.finditer(text)]

        cursor = 0
        for piece in splitter.split_text(text):
            # Where does this chunk sit in the page? (chunks overlap, so search
            # forward from just after the previous chunk's start)
            start = text.find(piece, cursor)
            if start == -1:
                start = max(text.find(piece[:40], cursor), cursor)
            cursor = start + 1
            end = start + len(piece)

            # Sections = the section the chunk starts in, plus any section whose
            # heading appears inside the chunk (a 200-token chunk can span two)
            first = current_section
            for pos, title in headings:
                if pos <= start:
                    first = title
            inside = [title for pos, title in headings if start < pos < end]
            sections = ([first] if first else []) + inside
            meta = {
                "source": filename,
                "doc_hash": doc_hash,
                "chunk_index": len(chunks),
                "section": " | ".join(sections),
                "token_count": len(tokenizer(piece)["input_ids"]),
            }
            if page["page"] is not None:
                meta["page"] = page["page"]
            chunks.append({"id": f"{doc_hash[:12]}-{len(chunks):04d}",
                           "text": piece, "metadata": meta})

        if headings:
            current_section = headings[-1][1]

    return chunks
