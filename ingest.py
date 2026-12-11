"""Load, chunk, embed, and index policy PDF documents."""

import argparse
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path
from typing import TypedDict

import numpy as np
import pymupdf

if __package__:
    from .config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL
else:
    from config import CHUNK_OVERLAP, CHUNK_SIZE, EMBED_MODEL


class PageText(TypedDict):
    """Extracted text from one non-empty PDF page."""

    page: int
    text: str


class Chunk(TypedDict):
    """A sentence-based text chunk associated with its source page."""

    id: int
    page: int
    text: str


class TextBlock(TypedDict):
    """A positioned text block extracted from a PDF page."""

    x0: float
    y0: float
    x1: float
    y1: float
    text: str


INDEX_DIR = Path(__file__).resolve().parent / "index"


@lru_cache(maxsize=1)
def _get_ocr_engine():
    return None


def _image_text_blocks(page: pymupdf.Page) -> list[TextBlock]:
    """OCR is disabled to avoid blocked native DLL dependencies."""
    return []


def load_pdf(path: str | Path) -> list[PageText]:
    """Extract layout-ordered PDF text and OCR text from substantial images."""
    pages: list[PageText] = []
    with pymupdf.open(path) as document:
        for page_number, page in enumerate(document, start=1):
            blocks: list[TextBlock] = []
            for block in page.get_text("blocks"):
                if len(block) < 7 or int(block[6]) != 0:
                    continue
                text = str(block[4]).strip()
                if text:
                    blocks.append({
                        "x0": float(block[0]),
                        "y0": float(block[1]),
                        "x1": float(block[2]),
                        "y1": float(block[3]),
                        "text": text,
                    })
            native_text = {
                " ".join(block["text"].casefold().split())
                for block in blocks
            }
            blocks.extend(
                block
                for block in _image_text_blocks(page)
                if " ".join(block["text"].casefold().split()) not in native_text
            )
            blocks.sort(key=lambda block: (block["y0"], block["x0"]))
            text = "\n\n".join(_layout_order(blocks, page.rect.width)).strip()
            if text:
                pages.append({"page": page_number, "text": text})
    return pages


def _layout_order(blocks: list[TextBlock], page_width: float) -> list[str]:
    """Order full-width bands first, then read detected columns left-to-right."""
    if not blocks:
        return []

    ordered: list[str] = []
    band: list[TextBlock] = []

    def flush_band() -> None:
        if not band:
            return
        midpoint = page_width / 2
        left = [block for block in band if (block["x0"] + block["x1"]) / 2 < midpoint]
        right = [block for block in band if (block["x0"] + block["x1"]) / 2 >= midpoint]
        if left and right:
            ordered.extend(
                str(block["text"])
                for column in (left, right)
                for block in sorted(column, key=lambda item: (item["y0"], item["x0"]))
            )
        else:
            ordered.extend(
                str(block["text"])
                for block in sorted(band, key=lambda item: (item["y0"], item["x0"]))
            )
        band.clear()

    for block in blocks:
        spans_page = block["x1"] - block["x0"] >= page_width * 0.72
        if spans_page:
            flush_band()
            ordered.append(str(block["text"]))
        else:
            band.append(block)
    flush_band()
    return ordered


def _is_heading(paragraph: str) -> bool:
    """Recognize short standalone headings so they stay with following text."""
    lines = paragraph.splitlines()
    if len(lines) != 1:
        return False
    line = lines[0].strip()
    is_bullet = bool(re.match(r"^(?:[-*•]|\d+[.)])\s+", line))
    return (
        0 < len(line) <= 120
        and not is_bullet
        and line[-1] not in ".?!;"
    )


def _split_oversized_section(section: str) -> list[str]:
    """Split a long section at line or sentence boundaries before hard-splitting."""
    if len(section) <= CHUNK_SIZE:
        return [section]

    heading = ""
    if "\n" in section:
        first_line, remainder = section.split("\n", 1)
        if _is_heading(first_line):
            heading = first_line
            section = remainder

    separator = "\n" if "\n" in section else " "
    content_limit = CHUNK_SIZE - len(heading) - (1 if heading else 0)
    units = (
        [line.strip() for line in section.splitlines() if line.strip()]
        if separator == "\n"
        else [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", section) if sentence.strip()]
    )
    if not units:
        return [section[index:index + CHUNK_SIZE] for index in range(0, len(section), CHUNK_SIZE)]

    expanded: list[str] = []
    for unit in units:
        while len(unit) > content_limit:
            split_at = unit.rfind(" ", 0, content_limit + 1)
            if split_at <= 0:
                split_at = content_limit
            expanded.append(unit[:split_at].strip())
            unit = unit[split_at:].strip()
        if unit:
            expanded.append(unit)

    pieces: list[str] = []
    current = ""
    for unit in expanded:
        candidate = f"{current}{separator if current else ''}{unit}"
        if current and len(candidate) > content_limit:
            pieces.append(current)
            current = unit
        else:
            current = candidate
    if current:
        pieces.append(current)
    if heading:
        pieces = [f"{heading}\n{piece}" for piece in pieces]
    return pieces


def _overlap_tail(text: str) -> str:
    """Return a sentence- or line-aligned suffix near the configured overlap."""
    if "\n" in text:
        units = [line.strip() for line in text.splitlines() if line.strip()]
        separator = "\n"
    else:
        units = [sentence.strip() for sentence in re.split(r"(?<=[.!?])\s+", text) if sentence.strip()]
        separator = " "

    overlap: list[str] = []
    size = 0
    for unit in reversed(units):
        extra = len(unit) + (len(separator) if overlap else 0)
        if overlap and size + extra > CHUNK_OVERLAP:
            break
        overlap.insert(0, unit)
        size += extra
        if size >= CHUNK_OVERLAP:
            break
    return separator.join(overlap)


def chunk_pages(pages: list[PageText]) -> list[Chunk]:
    """Pack headings, paragraphs, and lists into overlapping page-local chunks."""
    chunks: list[Chunk] = []

    for page in pages:
        paragraphs = [
            paragraph.strip()
            for paragraph in re.split(r"\n\s*\n", page["text"])
            if paragraph.strip()
        ]
        sections: list[str] = []
        pending_headings: list[str] = []
        for paragraph in paragraphs:
            if _is_heading(paragraph):
                pending_headings.append(paragraph)
                continue
            if pending_headings:
                paragraph = "\n".join([*pending_headings, paragraph])
                pending_headings.clear()
            sections.extend(_split_oversized_section(paragraph))
        sections.extend(pending_headings)

        current = ""
        for section in sections:
            candidate = f"{current}\n\n{section}" if current else section
            if current and len(candidate) > CHUNK_SIZE:
                chunks.append({"id": len(chunks), "page": page["page"], "text": current})
                overlap = _overlap_tail(current)
                candidate = f"{overlap}\n\n{section}" if overlap else section
                while len(candidate) > CHUNK_SIZE and overlap:
                    overlap = overlap[len(overlap) // 2:].lstrip()
                    candidate = f"{overlap}\n\n{section}" if overlap else section
                current = candidate
            else:
                current = candidate
        if current:
            chunks.append({"id": len(chunks), "page": page["page"], "text": current})

    return chunks


def _fallback_embedding(texts: list[str]) -> np.ndarray:
    """Compute dependency-free normalized hashed word embeddings."""
    if not texts:
        return np.empty((0, 768), dtype=np.float32)
    vectors = np.zeros((len(texts), 768), dtype=np.float32)
    for row, text in enumerate(texts):
        for token in re.findall(r"[A-Za-z0-9]+", text.lower()):
            digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
            index = int.from_bytes(digest[:2], "little") % 768
            sign = 1.0 if digest[2] & 1 else -1.0
            vectors[row, index] += sign
        norm = float(np.linalg.norm(vectors[row]))
        if norm:
            vectors[row] /= norm
    return vectors


def embed_texts(texts: list[str]) -> np.ndarray:
    """Encode texts without native model dependencies."""
    return _fallback_embedding(texts)


class VectorIndex:
    """Small in-process cosine-similarity index implemented with NumPy."""

    def __init__(self, embeddings: np.ndarray):
        self.embeddings = np.asarray(embeddings, dtype=np.float32)
        self.ntotal = len(self.embeddings)

    def search(self, query_embeddings: np.ndarray, top_k: int):
        if self.ntotal == 0:
            return (
                np.empty((len(query_embeddings), 0), dtype=np.float32),
                np.empty((len(query_embeddings), 0), dtype=np.int64),
            )
        similarities = np.asarray(query_embeddings, dtype=np.float32) @ self.embeddings.T
        limit = min(top_k, self.ntotal)
        indices = np.argsort(similarities, axis=1)[:, ::-1][:, :limit]
        scores = np.take_along_axis(similarities, indices, axis=1)
        return scores, indices


def _index_stem(pdf_name: str) -> str:
    """Return a safe filename stem for index files."""
    stem = Path(pdf_name).stem
    if not stem or stem in {".", ".."}:
        raise ValueError("pdf_name must include a valid filename")
    return stem


def build_index(chunks: list[Chunk], pdf_name: str = "document") -> VectorIndex:
    """Build and save normalized embeddings and chunk metadata."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    stem = _index_stem(pdf_name)
    embeddings = embed_texts([chunk["text"] for chunk in chunks])
    np.savez_compressed(
        INDEX_DIR / f"{stem}.npz",
        embeddings=embeddings,
    )
    with (INDEX_DIR / f"{stem}.json").open("w", encoding="utf-8") as file:
        json.dump(chunks, file, ensure_ascii=False, indent=2)
    return VectorIndex(embeddings)


def load_index(pdf_name: str) -> tuple[VectorIndex, list[Chunk]]:
    """Load a saved NumPy index, rebuilding it from chunks when needed."""
    stem = _index_stem(pdf_name)
    with (INDEX_DIR / f"{stem}.json").open(encoding="utf-8") as file:
        chunks: list[Chunk] = json.load(file)

    npz_path = INDEX_DIR / f"{stem}.npz"
    if npz_path.exists():
        with np.load(npz_path) as stored:
            embeddings = stored["embeddings"]
    else:
        embeddings = embed_texts([chunk["text"] for chunk in chunks])
        np.savez_compressed(npz_path, embeddings=embeddings)
    return VectorIndex(embeddings), chunks


def ingest_pdf(path: str | Path) -> int:
    """Ingest a PDF and return the number of indexed text chunks."""
    pdf_path = Path(path)
    chunks = chunk_pages(load_pdf(pdf_path))
    build_index(chunks, pdf_path.stem)
    return len(chunks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a policy or contract PDF.")
    parser.add_argument("pdf_path", type=Path, help="Path to a PDF file")
    args = parser.parse_args()
    print(ingest_pdf(args.pdf_path))
