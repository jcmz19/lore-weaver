"""Document parsers for Markdown (.md), plain text (.txt), and Word (.docx) lore files."""

from __future__ import annotations

import io
import re
from pathlib import Path

from docx import Document as DocxDocument
from docx.document import Document as _DocxDocumentType
from docx.oxml.table import CT_Tbl
from docx.oxml.text.paragraph import CT_P
from docx.table import Table
from docx.text.paragraph import Paragraph

SUPPORTED_EXTENSIONS: frozenset[str] = frozenset({".md", ".txt", ".docx"})

_MD_H1_PATTERN = re.compile(r"^\s*#\s+(.+?)\s*#*\s*$")
_DOCX_HEADING_PATTERN = re.compile(r"^heading\s+([1-6])$", re.IGNORECASE)


def _decode_text_bytes(data: bytes) -> str:
    """Decode text bytes trying UTF-8 (with BOM) first, then GB18030/GBK fallbacks."""
    for encoding in ("utf-8-sig", "utf-8", "gb18030", "gbk"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _normalize_text(text: str) -> str:
    """Normalize line endings and trim excessive outer whitespace."""
    normalized = text.replace("\r\n", "\n").replace("\r", "\n")
    normalized = re.sub(r"\n{3,}", "\n\n", normalized)
    return normalized.strip()


def _extract_markdown_title(text: str, fallback_stem: str) -> str:
    """Extract the first top-level `# heading` from Markdown text, or fall back to stem."""
    in_code_fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            continue
        if in_code_fence:
            continue
        match = _MD_H1_PATTERN.match(line)
        if match:
            candidate = match.group(1).strip()
            if candidate:
                return candidate
    return fallback_stem or "未命名文档"


def _iter_docx_blocks(doc: _DocxDocumentType):
    """Yield Paragraph and Table objects in document reading order."""
    body = doc.element.body
    if body is None:
        return
    for child in body.iterchildren():
        if isinstance(child, CT_P):
            yield Paragraph(child, doc)
        elif isinstance(child, CT_Tbl):
            yield Table(child, doc)


def _parse_docx_bytes(data: bytes) -> str:
    """Parse a .docx binary stream into structured text preserving paragraphs and tables."""
    try:
        doc = DocxDocument(io.BytesIO(data))
    except Exception as exc:
        raise ValueError(f"Failed to parse .docx file: {exc}") from exc

    blocks: list[str] = []
    for block in _iter_docx_blocks(doc):
        if isinstance(block, Paragraph):
            text = block.text.strip()
            if not text:
                continue
            style_name = (block.style.name or "").strip() if block.style is not None else ""
            heading_match = _DOCX_HEADING_PATTERN.match(style_name)
            if heading_match:
                level = min(int(heading_match.group(1)), 4)
                blocks.append(f"{'#' * level} {text}")
            else:
                blocks.append(text)
        elif isinstance(block, Table):
            row_lines: list[str] = []
            for row in block.rows:
                cells: list[str] = []
                for cell in row.cells:
                    cell_text = " ".join(
                        p.text.strip() for p in cell.paragraphs if p.text and p.text.strip()
                    ).strip()
                    cells.append(cell_text)
                if any(cells):
                    row_lines.append(" | ".join(cells))
            if row_lines:
                blocks.append("\n".join(row_lines))

    return _normalize_text("\n\n".join(blocks))


def parse_uploaded_bytes(filename: str, data: bytes) -> tuple[str, str]:
    """Parse uploaded file bytes into `(title, text)` for `.md`, `.txt`, and `.docx`.

    Args:
        filename: Original filename including extension.
        data: Raw file bytes.

    Returns:
        Tuple of `(title, normalized_text)`.

    Raises:
        ValueError: If the file extension is unsupported or `.docx` content is invalid.
    """
    path = Path(filename)
    ext = path.suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        supported = ", ".join(sorted(SUPPORTED_EXTENSIONS))
        raise ValueError(
            f"Unsupported file extension '{ext or '<none>'}' for '{filename}'. "
            f"Supported extensions: {supported}"
        )

    fallback_title = path.stem.strip() or "未命名文档"

    if ext == ".md":
        text = _normalize_text(_decode_text_bytes(data))
        title = _extract_markdown_title(text, fallback_title)
        return title, text

    if ext == ".txt":
        text = _normalize_text(_decode_text_bytes(data))
        return fallback_title, text

    # .docx
    text = _parse_docx_bytes(data)
    return fallback_title, text


def parse_file(file_path: str | Path) -> tuple[str, str]:
    """Read and parse a local `.md`, `.txt`, or `.docx` file into `(title, text)`."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise FileNotFoundError(f"Lore document file not found: {path}")
    return parse_uploaded_bytes(path.name, path.read_bytes())
