"""Markdown heading-aware and sliding-window document chunker for LoreWeaver."""

from __future__ import annotations

import re

from src.models import ChunkRecord, DocumentRecord

_HEADING_PATTERN = re.compile(r"^(#{1,4})\s+(.+?)\s*#*\s*$")
_SENTENCE_END_CHARS = frozenset("。！？!?；;")
_SOFT_BREAK_CHARS = frozenset("，、, \t")


def _split_markdown_sections(content: str, default_section: str) -> list[tuple[str, str]]:
    """Split text into `(section_path, section_text)` pairs following Markdown headings."""
    lines = content.split("\n")
    heading_stack: dict[int, str] = {}
    sections: list[tuple[str, str]] = []

    current_path = default_section or "正文"
    current_heading_line: str | None = None
    body_lines: list[str] = []
    in_code_fence = False

    def _flush() -> None:
        body = "\n".join(body_lines).strip()
        if not body:
            return
        if current_heading_line:
            section_text = f"{current_heading_line}\n{body}"
        else:
            section_text = body
        sections.append((current_path, section_text))

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("```"):
            in_code_fence = not in_code_fence
            body_lines.append(line)
            continue

        if not in_code_fence:
            match = _HEADING_PATTERN.match(line)
            if match:
                _flush()
                body_lines = []

                level = len(match.group(1))
                heading_title = match.group(2).strip()
                heading_stack[level] = heading_title
                for deeper in [k for k in heading_stack if k > level]:
                    del heading_stack[deeper]

                current_path = " > ".join(
                    heading_stack[lvl] for lvl in sorted(heading_stack)
                )
                current_heading_line = f"{'#' * level} {heading_title}"
                continue

        body_lines.append(line)

    _flush()

    # Fallback when document contains only headings without body lines
    if not sections and content.strip():
        fallback_path = current_path or default_section or "正文"
        sections.append((fallback_path, content.strip()))

    return sections


def _find_split_point(text: str, start: int, end: int, min_end: int) -> int:
    """Choose a natural break point in `(min_end, end]` avoiding mid-sentence cuts."""
    window = text[start:end]
    min_offset = max(1, min_end - start)

    # 1. Paragraph break (\n\n)
    para_idx = window.rfind("\n\n", min_offset)
    if para_idx != -1:
        return start + para_idx + 2

    # 2. Line break (\n)
    nl_idx = window.rfind("\n", min_offset)
    if nl_idx != -1:
        return start + nl_idx + 1

    # 3. Sentence boundary (Chinese/English punctuation)
    for pos in range(len(window) - 1, min_offset - 1, -1):
        ch = window[pos]
        if ch in _SENTENCE_END_CHARS:
            return start + pos + 1
        if ch == "." and (pos + 1 == len(window) or window[pos + 1].isspace()):
            return start + pos + 1

    # 4. Soft break (comma / space)
    for pos in range(len(window) - 1, min_offset - 1, -1):
        if window[pos] in _SOFT_BREAK_CHARS:
            return start + pos + 1

    # 5. Hard cut fallback
    return end


def _sliding_window_split(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split a long section into overlapping windows while preserving sentence boundaries."""
    cleaned = text.strip()
    if not cleaned:
        return []
    if len(cleaned) <= chunk_size:
        return [cleaned]

    chunks: list[str] = []
    n = len(cleaned)
    start = 0

    while start < n:
        # Trim leading whitespace on subsequent windows
        while start < n and cleaned[start].isspace():
            start += 1
        if start >= n:
            break

        end = min(start + chunk_size, n)
        if end < n:
            min_end = start + max(1, min(chunk_size // 2, chunk_size - chunk_overlap))
            cut = _find_split_point(cleaned, start, end, min_end=min_end)
            if cut <= start:
                cut = end
        else:
            cut = n

        piece = cleaned[start:cut].strip()
        if piece:
            chunks.append(piece)

        if cut >= n:
            break

        next_start = max(cut - chunk_overlap, start + 1)
        start = next_start

    return chunks


def chunk_document(
    doc: DocumentRecord,
    chunk_size: int = 500,
    chunk_overlap: int = 80,
) -> list[ChunkRecord]:
    """Split a `DocumentRecord` into deterministic heading-aware `ChunkRecord`s.

    Args:
        doc: Source document record.
        chunk_size: Maximum character length per chunk.
        chunk_overlap: Character overlap between adjacent windows within a long section.

    Returns:
        Ordered list of `ChunkRecord` with deterministic IDs `f"{doc.id}_c{idx:04d}"`.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if chunk_overlap < 0:
        raise ValueError(f"chunk_overlap must be non-negative, got {chunk_overlap}")

    effective_overlap = min(chunk_overlap, max(0, chunk_size - 1))
    content = (doc.content or "").replace("\r\n", "\n").replace("\r", "\n").strip()
    if not content:
        return []

    sections = _split_markdown_sections(content, default_section=doc.title)
    records: list[ChunkRecord] = []

    idx = 0
    for section_path, section_text in sections:
        pieces = _sliding_window_split(
            section_text,
            chunk_size=chunk_size,
            chunk_overlap=effective_overlap,
        )
        for piece in pieces:
            records.append(
                ChunkRecord(
                    id=f"{doc.id}_c{idx:04d}",
                    project_id=doc.project_id,
                    doc_id=doc.id,
                    doc_title=doc.title,
                    category=doc.category,
                    section_path=section_path,
                    chunk_index=idx,
                    text=piece,
                    metadata={
                        "source_filename": doc.source_filename,
                        "char_count": len(piece),
                    },
                )
            )
            idx += 1

    return records
