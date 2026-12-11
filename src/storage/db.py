"""SQLite persistence layer for LoreWeaver projects, documents, chunks, chats, and images."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from src.models import (
    ChatMessageRecord,
    ChunkRecord,
    DocumentRecord,
    ImageAssetRecord,
    ProjectRecord,
    VisualPromptSpec,
)

_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS projects (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    description TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS documents (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    title TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT '人物 OC',
    source_filename TEXT NOT NULL DEFAULT '',
    content TEXT NOT NULL DEFAULT '',
    char_count INTEGER NOT NULL DEFAULT 0,
    chunk_count INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_documents_project_category
    ON documents(project_id, category);

CREATE TABLE IF NOT EXISTS chunks (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    doc_id TEXT NOT NULL,
    doc_title TEXT NOT NULL DEFAULT '',
    category TEXT NOT NULL DEFAULT '',
    section_path TEXT NOT NULL DEFAULT '',
    chunk_index INTEGER NOT NULL DEFAULT 0,
    text TEXT NOT NULL,
    metadata_json TEXT NOT NULL DEFAULT '{}',
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE,
    FOREIGN KEY (doc_id) REFERENCES documents(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chunks_project_doc
    ON chunks(project_id, doc_id, chunk_index);

CREATE INDEX IF NOT EXISTS idx_chunks_project_category
    ON chunks(project_id, category);

CREATE TABLE IF NOT EXISTS chat_messages (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    session_id TEXT NOT NULL DEFAULT 'default',
    role TEXT NOT NULL,
    mode TEXT NOT NULL DEFAULT 'qa',
    content TEXT NOT NULL,
    citations_json TEXT NOT NULL DEFAULT '[]',
    tool_calls_json TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_chat_messages_project_session
    ON chat_messages(project_id, session_id, created_at);

CREATE TABLE IF NOT EXISTS image_assets (
    id TEXT PRIMARY KEY,
    project_id TEXT NOT NULL,
    entity_name TEXT NOT NULL DEFAULT '',
    style_preset TEXT NOT NULL DEFAULT '',
    prompt TEXT NOT NULL DEFAULT '',
    negative_prompt TEXT NOT NULL DEFAULT '',
    prompt_spec_json TEXT,
    image_path TEXT NOT NULL DEFAULT '',
    model_name TEXT NOT NULL DEFAULT '',
    image_size TEXT NOT NULL DEFAULT '1024x1024',
    used_mock INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (project_id) REFERENCES projects(id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_image_assets_project_created
    ON image_assets(project_id, created_at);
"""


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _safe_json_loads(raw: str | None, default: Any) -> Any:
    if not raw:
        return default
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return default


class LoreDatabase:
    """Thread-safe SQLite database wrapper for LoreWeaver persistence."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_db()

    @contextmanager
    def _connection(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), timeout=30.0)
        conn.row_factory = sqlite3.Row
        try:
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute("PRAGMA busy_timeout = 5000;")
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_db(self) -> None:
        with self._connection() as conn:
            conn.execute("PRAGMA journal_mode = WAL;")
            conn.executescript(_SCHEMA_SQL)

    # ------------------------------------------------------------------
    # Projects
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_project(row: sqlite3.Row) -> ProjectRecord:
        return ProjectRecord(
            id=row["id"],
            name=row["name"],
            description=row["description"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get_or_create_default_project(
        self,
        name: str = "悬铃群岛：余响纪年",
        description: str = "默认世界观设定项目",
    ) -> ProjectRecord:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE name = ? ORDER BY created_at ASC, rowid ASC LIMIT 1",
                (name,),
            ).fetchone()
            if row is not None:
                return self._row_to_project(row)

        return self.create_project(name=name, description=description)

    def create_project(self, name: str, description: str = "") -> ProjectRecord:
        project = ProjectRecord(name=name, description=description)
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO projects (id, name, description, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                """,
                (
                    project.id,
                    project.name,
                    project.description,
                    project.created_at,
                    project.updated_at,
                ),
            )
        return project

    def list_projects(self) -> list[ProjectRecord]:
        with self._connection() as conn:
            rows = conn.execute(
                "SELECT * FROM projects ORDER BY created_at ASC, rowid ASC"
            ).fetchall()
        return [self._row_to_project(r) for r in rows]

    def get_project(self, project_id: str) -> ProjectRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM projects WHERE id = ?",
                (project_id,),
            ).fetchone()
        return self._row_to_project(row) if row is not None else None

    def delete_project(self, project_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM projects WHERE id = ?", (project_id,))

    # ------------------------------------------------------------------
    # Documents
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_document(row: sqlite3.Row) -> DocumentRecord:
        return DocumentRecord(
            id=row["id"],
            project_id=row["project_id"],
            title=row["title"],
            category=row["category"],
            source_filename=row["source_filename"],
            content=row["content"],
            char_count=row["char_count"],
            chunk_count=row["chunk_count"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def upsert_document(self, doc: DocumentRecord) -> DocumentRecord:
        now = _utc_now_iso()
        char_count = doc.char_count if doc.char_count > 0 else len(doc.content or "")
        persisted = doc.model_copy(update={"char_count": char_count, "updated_at": now})

        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO documents (
                    id, project_id, title, category, source_filename,
                    content, char_count, chunk_count, created_at, updated_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(id) DO UPDATE SET
                    project_id = excluded.project_id,
                    title = excluded.title,
                    category = excluded.category,
                    source_filename = excluded.source_filename,
                    content = excluded.content,
                    char_count = excluded.char_count,
                    chunk_count = excluded.chunk_count,
                    updated_at = excluded.updated_at
                """,
                (
                    persisted.id,
                    persisted.project_id,
                    persisted.title,
                    persisted.category,
                    persisted.source_filename,
                    persisted.content,
                    persisted.char_count,
                    persisted.chunk_count,
                    persisted.created_at,
                    persisted.updated_at,
                ),
            )
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (persisted.id,),
            ).fetchone()
        return self._row_to_document(row) if row is not None else persisted

    def list_documents(
        self,
        project_id: str,
        category: str | None = None,
    ) -> list[DocumentRecord]:
        with self._connection() as conn:
            if category is not None and category.strip():
                rows = conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE project_id = ? AND category = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (project_id, category),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM documents
                    WHERE project_id = ?
                    ORDER BY created_at ASC, rowid ASC
                    """,
                    (project_id,),
                ).fetchall()
        return [self._row_to_document(r) for r in rows]

    def get_document(self, doc_id: str) -> DocumentRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM documents WHERE id = ?",
                (doc_id,),
            ).fetchone()
        return self._row_to_document(row) if row is not None else None

    def get_documents_by_ids(self, doc_ids: list[str]) -> list[DocumentRecord]:
        if not doc_ids:
            return []
        placeholders = ", ".join("?" for _ in doc_ids)
        with self._connection() as conn:
            rows = conn.execute(
                f"SELECT * FROM documents WHERE id IN ({placeholders})",
                tuple(doc_ids),
            ).fetchall()
        by_id = {row["id"]: self._row_to_document(row) for row in rows}
        ordered: list[DocumentRecord] = []
        seen: set[str] = set()
        for doc_id in doc_ids:
            if doc_id in by_id and doc_id not in seen:
                ordered.append(by_id[doc_id])
                seen.add(doc_id)
        return ordered

    def delete_document(self, doc_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))

    # ------------------------------------------------------------------
    # Chunks
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_chunk(row: sqlite3.Row) -> ChunkRecord:
        metadata = _safe_json_loads(row["metadata_json"], {})
        if not isinstance(metadata, dict):
            metadata = {}
        return ChunkRecord(
            id=row["id"],
            project_id=row["project_id"],
            doc_id=row["doc_id"],
            doc_title=row["doc_title"],
            category=row["category"],
            section_path=row["section_path"],
            chunk_index=row["chunk_index"],
            text=row["text"],
            metadata=metadata,
        )

    def replace_document_chunks(self, doc_id: str, chunks: list[ChunkRecord]) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM chunks WHERE doc_id = ?", (doc_id,))
            if chunks:
                conn.executemany(
                    """
                    INSERT INTO chunks (
                        id, project_id, doc_id, doc_title, category,
                        section_path, chunk_index, text, metadata_json
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    [
                        (
                            c.id,
                            c.project_id,
                            doc_id,
                            c.doc_title,
                            c.category,
                            c.section_path,
                            c.chunk_index,
                            c.text,
                            json.dumps(c.metadata, ensure_ascii=False),
                        )
                        for c in chunks
                    ],
                )
            conn.execute(
                "UPDATE documents SET chunk_count = ?, updated_at = ? WHERE id = ?",
                (len(chunks), _utc_now_iso(), doc_id),
            )

    def list_chunks(
        self,
        project_id: str,
        doc_id: str | None = None,
        category: str | None = None,
    ) -> list[ChunkRecord]:
        clauses = ["project_id = ?"]
        params: list[Any] = [project_id]

        if doc_id is not None and doc_id.strip():
            clauses.append("doc_id = ?")
            params.append(doc_id)
        if category is not None and category.strip():
            clauses.append("category = ?")
            params.append(category)

        where_sql = " AND ".join(clauses)
        with self._connection() as conn:
            rows = conn.execute(
                f"""
                SELECT * FROM chunks
                WHERE {where_sql}
                ORDER BY doc_id ASC, chunk_index ASC
                """,
                tuple(params),
            ).fetchall()
        return [self._row_to_chunk(r) for r in rows]

    # ------------------------------------------------------------------
    # Chat Messages
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_chat_message(row: sqlite3.Row) -> ChatMessageRecord:
        citations = _safe_json_loads(row["citations_json"], [])
        tool_calls = _safe_json_loads(row["tool_calls_json"], [])
        return ChatMessageRecord(
            id=row["id"],
            project_id=row["project_id"],
            session_id=row["session_id"],
            role=row["role"],
            mode=row["mode"],
            content=row["content"],
            citations=citations if isinstance(citations, list) else [],
            tool_calls=tool_calls if isinstance(tool_calls, list) else [],
            created_at=row["created_at"],
        )

    def add_chat_message(self, msg: ChatMessageRecord) -> ChatMessageRecord:
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO chat_messages (
                    id, project_id, session_id, role, mode,
                    content, citations_json, tool_calls_json, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    msg.id,
                    msg.project_id,
                    msg.session_id,
                    msg.role,
                    msg.mode,
                    msg.content,
                    json.dumps(msg.citations, ensure_ascii=False),
                    json.dumps(msg.tool_calls, ensure_ascii=False),
                    msg.created_at,
                ),
            )
        return msg

    def list_chat_messages(
        self,
        project_id: str,
        session_id: str = "default",
        limit: int = 100,
    ) -> list[ChatMessageRecord]:
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_messages
                WHERE project_id = ? AND session_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (project_id, session_id, limit),
            ).fetchall()
        rows.reverse()
        return [self._row_to_chat_message(r) for r in rows]

    def clear_chat_messages(self, project_id: str, session_id: str = "default") -> None:
        with self._connection() as conn:
            conn.execute(
                "DELETE FROM chat_messages WHERE project_id = ? AND session_id = ?",
                (project_id, session_id),
            )

    # ------------------------------------------------------------------
    # Image Assets
    # ------------------------------------------------------------------

    @staticmethod
    def _row_to_image_asset(row: sqlite3.Row) -> ImageAssetRecord:
        prompt_spec: VisualPromptSpec | None = None
        raw_spec = row["prompt_spec_json"]
        if raw_spec:
            parsed = _safe_json_loads(raw_spec, None)
            if isinstance(parsed, dict):
                prompt_spec = VisualPromptSpec.model_validate(parsed)
        return ImageAssetRecord(
            id=row["id"],
            project_id=row["project_id"],
            entity_name=row["entity_name"],
            style_preset=row["style_preset"],
            prompt=row["prompt"],
            negative_prompt=row["negative_prompt"],
            prompt_spec=prompt_spec,
            image_path=row["image_path"],
            model_name=row["model_name"],
            image_size=row["image_size"],
            used_mock=bool(row["used_mock"]),
            created_at=row["created_at"],
        )

    def add_image_asset(self, asset: ImageAssetRecord) -> ImageAssetRecord:
        spec_json = (
            asset.prompt_spec.model_dump_json()
            if asset.prompt_spec is not None
            else None
        )
        with self._connection() as conn:
            conn.execute(
                """
                INSERT INTO image_assets (
                    id, project_id, entity_name, style_preset, prompt,
                    negative_prompt, prompt_spec_json, image_path, model_name,
                    image_size, used_mock, created_at
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    asset.id,
                    asset.project_id,
                    asset.entity_name,
                    asset.style_preset,
                    asset.prompt,
                    asset.negative_prompt,
                    spec_json,
                    asset.image_path,
                    asset.model_name,
                    asset.image_size,
                    int(bool(asset.used_mock)),
                    asset.created_at,
                ),
            )
        return asset

    def get_image_asset(self, asset_id: str) -> ImageAssetRecord | None:
        with self._connection() as conn:
            row = conn.execute(
                "SELECT * FROM image_assets WHERE id = ?",
                (asset_id,),
            ).fetchone()
        return self._row_to_image_asset(row) if row is not None else None

    def list_image_assets(
        self,
        project_id: str,
        limit: int = 50,
    ) -> list[ImageAssetRecord]:
        if limit <= 0:
            return []
        with self._connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM image_assets
                WHERE project_id = ?
                ORDER BY created_at DESC, rowid DESC
                LIMIT ?
                """,
                (project_id, limit),
            ).fetchall()
        return [self._row_to_image_asset(r) for r in rows]

    def delete_image_asset(self, asset_id: str) -> None:
        with self._connection() as conn:
            conn.execute("DELETE FROM image_assets WHERE id = ?", (asset_id,))
