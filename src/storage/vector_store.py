"""Hybrid Vector (ChromaDB) + BM25 (jieba + CJK bigrams) + RRF retrieval engine."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import chromadb
import jieba
from rank_bm25 import BM25Okapi

from src.api_client import LoreAPIClient
from src.config import AppConfig
from src.models import ChunkRecord, DocumentRecord, RetrievedChunk
from src.rag.chunker import chunk_document
from src.rag.parser import parse_file
from src.storage.db import LoreDatabase

_PURE_PUNCT_RE = re.compile(r"^[\W_]+$")
_CJK_RUN_RE = re.compile(r"[\u4e00-\u9fff]+")


def tokenize_for_bm25(text: str) -> list[str]:
    """Tokenize Chinese/English lore text with jieba words + CJK character bigrams."""
    if not text:
        return []

    tokens: list[str] = []
    for raw in jieba.lcut(text):
        cleaned = raw.strip().lower()
        if not cleaned or _PURE_PUNCT_RE.match(cleaned):
            continue
        tokens.append(cleaned)

    # Add CJK character bigrams for high recall on custom fantasy proper nouns
    for match in _CJK_RUN_RE.finditer(text):
        run = match.group(0)
        if len(run) >= 2:
            for i in range(len(run) - 1):
                tokens.append(f"bg:{run[i : i + 2]}")

    return tokens


class HybridVectorStore:
    """Persistent hybrid retrieval engine combining ChromaDB cosine search and BM25 + RRF."""

    COLLECTION_NAME = "lore_chunks"

    def __init__(
        self,
        config: AppConfig,
        api_client: LoreAPIClient,
        db: LoreDatabase,
    ) -> None:
        self.config = config
        self.api_client = api_client
        self.db = db

        self.config.chroma_dir.mkdir(parents=True, exist_ok=True)
        self._chroma_client = chromadb.PersistentClient(path=str(self.config.chroma_dir))
        self._collection = self._chroma_client.get_or_create_collection(
            name=self.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

        # Cached per project_id: (chunks, tokenized_corpus, bm25_index)
        self._bm25_cache: dict[str, tuple[list[ChunkRecord], list[list[str]], BM25Okapi]] = {}

    # ------------------------------------------------------------------
    # Internal Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _chunk_search_text(chunk: ChunkRecord) -> str:
        header_parts = [part for part in (chunk.doc_title, chunk.section_path) if part]
        if header_parts:
            return f"{' | '.join(header_parts)}\n{chunk.text}"
        return chunk.text

    @staticmethod
    def _build_where_filter(
        project_id: str,
        categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> dict[str, Any]:
        conditions: list[dict[str, Any]] = [{"project_id": project_id}]

        if categories:
            clean_cats = [c for c in dict.fromkeys(categories) if c]
            if clean_cats:
                conditions.append({"category": {"$in": clean_cats}})

        if doc_ids:
            clean_docs = [d for d in dict.fromkeys(doc_ids) if d]
            if clean_docs:
                conditions.append({"doc_id": {"$in": clean_docs}})

        if len(conditions) == 1:
            return conditions[0]
        return {"$and": conditions}

    def _invalidate_bm25_cache(self, project_id: str | None = None) -> None:
        if project_id is None:
            self._bm25_cache.clear()
        else:
            self._bm25_cache.pop(project_id, None)

    def _delete_doc_vectors(self, doc_id: str) -> None:
        if self._collection.count() == 0:
            return
        existing = self._collection.get(where={"doc_id": doc_id}, include=[])
        existing_ids = existing.get("ids") or []
        if existing_ids:
            self._collection.delete(ids=existing_ids)

    def _get_or_build_bm25(
        self,
        project_id: str,
    ) -> tuple[list[ChunkRecord], list[list[str]], BM25Okapi] | None:
        cached = self._bm25_cache.get(project_id)
        if cached is not None:
            return cached

        chunks = self.db.list_chunks(project_id=project_id)
        if not chunks:
            return None

        tokenized_corpus = [
            tokenize_for_bm25(self._chunk_search_text(c)) or ["__empty__"]
            for c in chunks
        ]
        bm25 = BM25Okapi(tokenized_corpus)
        entry = (chunks, tokenized_corpus, bm25)
        self._bm25_cache[project_id] = entry
        return entry

    # ------------------------------------------------------------------
    # Indexing & Management
    # ------------------------------------------------------------------

    def index_document(self, doc: DocumentRecord) -> list[ChunkRecord]:
        """Chunk, persist to SQLite, embed, and upsert a document into ChromaDB."""
        chunks = chunk_document(
            doc,
            chunk_size=self.config.chunk_size,
            chunk_overlap=self.config.chunk_overlap,
        )
        doc.char_count = len(doc.content or "")
        doc.chunk_count = len(chunks)

        self.db.upsert_document(doc)
        self.db.replace_document_chunks(doc.id, chunks)
        self._delete_doc_vectors(doc.id)

        if chunks:
            embed_texts = [self._chunk_search_text(c) for c in chunks]
            embeddings = self.api_client.embed(embed_texts)
            if len(embeddings) != len(chunks):
                raise RuntimeError(
                    f"Embedding count mismatch: expected {len(chunks)}, got {len(embeddings)}"
                )

            batch_size = 128
            for start in range(0, len(chunks), batch_size):
                batch_chunks = chunks[start : start + batch_size]
                batch_embs = embeddings[start : start + batch_size]
                self._collection.upsert(
                    ids=[c.id for c in batch_chunks],
                    embeddings=batch_embs,
                    documents=[c.text for c in batch_chunks],
                    metadatas=[
                        {
                            "project_id": c.project_id,
                            "doc_id": c.doc_id,
                            "doc_title": c.doc_title,
                            "category": c.category,
                            "section_path": c.section_path,
                            "chunk_index": int(c.chunk_index),
                        }
                        for c in batch_chunks
                    ],
                )

        self._invalidate_bm25_cache(doc.project_id)
        return chunks

    def delete_document(self, project_id: str, doc_id: str) -> None:
        """Remove a document and all its chunks from ChromaDB, SQLite, and BM25 cache."""
        self._delete_doc_vectors(doc_id)
        self.db.delete_document(doc_id)
        self._invalidate_bm25_cache(project_id)

    def delete_project_vectors(self, project_id: str) -> None:
        """Remove all vector entries and BM25 cache belonging to a project."""
        if self._collection.count() > 0:
            existing = self._collection.get(where={"project_id": project_id}, include=[])
            existing_ids = existing.get("ids") or []
            if existing_ids:
                self._collection.delete(ids=existing_ids)
        self._invalidate_bm25_cache(project_id)

    def import_sample_world(
        self,
        project_id: str,
        sample_dir: Path | None = None,
    ) -> list[DocumentRecord]:
        """Idempotently import or update all sample world documents listed in manifest.json."""
        base_dir = Path(sample_dir) if sample_dir is not None else self.config.sample_world_dir
        manifest_path = base_dir / "manifest.json"
        if not manifest_path.exists():
            raise FileNotFoundError(f"Sample world manifest not found: {manifest_path}")

        manifest_entries = json.loads(manifest_path.read_text(encoding="utf-8"))
        existing_docs = self.db.list_documents(project_id)
        existing_by_filename = {
            doc.source_filename: doc for doc in existing_docs if doc.source_filename
        }

        imported: list[DocumentRecord] = []
        for entry in manifest_entries:
            filename = str(entry["filename"])
            file_path = base_dir / filename
            parsed_title, content = parse_file(file_path)
            title = str(entry.get("title") or parsed_title)
            category = str(entry.get("category") or "人物 OC")

            existing = existing_by_filename.get(filename)
            if existing is not None:
                doc_id = existing.id
                created_at = existing.created_at
            else:
                digest = hashlib.md5(f"{project_id}:{filename}".encode("utf-8")).hexdigest()[:16]
                doc_id = f"sample_{digest}"
                created_at = None

            doc_kwargs: dict[str, Any] = {
                "id": doc_id,
                "project_id": project_id,
                "title": title,
                "category": category,
                "source_filename": filename,
                "content": content,
                "char_count": len(content),
            }
            if created_at is not None:
                doc_kwargs["created_at"] = created_at

            doc = DocumentRecord(**doc_kwargs)
            self.index_document(doc)
            persisted = self.db.get_document(doc.id) or doc
            imported.append(persisted)

        return imported

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def search_vector(
        self,
        project_id: str,
        query: str,
        top_k: int = 5,
        categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using ChromaDB cosine vector similarity."""
        if not query or not query.strip() or top_k <= 0:
            return []
        if self._collection.count() == 0:
            return []

        where = self._build_where_filter(project_id, categories=categories, doc_ids=doc_ids)
        matching = self._collection.get(where=where, include=[])
        matching_ids = matching.get("ids") or []
        if not matching_ids:
            return []

        actual_k = min(int(top_k), len(matching_ids))
        query_embeddings = self.api_client.embed([query])
        if not query_embeddings:
            return []

        raw = self._collection.query(
            query_embeddings=[query_embeddings[0]],
            n_results=actual_k,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids_list = (raw.get("ids") or [[]])[0]
        docs_list = (raw.get("documents") or [[]])[0]
        metas_list = (raw.get("metadatas") or [[]])[0]
        dists_list = (raw.get("distances") or [[]])[0]

        if not ids_list:
            return []

        db_chunks = {c.id: c for c in self.db.list_chunks(project_id=project_id)}
        results: list[RetrievedChunk] = []
        for rank_idx, chunk_id in enumerate(ids_list, start=1):
            distance = float(dists_list[rank_idx - 1]) if rank_idx - 1 < len(dists_list) else 1.0
            similarity = max(0.0, 1.0 - distance)

            chunk = db_chunks.get(chunk_id)
            if chunk is None:
                meta = metas_list[rank_idx - 1] if rank_idx - 1 < len(metas_list) else {}
                text = docs_list[rank_idx - 1] if rank_idx - 1 < len(docs_list) else ""
                chunk = ChunkRecord(
                    id=chunk_id,
                    project_id=str(meta.get("project_id", project_id)),
                    doc_id=str(meta.get("doc_id", "")),
                    doc_title=str(meta.get("doc_title", "")),
                    category=str(meta.get("category", "")),
                    section_path=str(meta.get("section_path", "")),
                    chunk_index=int(meta.get("chunk_index", 0)),
                    text=str(text),
                )

            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=similarity,
                    vector_score=similarity,
                    bm25_score=None,
                    rank=rank_idx,
                    source_method="vector",
                )
            )

        return results

    def search_bm25(
        self,
        project_id: str,
        query: str,
        top_k: int = 5,
        categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Retrieve top-k chunks using BM25Okapi over jieba tokens + CJK bigrams."""
        if not query or not query.strip() or top_k <= 0:
            return []

        cached = self._get_or_build_bm25(project_id)
        if cached is None:
            return []

        chunks, tokenized_corpus, bm25 = cached
        query_tokens = tokenize_for_bm25(query)
        if not query_tokens:
            return []

        raw_scores = bm25.get_scores(query_tokens)
        cat_filter = set(categories) if categories else None
        doc_filter = set(doc_ids) if doc_ids else None
        query_token_set = set(query_tokens)

        scored_candidates: list[tuple[float, ChunkRecord]] = []
        for idx, chunk in enumerate(chunks):
            if cat_filter is not None and chunk.category not in cat_filter:
                continue
            if doc_filter is not None and chunk.doc_id not in doc_filter:
                continue

            score = float(raw_scores[idx])
            if score <= 0.0:
                # Handle tiny 1-2 chunk corpora where BM25 IDF can be non-positive
                overlap = len(query_token_set & set(tokenized_corpus[idx]))
                if overlap > 0:
                    score = 0.01 * (overlap / len(query_token_set))
                else:
                    continue

            scored_candidates.append((score, chunk))

        scored_candidates.sort(key=lambda item: (-item[0], item[1].id))

        results: list[RetrievedChunk] = []
        for rank_idx, (score, chunk) in enumerate(scored_candidates[: int(top_k)], start=1):
            results.append(
                RetrievedChunk(
                    chunk=chunk,
                    score=score,
                    vector_score=None,
                    bm25_score=score,
                    rank=rank_idx,
                    source_method="bm25",
                )
            )
        return results

    def search_hybrid(
        self,
        project_id: str,
        query: str,
        top_k: int = 5,
        categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
        rrf_k: int | None = None,
    ) -> list[RetrievedChunk]:
        """Fuse vector and BM25 rankings using Reciprocal Rank Fusion (RRF)."""
        if not query or not query.strip() or top_k <= 0:
            return []

        k_rrf = int(self.config.rrf_k if rrf_k is None else rrf_k)
        candidate_k = max(int(top_k) * 3, 15)

        vec_results = self.search_vector(
            project_id=project_id,
            query=query,
            top_k=candidate_k,
            categories=categories,
            doc_ids=doc_ids,
        )
        bm25_results = self.search_bm25(
            project_id=project_id,
            query=query,
            top_k=candidate_k,
            categories=categories,
            doc_ids=doc_ids,
        )

        if not vec_results and not bm25_results:
            return []

        fused: dict[str, dict[str, Any]] = {}

        for item in vec_results:
            cid = item.chunk_id
            entry = fused.setdefault(
                cid,
                {
                    "chunk": item.chunk,
                    "rrf_score": 0.0,
                    "vector_score": None,
                    "bm25_score": None,
                },
            )
            entry["rrf_score"] += 1.0 / (k_rrf + item.rank)
            entry["vector_score"] = item.vector_score

        for item in bm25_results:
            cid = item.chunk_id
            entry = fused.setdefault(
                cid,
                {
                    "chunk": item.chunk,
                    "rrf_score": 0.0,
                    "vector_score": None,
                    "bm25_score": None,
                },
            )
            entry["rrf_score"] += 1.0 / (k_rrf + item.rank)
            entry["bm25_score"] = item.bm25_score

        ranked_entries = sorted(
            fused.values(),
            key=lambda e: (
                -e["rrf_score"],
                -(e["vector_score"] or 0.0),
                -(e["bm25_score"] or 0.0),
                e["chunk"].id,
            ),
        )

        results: list[RetrievedChunk] = []
        for rank_idx, entry in enumerate(ranked_entries[: int(top_k)], start=1):
            results.append(
                RetrievedChunk(
                    chunk=entry["chunk"],
                    score=float(entry["rrf_score"]),
                    vector_score=entry["vector_score"],
                    bm25_score=entry["bm25_score"],
                    rank=rank_idx,
                    source_method="hybrid",
                )
            )
        return results

    def search(
        self,
        project_id: str,
        query: str,
        method: str = "hybrid",
        top_k: int = 5,
        categories: list[str] | None = None,
        doc_ids: list[str] | None = None,
    ) -> list[RetrievedChunk]:
        """Dispatch retrieval to hybrid, vector, or bm25."""
        normalized = (method or "hybrid").strip().lower()
        if normalized == "hybrid":
            return self.search_hybrid(
                project_id=project_id,
                query=query,
                top_k=top_k,
                categories=categories,
                doc_ids=doc_ids,
            )
        if normalized == "vector":
            return self.search_vector(
                project_id=project_id,
                query=query,
                top_k=top_k,
                categories=categories,
                doc_ids=doc_ids,
            )
        if normalized == "bm25":
            return self.search_bm25(
                project_id=project_id,
                query=query,
                top_k=top_k,
                categories=categories,
                doc_ids=doc_ids,
            )
        raise ValueError(
            f"Unsupported retrieval method '{method}'. Expected one of: 'hybrid', 'vector', 'bm25'."
        )
