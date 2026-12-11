"""Shared Pydantic v2 data models across LoreWeaver modules."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field, model_validator


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _new_id() -> str:
    return uuid4().hex


class ProjectRecord(BaseModel):
    """A world-building project container."""

    id: str = Field(default_factory=_new_id)
    name: str
    description: str = ""
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class DocumentRecord(BaseModel):
    """An ingested lore document belonging to a project."""

    id: str = Field(default_factory=_new_id)
    project_id: str
    title: str
    category: str = "人物 OC"
    source_filename: str = ""
    content: str = ""
    char_count: int = 0
    chunk_count: int = 0
    created_at: str = Field(default_factory=_utc_now_iso)
    updated_at: str = Field(default_factory=_utc_now_iso)


class ChunkRecord(BaseModel):
    """A section-aware text chunk derived from a lore document."""

    id: str = Field(default_factory=_new_id)
    project_id: str
    doc_id: str
    doc_title: str = ""
    category: str = ""
    section_path: str = ""
    chunk_index: int = 0
    text: str
    metadata: dict[str, Any] = Field(default_factory=dict)


class RetrievedChunk(BaseModel):
    """A retrieved chunk with scoring metadata from vector, BM25, or hybrid search."""

    chunk: ChunkRecord
    score: float = 0.0
    vector_score: float | None = None
    bm25_score: float | None = None
    rank: int = 0
    source_method: str = "hybrid"

    @property
    def chunk_id(self) -> str:
        return self.chunk.id

    @property
    def doc_id(self) -> str:
        return self.chunk.doc_id

    @property
    def doc_title(self) -> str:
        return self.chunk.doc_title

    @property
    def category(self) -> str:
        return self.chunk.category

    @property
    def section_path(self) -> str:
        return self.chunk.section_path

    @property
    def text(self) -> str:
        return self.chunk.text


class VisualPromptSpec(BaseModel):
    """Structured 6-element visual prompt specification for concept art generation."""

    subject_appearance: str = ""
    outfit_props: str = ""
    pose_expression: str = ""
    scene_atmosphere: str = ""
    art_style: str = ""
    quality_modifiers: str = "masterpiece, best quality, ultra-detailed, sharp focus, 8k"
    full_prompt: str = ""
    negative_prompt: str = (
        "lowres, bad anatomy, bad hands, blurry, watermark, text, signature, "
        "extra limbs, deformed, cropped"
    )

    def compose_full_prompt(self) -> str:
        """Assemble the 6 visual elements into a single image-generation prompt."""
        parts = [
            self.subject_appearance.strip(),
            self.outfit_props.strip(),
            self.pose_expression.strip(),
            self.scene_atmosphere.strip(),
            self.art_style.strip(),
            self.quality_modifiers.strip(),
        ]
        return ", ".join(part for part in parts if part)

    @model_validator(mode="after")
    def _ensure_full_prompt(self) -> "VisualPromptSpec":
        if not self.full_prompt.strip():
            self.full_prompt = self.compose_full_prompt()
        return self


class ImageAssetRecord(BaseModel):
    """Persisted metadata for a generated character/scene concept image."""

    id: str = Field(default_factory=_new_id)
    project_id: str
    entity_name: str = ""
    style_preset: str = ""
    prompt: str = ""
    negative_prompt: str = ""
    prompt_spec: VisualPromptSpec | None = None
    image_path: str = ""
    model_name: str = ""
    image_size: str = "1024x1024"
    used_mock: bool = False
    created_at: str = Field(default_factory=_utc_now_iso)


class ChatMessageRecord(BaseModel):
    """A persisted message in a project's chat session."""

    id: str = Field(default_factory=_new_id)
    project_id: str
    session_id: str = "default"
    role: str = "user"
    mode: str = "qa"
    content: str
    citations: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    created_at: str = Field(default_factory=_utc_now_iso)


class AgentResult(BaseModel):
    """Unified output returned by the LoreWeaver creative agent."""

    mode: str = "qa"
    answer: str = ""
    citations: list[RetrievedChunk] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    conflicts: list[dict[str, Any]] = Field(default_factory=list)
    visual_prompt: VisualPromptSpec | None = None
    image_asset: ImageAssetRecord | None = None
    latency_ms: float = 0.0
    used_mock: bool = False
    metadata: dict[str, Any] = Field(default_factory=dict)


class EvalQuestion(BaseModel):
    """A single benchmark question item from eval_dataset.json."""

    id: str
    task_type: str = "qa"
    category: str = ""
    question: str
    draft: str = ""
    expected_keywords: list[str] = Field(default_factory=list)
    forbidden_keywords: list[str] = Field(default_factory=list)
    reference_docs: list[str] = Field(default_factory=list)
    ground_truth: str = ""


class EvalMethodSummary(BaseModel):
    """Aggregated evaluation metrics for one retrieval/generation method."""

    method_name: str
    total_questions: int = 0
    doc_hit_at_k: float = 0.0
    mrr: float = 0.0
    keyword_recall: float = 0.0
    anti_ooc_pass_rate: float = 0.0
    conflict_detection_rate: float = 0.0
    citation_rate: float = 0.0
    avg_latency_ms: float = 0.0
    details: list[dict[str, Any]] = Field(default_factory=list)
