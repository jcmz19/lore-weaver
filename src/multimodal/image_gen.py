"""Two-stage multimodal concept art studio service for LoreWeaver."""

from __future__ import annotations

import re
from datetime import datetime, timezone
from pathlib import Path
from typing import TYPE_CHECKING
from uuid import uuid4

from src.agent.tools import LoreTools
from src.config import ART_STYLE_PRESETS, AppConfig
from src.models import ImageAssetRecord, RetrievedChunk, VisualPromptSpec

if TYPE_CHECKING:
    from src.api_client import LoreAPIClient
    from src.storage.db import LoreDatabase
    from src.storage.vector_store import HybridVectorStore


def _safe_filename_slug(name: str, max_len: int = 32) -> str:
    cleaned = re.sub(r"[^\w\u4e00-\u9fff-]+", "_", (name or "").strip())
    cleaned = cleaned.strip("_")
    return cleaned[:max_len] or "concept"


class ImageStudioService:
    """Two-stage image generation workflow: Lore -> VisualPromptSpec -> PNG & SQLite gallery."""

    def __init__(
        self,
        api_client: LoreAPIClient,
        db: LoreDatabase,
        vector_store: HybridVectorStore,
        config: AppConfig,
    ) -> None:
        self.api_client = api_client
        self.db = db
        self.vector_store = vector_store
        self.config = config
        self._tools = LoreTools(
            vector_store=vector_store,
            db=db,
            api_client=api_client,
            config=config,
        )

    def build_prompt_spec(
        self,
        project_id: str,
        subject_name: str,
        style_preset: str = "奇幻概念原画",
        mounted_doc_ids: list[str] | None = None,
        custom_notes: str = "",
    ) -> tuple[VisualPromptSpec, list[RetrievedChunk]]:
        """Stage 1: Retrieve lore context and synthesize an editable 6-element VisualPromptSpec."""
        resolved_preset = style_preset if style_preset in ART_STYLE_PRESETS else "奇幻概念原画"
        result = self._tools.extract_visual_prompt(
            project_id=project_id,
            subject_query=subject_name,
            style_preset=resolved_preset,
            mounted_doc_ids=mounted_doc_ids,
            custom_notes=custom_notes,
        )
        spec = result.visual_prompt
        if spec is None:
            spec = VisualPromptSpec(
                subject_appearance=subject_name.strip() or "original fantasy concept",
                art_style=ART_STYLE_PRESETS[resolved_preset],
            )
        return spec, result.citations

    def generate_and_save(
        self,
        project_id: str,
        entity_name: str,
        prompt_spec: VisualPromptSpec,
        style_preset: str = "奇幻概念原画",
        image_size: str | None = None,
        model: str | None = None,
    ) -> ImageAssetRecord:
        """Stage 2: Render PNG via API/Mock, save to `config.images_dir`, and persist in SQLite."""
        self.config.images_dir.mkdir(parents=True, exist_ok=True)

        target_size = image_size or self.config.default_image_size
        target_model = model or self.config.image_model
        final_prompt = prompt_spec.full_prompt.strip() or prompt_spec.compose_full_prompt()

        png_bytes = self.api_client.generate_image(
            prompt=final_prompt,
            negative_prompt=prompt_spec.negative_prompt,
            image_size=target_size,
            model=target_model,
        )

        timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
        slug = _safe_filename_slug(entity_name)
        filename = f"{slug}_{timestamp}_{uuid4().hex[:8]}.png"
        output_path = self.config.images_dir / filename
        output_path.write_bytes(png_bytes)

        asset = ImageAssetRecord(
            project_id=project_id,
            entity_name=entity_name.strip() or "未命名概念图",
            style_preset=style_preset,
            prompt=final_prompt,
            negative_prompt=prompt_spec.negative_prompt,
            prompt_spec=prompt_spec,
            image_path=str(output_path),
            model_name=target_model,
            image_size=target_size,
            used_mock=self.api_client.is_mock,
        )
        return self.db.add_image_asset(asset)

    def list_gallery(self, project_id: str, limit: int = 50) -> list[ImageAssetRecord]:
        """List generated concept art assets for a project."""
        return self.db.list_image_assets(project_id=project_id, limit=limit)

    def delete_asset(self, asset_id: str) -> None:
        """Delete an image asset record from SQLite and best-effort remove its local PNG."""
        image_path_str = ""

        # Try locating the asset's file path before deleting the DB row
        get_asset = getattr(self.db, "get_image_asset", None)
        if callable(get_asset):
            found = get_asset(asset_id)
            if found is not None:
                image_path_str = str(getattr(found, "image_path", "") or "")
        else:
            list_projects = getattr(self.db, "list_projects", None)
            if callable(list_projects):
                try:
                    for proj in list_projects():
                        for item in self.db.list_image_assets(project_id=proj.id, limit=500):
                            if item.id == asset_id:
                                image_path_str = item.image_path
                                break
                        if image_path_str:
                            break
                except Exception:
                    image_path_str = ""

        self.db.delete_image_asset(asset_id)

        if image_path_str:
            try:
                Path(image_path_str).unlink(missing_ok=True)
            except OSError:
                pass
