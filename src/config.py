"""Global configuration, lore taxonomy, and art style presets for LoreWeaver."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any

from dotenv import dotenv_values, load_dotenv
from pydantic import BaseModel, ConfigDict, Field, model_validator

LORE_CATEGORIES: list[str] = [
    "人物 OC",
    "势力阵营",
    "地理环境",
    "力量规则",
    "历史时间线",
]

ART_STYLE_PRESETS: dict[str, str] = {
    "二次元立绘": (
        "anime character illustration, clean crisp lineart, cel shading, "
        "expressive luminous eyes, intricate layered costume design, vibrant palette, "
        "studio key visual, pixiv featured"
    ),
    "奇幻概念原画": (
        "high fantasy concept art, painterly brushstrokes, epic scale composition, "
        "dramatic rim lighting, richly weathered architectural and fabric textures, "
        "atmospheric depth, artstation trending"
    ),
    "赛博朋克": (
        "cyberpunk visual style, neon-lit rain-slicked reflections, holographic glow, "
        "high-tech low-life details, teal and magenta cinematic color grading, "
        "futuristic dystopian atmosphere"
    ),
    "水墨古风": (
        "traditional Chinese ink wash painting, xuan paper grain texture, flowing sumi-e "
        "brushwork, misty mountains and drifting clouds, subtle mineral pigments, "
        "elegant poetic negative space"
    ),
    "写实电影光影": (
        "photorealistic cinematic film still, 35mm anamorphic lens, dramatic chiaroscuro "
        "lighting, volumetric light shafts, shallow depth of field, ultra-realistic "
        "materials, theatrical color grading"
    ),
}


def _default_project_root() -> Path:
    return Path(__file__).resolve().parent.parent


def _parse_bool(value: Any, default: bool = True) -> bool:
    if isinstance(value, bool):
        return value
    if value is None:
        return default
    text = str(value).strip().lower()
    if text in {"1", "true", "yes", "on", "y"}:
        return True
    if text in {"0", "false", "no", "off", "n"}:
        return False
    return default


class AppConfig(BaseModel):
    """Runtime configuration for LoreWeaver."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    # API & model settings
    api_base_url: str = "https://api.siliconflow.cn/v1"
    api_key: str = ""
    chat_model: str = "deepseek-ai/DeepSeek-V3"
    embedding_model: str = "BAAI/bge-m3"
    image_model: str = "black-forest-labs/FLUX.1-schnell"
    mock_mode: bool = True

    # Chunking, retrieval, and HTTP parameters
    chunk_size: int = 500
    chunk_overlap: int = 80
    top_k: int = 5
    rrf_k: int = 60
    request_timeout: float = 60.0
    max_retries: int = 2
    default_image_size: str = "1024x1024"

    # Filesystem paths
    project_root: Path = Field(default_factory=_default_project_root)
    data_dir: Path = Field(default_factory=lambda: _default_project_root() / "data")
    db_path: Path = Field(default_factory=lambda: _default_project_root() / "data" / "loreweaver.db")
    chroma_dir: Path = Field(default_factory=lambda: _default_project_root() / "data" / "chroma")
    images_dir: Path = Field(default_factory=lambda: _default_project_root() / "data" / "generated_images")
    eval_output_dir: Path = Field(default_factory=lambda: _default_project_root() / "data" / "eval_results")
    sample_world_dir: Path = Field(default_factory=lambda: _default_project_root() / "sample_world")

    @model_validator(mode="before")
    @classmethod
    def _derive_paths(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        values = dict(data)
        root = Path(values.get("project_root") or _default_project_root())
        values["project_root"] = root

        data_dir = Path(values["data_dir"]) if values.get("data_dir") is not None else root / "data"
        values["data_dir"] = data_dir

        if values.get("db_path") is None:
            values["db_path"] = data_dir / "loreweaver.db"
        else:
            values["db_path"] = Path(values["db_path"])

        if values.get("chroma_dir") is None:
            values["chroma_dir"] = data_dir / "chroma"
        else:
            values["chroma_dir"] = Path(values["chroma_dir"])

        if values.get("images_dir") is None:
            values["images_dir"] = data_dir / "generated_images"
        else:
            values["images_dir"] = Path(values["images_dir"])

        if values.get("eval_output_dir") is None:
            values["eval_output_dir"] = data_dir / "eval_results"
        else:
            values["eval_output_dir"] = Path(values["eval_output_dir"])

        if values.get("sample_world_dir") is None:
            values["sample_world_dir"] = root / "sample_world"
        else:
            values["sample_world_dir"] = Path(values["sample_world_dir"])

        return values

    @property
    def effective_mock_mode(self) -> bool:
        """Use Mock mode whenever mock_mode is enabled or api_key is empty."""
        return bool(self.mock_mode) or (self.api_key.strip() == "")

    def ensure_dirs(self) -> None:
        """Create all runtime data directories if they do not exist."""
        for directory in (
            self.data_dir,
            self.db_path.parent,
            self.chroma_dir,
            self.images_dir,
            self.eval_output_dir,
        ):
            directory.mkdir(parents=True, exist_ok=True)

    def with_overrides(self, **kwargs: Any) -> "AppConfig":
        """Return a new AppConfig with sidebar / runtime overrides applied."""
        data = self.model_dump()
        dependent_keys = ("db_path", "chroma_dir", "images_dir", "eval_output_dir")

        if "project_root" in kwargs and kwargs["project_root"] is not None:
            root = Path(kwargs["project_root"])
            data["project_root"] = root
            if "sample_world_dir" not in kwargs:
                data["sample_world_dir"] = root / "sample_world"
            if "data_dir" not in kwargs:
                data["data_dir"] = root / "data"
                for key in dependent_keys:
                    if key not in kwargs:
                        data.pop(key, None)

        if "data_dir" in kwargs and kwargs["data_dir"] is not None:
            data["data_dir"] = Path(kwargs["data_dir"])
            for key in dependent_keys:
                if key not in kwargs:
                    data.pop(key, None)

        for key, value in kwargs.items():
            if value is None and key in {
                "project_root",
                "data_dir",
                "db_path",
                "chroma_dir",
                "images_dir",
                "eval_output_dir",
                "sample_world_dir",
            }:
                continue
            data[key] = value

        return AppConfig.model_validate(data)

    @classmethod
    def from_env(cls, env_path: str | Path | None = None) -> "AppConfig":
        """Load AppConfig from a `.env` file and process environment variables."""
        root = _default_project_root()

        if env_path is not None:
            env_file = Path(env_path)
            file_values = dotenv_values(env_file) if env_file.exists() else {}

            def _get(key: str, default: str = "") -> str:
                if key in file_values and file_values[key] is not None:
                    return str(file_values[key])
                return os.environ.get(key, default)
        else:
            default_env = root / ".env"
            if default_env.exists():
                load_dotenv(dotenv_path=default_env, override=False)

            def _get(key: str, default: str = "") -> str:
                return os.environ.get(key, default)

        kwargs: dict[str, Any] = {
            "project_root": root,
            "api_base_url": _get("API_BASE_URL", "https://api.siliconflow.cn/v1").strip()
            or "https://api.siliconflow.cn/v1",
            "api_key": _get("API_KEY", "").strip(),
            "chat_model": _get("CHAT_MODEL", "deepseek-ai/DeepSeek-V3").strip()
            or "deepseek-ai/DeepSeek-V3",
            "embedding_model": _get("EMBEDDING_MODEL", "BAAI/bge-m3").strip()
            or "BAAI/bge-m3",
            "image_model": _get("IMAGE_MODEL", "black-forest-labs/FLUX.1-schnell").strip()
            or "black-forest-labs/FLUX.1-schnell",
            "mock_mode": _parse_bool(_get("MOCK_MODE", "true"), default=True),
        }

        int_fields = {
            "CHUNK_SIZE": "chunk_size",
            "CHUNK_OVERLAP": "chunk_overlap",
            "TOP_K": "top_k",
            "RRF_K": "rrf_k",
            "MAX_RETRIES": "max_retries",
        }
        for env_key, field_name in int_fields.items():
            raw = _get(env_key, "").strip()
            if raw:
                try:
                    kwargs[field_name] = int(raw)
                except ValueError:
                    pass

        timeout_raw = _get("REQUEST_TIMEOUT", "").strip()
        if timeout_raw:
            try:
                kwargs["request_timeout"] = float(timeout_raw)
            except ValueError:
                pass

        data_dir_raw = _get("DATA_DIR", "").strip()
        if data_dir_raw:
            kwargs["data_dir"] = Path(data_dir_raw)

        return cls.model_validate(kwargs)
