# Configuration file: Used to configure shared components
# File: src/utils/config.py
from __future__ import annotations

import os
from pathlib import Path
from typing import Any
from urllib.parse import quote

import yaml
from dotenv import load_dotenv
from sqlalchemy.engine import make_url

# Single source of truth for the embedding dimension (CLIP ViT-B/32).
EMBEDDING_DIM = 512

# Resolved from this file, so it does not depend on the current working directory.
REPO_ROOT = Path(__file__).resolve().parents[2]
ENV_FILE = REPO_ROOT / "docker" / ".env"

_DB_DRIVER = "postgresql+psycopg2"


def _env(name: str) -> str | None:
    """Return a non-empty environment variable, or None."""
    value = os.environ.get(name)
    return value if value else None


def get_database_url(db_name: str | None = None) -> str:
    """Build the SQLAlchemy database URL from the environment.

    Order of precedence:
      1. ``DATABASE_URL`` (if ``db_name`` is given, only the database part is replaced).
      2. ``POSTGRES_USER``, ``POSTGRES_PASSWORD``, ``POSTGRES_DB`` (unless ``db_name`` is
         given), plus ``POSTGRES_HOST`` (default ``localhost``) and ``POSTGRES_PORT``
         (default ``5432``).

    ``docker/.env`` is loaded first without overriding variables already set in the
    environment. There is no default password: missing variables raise ``RuntimeError``.
    """
    load_dotenv(ENV_FILE, override=False)

    url = _env("DATABASE_URL")
    if url:
        if db_name:
            return make_url(url).set(database=db_name).render_as_string(hide_password=False)
        return url

    required = ["POSTGRES_USER", "POSTGRES_PASSWORD"]
    if not db_name:
        required.append("POSTGRES_DB")
    missing = [name for name in required if not _env(name)]
    if missing:
        raise RuntimeError(
            "Database configuration is incomplete. Missing environment variable(s): "
            f"{', '.join(missing)}. Set DATABASE_URL, or define POSTGRES_* in {ENV_FILE} "
            "(copy docker/.env.example to docker/.env)."
        )

    # SQLAlchemy decodes URL credentials with unquote(), so use quote() (a space
    # must become %20, not '+').
    user = quote(os.environ["POSTGRES_USER"], safe="")
    password = quote(os.environ["POSTGRES_PASSWORD"], safe="")
    host = _env("POSTGRES_HOST") or "localhost"
    port = _env("POSTGRES_PORT") or "5432"
    database = db_name or os.environ["POSTGRES_DB"]
    return f"{_DB_DRIVER}://{user}:{password}@{host}:{port}/{database}"


def load_section(config_path: str | Path | None, section: str, defaults: dict[str, Any]) -> dict[str, Any]:
    """Load a named config section from YAML while keeping built-in defaults."""
    cfg = dict(defaults)
    if config_path is None:
        return cfg

    config_file = Path(config_path)
    if not config_file.exists():
        return cfg

    with config_file.open("r", encoding="utf-8") as f:
        file_cfg = yaml.safe_load(f) or {}

    if not isinstance(file_cfg, dict):
        return cfg

    section_cfg = file_cfg.get(section, {})
    if isinstance(section_cfg, dict):
        cfg.update(section_cfg)
    return cfg


def resolve_crop_path(crops_root: str | Path, crop_path: str | Path) -> Path:
    """Resolve a crop entry to an absolute path under the crop root.

    ``crop_path`` is stored relative to the crop root (for example
    ``{video_id}/{track_id}/f000123.jpg``), so it must not depend on the current
    working directory when the pipeline is run from a different folder.
    """
    crop_rel = Path(crop_path)
    if crop_rel.is_absolute():
        return crop_rel
    return Path(crops_root) / crop_rel


DEFAULT_CONFIG_PATH = REPO_ROOT / "configs" / "vision.yaml"


def get_video_root(config_path: str | Path | None = None) -> Path:
    """Return ``paths.video_root`` as an absolute path (a relative value is taken from the repo root)."""
    cfg = load_section(config_path or DEFAULT_CONFIG_PATH, "paths", {"video_root": "data/raw_videos"})
    root = Path(cfg["video_root"])
    return root if root.is_absolute() else REPO_ROOT / root


def video_path_for_storage(video_path: str | Path, config_path: str | Path | None = None) -> str:
    """Return the string stored in ``videos.file_path``.

    Relative to ``paths.video_root`` (POSIX separators) when the file lies inside it,
    otherwise the absolute path.
    """
    absolute = Path(video_path).resolve()
    root = get_video_root(config_path).resolve()
    try:
        return absolute.relative_to(root).as_posix()
    except ValueError:
        return str(absolute)


def resolve_video_path(file_path: str | Path, config_path: str | Path | None = None) -> Path:
    """Turn a stored ``videos.file_path`` back into a filesystem path.

    Absolute values are returned unchanged; relative ones are joined under
    ``paths.video_root``. (Guarding against paths that escape the root is done in the API.)
    """
    path = Path(file_path)
    if path.is_absolute():
        return path
    return get_video_root(config_path) / path
