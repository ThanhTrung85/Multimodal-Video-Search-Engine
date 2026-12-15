"""Tests for database configuration and the session scope (no real DB needed)."""

from __future__ import annotations

import os
import subprocess
import sys

import pytest
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url

from src.db import database
from src.utils import config
from src.utils.config import get_database_url

DB_ENV_VARS = [
    "DATABASE_URL",
    "POSTGRES_USER",
    "POSTGRES_PASSWORD",
    "POSTGRES_DB",
    "POSTGRES_HOST",
    "POSTGRES_PORT",
]


@pytest.fixture()
def clean_env(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """No DB variables and no .env file; os.environ is a copy so nothing leaks between tests."""
    monkeypatch.setattr(os, "environ", os.environ.copy())
    for name in DB_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(config, "ENV_FILE", tmp_path / "missing.env")
    return monkeypatch


def test_database_url_takes_precedence(clean_env):
    clean_env.setenv("DATABASE_URL", "postgresql+psycopg2://u:p@db:5555/one")
    clean_env.setenv("POSTGRES_USER", "ignored")
    assert get_database_url() == "postgresql+psycopg2://u:p@db:5555/one"


def test_database_url_replaces_only_database_name(clean_env):
    clean_env.setenv("DATABASE_URL", "postgresql+psycopg2://u:p@db:5555/one")
    assert get_database_url("two_test") == "postgresql+psycopg2://u:p@db:5555/two_test"


def test_url_built_from_postgres_vars_with_defaults(clean_env):
    clean_env.setenv("POSTGRES_USER", "alice")
    clean_env.setenv("POSTGRES_PASSWORD", "pw")
    clean_env.setenv("POSTGRES_DB", "videorag")
    assert get_database_url() == "postgresql+psycopg2://alice:pw@localhost:5432/videorag"


def test_url_uses_host_and_port_and_db_name_override(clean_env):
    clean_env.setenv("POSTGRES_USER", "alice")
    clean_env.setenv("POSTGRES_PASSWORD", "pw")
    clean_env.setenv("POSTGRES_HOST", "dbhost")
    clean_env.setenv("POSTGRES_PORT", "6543")
    # POSTGRES_DB is not required when db_name is passed.
    assert get_database_url("videorag_test") == "postgresql+psycopg2://alice:pw@dbhost:6543/videorag_test"


def test_password_is_url_encoded_and_round_trips(clean_env):
    clean_env.setenv("POSTGRES_USER", "al ice")
    clean_env.setenv("POSTGRES_PASSWORD", "p w+@:/#%x")
    clean_env.setenv("POSTGRES_DB", "d")
    url = get_database_url()
    assert "p%20w%2B%40%3A%2F%23%25x" in url
    parsed = make_url(url)
    assert parsed.username == "al ice"
    assert parsed.password == "p w+@:/#%x"


def test_missing_variables_raise_and_name_them(clean_env):
    clean_env.setenv("POSTGRES_USER", "alice")
    with pytest.raises(RuntimeError) as exc:
        get_database_url()
    message = str(exc.value)
    assert "POSTGRES_PASSWORD" in message
    assert "POSTGRES_DB" in message
    assert "POSTGRES_USER" not in message


def test_no_default_password(clean_env):
    with pytest.raises(RuntimeError, match="POSTGRES_PASSWORD"):
        get_database_url()


def test_env_file_is_loaded_without_overriding_environment(clean_env, tmp_path):
    env_file = tmp_path / ".env"
    env_file.write_text("POSTGRES_USER=from_file\nPOSTGRES_PASSWORD=from_file\nPOSTGRES_DB=filedb\n")
    clean_env.setattr(config, "ENV_FILE", env_file)
    clean_env.setenv("POSTGRES_USER", "from_env")

    url = get_database_url()
    assert url == "postgresql+psycopg2://from_env:from_file@localhost:5432/filedb"


def test_env_file_path_is_anchored_to_repo_root():
    assert config.ENV_FILE.is_absolute()
    assert config.ENV_FILE.parts[-2:] == ("docker", ".env")
    assert (config.REPO_ROOT / "src" / "utils" / "config.py").exists()


def test_embedding_dim_constant():
    assert config.EMBEDDING_DIM == 512


def test_importing_db_modules_needs_no_environment_or_connection():
    """Import must not read DB settings or open a connection."""
    code = (
        "import os\n"
        + "".join(f"os.environ.pop({name!r}, None)\n" for name in DB_ENV_VARS)
        + "import src.db.database, src.db.ingest, src.db.search\n"
        "print('ok')\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=config.REPO_ROOT,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "ok"


@pytest.fixture()
def sqlite_scope(monkeypatch: pytest.MonkeyPatch, tmp_path):
    """Point session_scope() at a throwaway SQLite file with a plain table (no models)."""
    engine = create_engine(f"sqlite:///{tmp_path / 'scope.db'}")
    with engine.begin() as conn:
        conn.execute(text("CREATE TABLE items (id INTEGER PRIMARY KEY, name TEXT)"))
    monkeypatch.setattr(database, "get_engine", lambda: engine)
    yield engine
    engine.dispose()


def _count(engine) -> int:
    with engine.connect() as conn:
        return conn.execute(text("SELECT COUNT(*) FROM items")).scalar_one()


def test_session_scope_commits_on_success(sqlite_scope):
    with database.session_scope() as session:
        session.execute(text("INSERT INTO items (name) VALUES ('a')"))
        session.execute(text("INSERT INTO items (name) VALUES ('b')"))
    assert _count(sqlite_scope) == 2


def test_session_scope_rolls_back_on_error_and_reraises(sqlite_scope):
    with pytest.raises(ValueError, match="boom"):
        with database.session_scope() as session:
            session.execute(text("INSERT INTO items (name) VALUES ('a')"))
            raise ValueError("boom")
    assert _count(sqlite_scope) == 0


def test_get_engine_is_lazy_and_cached(monkeypatch: pytest.MonkeyPatch):
    calls = []

    def fake_create_engine(url, **kwargs):
        calls.append(url)
        return object()

    database.get_engine.cache_clear()
    monkeypatch.setattr(database, "get_database_url", lambda: "sqlite://")
    monkeypatch.setattr(database, "create_engine", fake_create_engine)
    try:
        assert calls == []
        first = database.get_engine()
        second = database.get_engine()
        assert first is second
        assert calls == ["sqlite://"]
    finally:
        database.get_engine.cache_clear()
