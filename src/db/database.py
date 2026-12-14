# Database access: lazy SQLAlchemy engine and transactional session scope.
from __future__ import annotations

from collections.abc import Iterator
from contextlib import contextmanager
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from src.utils.config import get_database_url


class Base(DeclarativeBase):
    pass


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create the engine on first use (never at import time) and cache it."""
    return create_engine(
        get_database_url(),
        pool_pre_ping=True,
        future=True,
    )


@contextmanager
def session_scope() -> Iterator[Session]:
    """Provide a session: commit on success, rollback on error, always close."""
    factory = sessionmaker(
        bind=get_engine(),
        autocommit=False,
        autoflush=False,
        expire_on_commit=False,
    )
    session = factory()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def init_db() -> None:
    """Initialize PostgreSQL extensions required by the project."""
    engine = get_engine()
    with engine.begin() as connection:
        connection.execute(text("CREATE EXTENSION IF NOT EXISTS vector;"))
    # Import models here to avoid circular import errors
    from src.db.models import Video, Track, Crop  # noqa: F401

    Base.metadata.create_all(bind=engine)