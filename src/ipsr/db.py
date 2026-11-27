"""SQLAlchemy models for the transcript, speaker and segment tables.

The schema is written to run unchanged on SQLite (used by the tests) and on
PostgreSQL 16 (the deployment target): UUID primary keys come from
``sa.Uuid``, timestamps are timezone aware, and payload columns use ``sa.JSON``.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone

import sqlalchemy as sa
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column, relationship


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Base(DeclarativeBase):
    pass


class Transcript(Base):
    __tablename__ = "ip_transcripts"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False)
    site_id: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid, nullable=True)
    title: Mapped[str] = mapped_column(sa.String(200), nullable=False)
    source_type: Mapped[str] = mapped_column(sa.String(20), nullable=False,
                                             default="dialogue")
    status: Mapped[str] = mapped_column(sa.String(20), nullable=False, default="draft")
    guest_names: Mapped[list | None] = mapped_column(sa.JSON, nullable=True)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True),
                                                 default=utcnow, nullable=False)
    created_by: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True),
                                                 default=utcnow, onupdate=utcnow,
                                                 nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True),
                                                        nullable=True)

    speakers: Mapped[list["Speaker"]] = relationship(back_populates="transcript",
                                                     cascade="all, delete-orphan")
    segments: Mapped[list["Segment"]] = relationship(back_populates="transcript",
                                                     cascade="all, delete-orphan")


class Speaker(Base):
    __tablename__ = "ip_speakers"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False)
    transcript_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, sa.ForeignKey("ip_transcripts.id", ondelete="CASCADE"), nullable=False)
    label: Mapped[str] = mapped_column(sa.String(40), nullable=False)
    role: Mapped[str] = mapped_column(sa.String(20), nullable=False, default="unknown")
    display_name: Mapped[str] = mapped_column(sa.String(80), nullable=False)
    question_ratio: Mapped[float] = mapped_column(sa.Float, nullable=False, default=0.0)
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True),
                                                 default=utcnow, nullable=False)
    created_by: Mapped[uuid.UUID | None] = mapped_column(sa.Uuid, nullable=True)
    updated_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True),
                                                 default=utcnow, onupdate=utcnow,
                                                 nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True),
                                                        nullable=True)

    transcript: Mapped[Transcript] = relationship(back_populates="speakers")
    segments: Mapped[list["Segment"]] = relationship(back_populates="speaker")


class Segment(Base):
    __tablename__ = "ip_segments"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False)
    transcript_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, sa.ForeignKey("ip_transcripts.id", ondelete="CASCADE"), nullable=False)
    speaker_id: Mapped[uuid.UUID | None] = mapped_column(
        sa.Uuid, sa.ForeignKey("ip_speakers.id", ondelete="SET NULL"), nullable=True)
    start_ms: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    end_ms: Mapped[int] = mapped_column(sa.Integer, nullable=False)
    text: Mapped[str] = mapped_column(sa.Text, nullable=False, default="")
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True),
                                                 default=utcnow, nullable=False)
    deleted_at: Mapped[datetime | None] = mapped_column(sa.DateTime(timezone=True),
                                                        nullable=True)

    transcript: Mapped[Transcript] = relationship(back_populates="segments")
    speaker: Mapped[Speaker | None] = relationship(back_populates="segments")


class ReviewQueue(Base):
    """One row per draft handed to the human proofreading queue."""

    __tablename__ = "ip_review_queue"

    id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, primary_key=True, default=uuid.uuid4)
    org_id: Mapped[uuid.UUID] = mapped_column(sa.Uuid, nullable=False)
    transcript_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid, sa.ForeignKey("ip_transcripts.id", ondelete="CASCADE"), nullable=False)
    reason: Mapped[str] = mapped_column(sa.String(40), nullable=False,
                                        default="speaker_review")
    created_at: Mapped[datetime] = mapped_column(sa.DateTime(timezone=True),
                                                 default=utcnow, nullable=False)


def create_engine(url: str = "sqlite+pysqlite:///:memory:", **kwargs):
    """Build an engine; an in-memory SQLite database is kept on one connection.

    Without ``StaticPool`` every connection would get its own empty in-memory
    database, so the schema created at import time would be invisible to the
    request sessions.
    """
    if url.startswith("sqlite"):
        kwargs.setdefault("connect_args", {"check_same_thread": False})
        if ":memory:" in url:
            from sqlalchemy.pool import StaticPool

            kwargs.setdefault("poolclass", StaticPool)
    return sa.create_engine(url, **kwargs)


def create_all(engine) -> None:
    Base.metadata.create_all(engine)
