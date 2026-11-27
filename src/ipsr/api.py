"""FastAPI application exposing the transcript and speaker endpoints.

Only the read path and the speaker rename are in scope for this ticket; the
transcription step that fills ``ip_segments.text`` is an interface stub, as the
requirement allows.  There is intentionally no endpoint that sends a draft to a
client: the draft stops at the review queue.
"""

from __future__ import annotations

import uuid
from contextlib import contextmanager
from typing import Iterator

import sqlalchemy as sa
from fastapi import Depends, FastAPI, HTTPException, status
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from . import service
from .db import create_engine, create_all


class SpeakerPatch(BaseModel):
    role: str | None = Field(default=None)
    display_name: str | None = Field(default=None)


class SegmentOut(BaseModel):
    id: str
    start_ms: int
    end_ms: int
    text: str
    speaker: dict | None


class TranscriptOut(BaseModel):
    id: str
    title: str
    source_type: str
    status: str
    guest_names: list[str]
    speakers: list[dict]
    segments: list[SegmentOut]
    review_queue_rows: int


class SpeakerOut(BaseModel):
    id: str
    label: str
    role: str
    display_name: str
    question_ratio: float
    segments_affected: int


def create_app(database_url: str = "sqlite+pysqlite:///:memory:") -> FastAPI:
    engine = create_engine(database_url)
    create_all(engine)
    app = FastAPI(title="speaker roles", version="0.1.0")

    def get_session() -> Iterator[Session]:
        with Session(engine) as session:
            yield session

    @app.get("/api/ip/transcripts/{transcript_id}", response_model=TranscriptOut)
    def read_transcript(transcript_id: uuid.UUID,
                        session: Session = Depends(get_session)):
        payload = service.transcript_payload(session, transcript_id)
        if payload is None:
            raise HTTPException(status_code=404, detail="transcript not found")
        return payload

    @app.patch("/api/ip/transcripts/{transcript_id}/speakers/{speaker_id}",
               response_model=SpeakerOut)
    def patch_speaker(transcript_id: uuid.UUID, speaker_id: uuid.UUID,
                      body: SpeakerPatch,
                      session: Session = Depends(get_session)):
        try:
            speaker, affected = service.update_speaker(
                session, transcript_id, speaker_id, body.role, body.display_name)
            session.commit()
        except service.RoleNotAllowed as exc:
            session.rollback()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except LookupError as exc:
            session.rollback()
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            session.rollback()
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "id": str(speaker.id), "label": speaker.label, "role": speaker.role,
            "display_name": speaker.display_name,
            "question_ratio": speaker.question_ratio,
            "segments_affected": affected,
        }

    @app.get("/api/ip/review-queue")
    def list_review_queue(session: Session = Depends(get_session)):
        from .db import ReviewQueue

        rows = session.scalars(sa.select(ReviewQueue).order_by(
            ReviewQueue.created_at)).all()
        return {"items": [{"id": str(r.id), "transcript_id": str(r.transcript_id),
                           "reason": r.reason} for r in rows]}

    @app.get("/healthz")
    def healthz():
        return {"status": "ok"}

    app.state.engine = engine
    return app


app = create_app()
