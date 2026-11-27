"""Write path from a diarization result into the transcript tables.

A diarized transcript lands as ``status=draft`` and gets one row in the review
queue.  Nothing here sends anything to a client, and the schema has no monetary
field at all: roles and names are the whole payload.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass

import sqlalchemy as sa
from sqlalchemy.orm import Session

from .cluster import Segment
from .db import ReviewQueue, Speaker, Transcript, utcnow
from .db import Segment as SegmentRow
from .db import Speaker as SpeakerRow
from .roles import SpeakerInput, map_roles

ROLE_VALUES = ("host", "guest", "audience", "unknown")
DRAFT = "draft"
REVIEW_REASON = "speaker_review"


class RoleNotAllowed(ValueError):
    """A role that exists but is not valid for this transcript source type."""

    def __init__(self, role: str):
        super().__init__("ROLE_NOT_ALLOWED_FOR_SOURCE: %s" % role)
        self.role = role


@dataclass
class ReviewQueueItem:
    transcript_id: uuid.UUID
    reason: str = REVIEW_REASON


def create_transcript(session: Session, org_id: uuid.UUID, title: str,
                      source_type: str = "dialogue",
                      guest_names: list[str] | None = None) -> Transcript:
    """Insert a transcript shell; ``source_type`` drives which roles are legal."""
    if source_type not in ("dialogue", "onsite"):
        raise ValueError("source_type must be dialogue or onsite")
    tr = Transcript(org_id=org_id, title=title, source_type=source_type,
                    status=DRAFT, guest_names=list(guest_names or []))
    session.add(tr)
    session.flush()
    return tr


def enqueue_review(session: Session, transcript: Transcript) -> ReviewQueueItem:
    session.add(ReviewQueue(org_id=transcript.org_id,
                            transcript_id=transcript.id, reason=REVIEW_REASON))
    session.flush()
    return ReviewQueueItem(transcript_id=transcript.id)


def persist_diarization(session: Session, transcript: Transcript,
                        segments: list[Segment],
                        texts: dict[str, list[str]] | None = None,
                        speaker_limit: int = 8) -> list[SpeakerRow]:
    """Store speakers and segments, map roles, then queue the draft for review.

    ``texts`` maps a pipeline label to the utterances attributed to it, which is
    what the question ratio is computed from.  Segment rows deliberately store
    no display name: the read path joins ``ip_speakers`` so a rename shows up
    immediately in every segment.
    """
    texts = texts or {}
    first_seen: dict[str, float] = {}
    durations: dict[str, float] = {}
    for seg in segments:
        first_seen.setdefault(seg.speaker, seg.start)
        durations[seg.speaker] = durations.get(seg.speaker, 0.0) + (seg.end - seg.start)

    inputs = [SpeakerInput(label=label, texts=list(texts.get(label, [])),
                           first_seen=first_seen[label], duration=durations[label])
              for label in sorted(first_seen, key=lambda k: first_seen[k])]
    roles = map_roles(inputs, transcript.guest_names or [], transcript.source_type,
                      limit=speaker_limit)

    rows: dict[str, SpeakerRow] = {}
    for role in roles:
        row = SpeakerRow(org_id=transcript.org_id, transcript_id=transcript.id,
                         label=role.label, role=role.role,
                         display_name=role.display_name,
                         question_ratio=role.question_ratio)
        session.add(row)
        rows[role.label] = row
    session.flush()

    for seg in segments:
        row = rows.get(seg.speaker)
        session.add(SegmentRow(org_id=transcript.org_id, transcript_id=transcript.id,
                               speaker_id=row.id if row else None,
                               start_ms=int(round(seg.start * 1000)),
                               end_ms=int(round(seg.end * 1000)),
                               text=" ".join(texts.get(seg.speaker, []))))
    transcript.status = DRAFT
    session.flush()
    enqueue_review(session, transcript)
    return list(rows.values())


def allowed_roles(source_type: str) -> tuple[str, ...]:
    """Dialogue transcripts have no audience; the on-site ones do."""
    if source_type == "onsite":
        return ROLE_VALUES
    return ("host", "guest", "unknown")


def update_speaker(session: Session, transcript_id: uuid.UUID,
                   speaker_id: uuid.UUID, role: str | None,
                   display_name: str | None) -> tuple[SpeakerRow, int]:
    """Apply a role change and/or a rename, returning the affected segment count.

    The count is re-read from the database rather than accumulated in the
    request, so a caller can verify it independently.
    """
    if role is None and display_name is None:
        raise ValueError("empty body: provide role and/or display_name")
    transcript = session.get(Transcript, transcript_id)
    if transcript is None or transcript.deleted_at is not None:
        raise LookupError("transcript not found")
    speaker = session.get(SpeakerRow, speaker_id)
    if speaker is None or speaker.transcript_id != transcript.id:
        raise LookupError("speaker not found in transcript")

    if role is not None:
        if role not in ROLE_VALUES:
            raise ValueError("role must be one of %s" % (ROLE_VALUES,))
        if role not in allowed_roles(transcript.source_type):
            raise RoleNotAllowed(role)
        speaker.role = role
    if display_name is not None:
        name = display_name.strip()
        if not name or len(name) > 80:
            raise ValueError("display_name must be 1..80 characters")
        speaker.display_name = name
    speaker.updated_at = utcnow()
    session.flush()

    affected = session.scalar(
        sa.select(sa.func.count())
        .select_from(SegmentRow)
        .where(SegmentRow.speaker_id == speaker.id,
               SegmentRow.deleted_at.is_(None)))
    return speaker, int(affected or 0)


def transcript_payload(session: Session, transcript_id: uuid.UUID) -> dict | None:
    """Read model used by the API; the speaker block on each segment is a join."""
    transcript = session.get(Transcript, transcript_id)
    if transcript is None or transcript.deleted_at is not None:
        return None
    speakers = session.scalars(
        sa.select(SpeakerRow).where(SpeakerRow.transcript_id == transcript.id,
                                    SpeakerRow.deleted_at.is_(None))
        .order_by(SpeakerRow.created_at)).all()
    by_id = {s.id: s for s in speakers}
    segments = session.scalars(
        sa.select(SegmentRow).where(SegmentRow.transcript_id == transcript.id,
                                    SegmentRow.deleted_at.is_(None))
        .order_by(SegmentRow.start_ms)).all()
    out_segments = []
    for seg in segments:
        spk = by_id.get(seg.speaker_id)
        out_segments.append({
            "id": str(seg.id),
            "start_ms": seg.start_ms,
            "end_ms": seg.end_ms,
            "text": seg.text,
            "speaker": None if spk is None else {
                "id": str(spk.id), "label": spk.label,
                "display_name": spk.display_name, "role": spk.role,
            },
        })
    queue_rows = session.scalar(
        sa.select(sa.func.count()).select_from(ReviewQueue)
        .where(ReviewQueue.transcript_id == transcript.id)) or 0
    return {
        "id": str(transcript.id),
        "title": transcript.title,
        "source_type": transcript.source_type,
        "status": transcript.status,
        "guest_names": transcript.guest_names or [],
        "speakers": [{"id": str(s.id), "label": s.label, "role": s.role,
                      "display_name": s.display_name,
                      "question_ratio": s.question_ratio} for s in speakers],
        "segments": out_segments,
        "review_queue_rows": queue_rows,
    }
