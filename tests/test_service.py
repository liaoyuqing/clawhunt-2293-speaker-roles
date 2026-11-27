"""Draft lifecycle: status stays draft, one queue row, and no send path."""

from __future__ import annotations

import uuid

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from conftest import seed_transcript
from ipsr import service
from ipsr.db import Base, ReviewQueue, Segment as SegmentRow, Speaker as SpeakerRow
from ipsr.cluster import Segment


def test_ingest_leaves_the_transcript_in_draft(client):
    _, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, uuid.uuid4())
        assert tr.status == "draft"
        assert s.scalar(sa.select(sa.func.count()).select_from(ReviewQueue)) == 1


def test_ingest_creates_one_speaker_row_per_label(client):
    _, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, uuid.uuid4())
        labels = {sp.label for sp in tr.speakers}
        assert labels == {"spk1", "spk2"}


def test_ingest_rejects_an_unknown_source_type(client):
    _, app = client
    with Session(app.state.engine) as s:
        with pytest.raises(ValueError):
            service.create_transcript(s, uuid.uuid4(), "t", "webinar")


def test_schema_has_no_monetary_column(client):
    _, app = client
    for table in Base.metadata.sorted_tables:
        for column in table.columns:
            assert "amount" not in column.name and "price" not in column.name
            assert "money" not in column.name and "currency" not in column.name


def test_schema_carries_the_shared_business_columns(client):
    _, app = client
    for table in Base.metadata.sorted_tables:
        names = {c.name for c in table.columns}
        assert {"id", "org_id", "created_at"} <= names, table.name


def test_segment_rows_do_not_store_a_display_name(client):
    _, app = client
    names = {c.name for c in SegmentRow.__table__.columns}
    assert "display_name" not in names and "speaker_name" not in names


def test_renaming_one_speaker_leaves_the_other_untouched(client):
    _, app = client
    from fastapi.testclient import TestClient

    c = TestClient(app)
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, uuid.uuid4(), guest_names=["Ada"])
        tid = tr.id
        speakers = {sp.label: sp.id for sp in tr.speakers}
    c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, speakers["spk1"]),
            json={"display_name": "主持"})
    got = c.get("/api/ip/transcripts/" + str(tid)).json()
    by_label = {sp["label"]: sp for sp in got["speakers"]}
    assert by_label["spk1"]["display_name"] == "主持"
    assert by_label["spk2"]["display_name"] == "Ada"


def test_no_module_exposes_an_outbound_client(client):
    import ipsr

    root = Path(ipsr.__file__).parent
    hits = []
    for path in root.rglob("*.py"):
        text = path.read_text(encoding="utf-8")
        for token in ("requests.post", "httpx.post", "smtplib", "send_message"):
            if token in text:
                hits.append((path.name, token))
    assert hits == []


from pathlib import Path  # noqa: E402  (used by the scan above)
