from __future__ import annotations

import os
import sys
import uuid
from pathlib import Path

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")  # joblib core probe is noisy here

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from ipsr import service  # noqa: E402
from ipsr.api import create_app  # noqa: E402
from ipsr.cluster import Segment  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    app = create_app("sqlite+pysqlite:///:memory:")
    with TestClient(app) as c:
        yield c, app


def seed_transcript(session: Session, org_id, title="t", source_type="dialogue",
                    guest_names=None, n_segments=12):
    tr = service.create_transcript(session, org_id, title, source_type, guest_names)
    segments = []
    for i in range(n_segments):
        label = "spk1" if i % 2 == 0 else "spk2"
        segments.append(Segment(start=0.5 + i * 2.5, end=0.5 + i * 2.5 + 2.0,
                                speaker=label))
    texts = {"spk1": ["这个方案怎么定？", "我们先看数据。"],
             "spk2": ["我看可以。", "没有问题。"]}
    service.persist_diarization(session, tr, segments, texts)
    session.commit()
    return tr


@pytest.fixture()
def seeded(client):
    """Id of a committed 12-segment dialogue transcript (detached rows avoided)."""
    _, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, uuid.uuid4(), guest_names=["Ada", "Bo"])
        return str(tr.id)
