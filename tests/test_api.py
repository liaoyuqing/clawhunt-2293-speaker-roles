"""API tests: rename propagation, live join, 404/422 and the review queue."""

from __future__ import annotations

import uuid

import sqlalchemy as sa
from sqlalchemy.orm import Session

from ipsr.db import Speaker as SpeakerRow


def test_every_segment_carries_a_speaker_block(seeded, client):
    c, _ = client
    got = c.get("/api/ip/transcripts/" + seeded).json()
    assert got["segments"]
    assert all(seg["speaker"] is not None for seg in got["segments"])
    assert all({"display_name", "role"} <= set(seg["speaker"])
               for seg in got["segments"])


def test_draft_status_and_review_queue_after_ingest(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4(), guest_names=["Ada"])
        tid = tr.id
    got = c.get("/api/ip/transcripts/" + str(tid)).json()
    assert got["status"] == "draft"
    assert got["review_queue_rows"] == 1
    queue = c.get("/api/ip/review-queue").json()
    assert any(item["transcript_id"] == str(tid) for item in queue["items"])


def test_patch_display_name_propagates_to_all_segments(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4(), guest_names=["Ada", "Bo"],
                             n_segments=12)
        tid, speakers = tr.id, [sp for sp in tr.speakers]
    payload = c.get("/api/ip/transcripts/" + str(tid)).json()
    target = payload["speakers"][0]
    before = [seg["speaker"]["display_name"] for seg in payload["segments"]
              if seg["speaker"] and seg["speaker"]["id"] == target["id"]]
    assert before and set(before) == {target["display_name"]}

    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, target["id"]),
                json={"display_name": "主持·林", "role": "host"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["display_name"] == "主持·林"
    assert body["segments_affected"] == len(before) >= 1

    after = c.get("/api/ip/transcripts/" + str(tid)).json()
    linked = [seg["speaker"]["display_name"] for seg in after["segments"]
              if seg["speaker"] and seg["speaker"]["id"] == target["id"]]
    assert set(linked) == {"主持·林"}
    assert "stale" not in {seg["speaker"]["display_name"] for seg in after["segments"]
                           if seg["speaker"]}


def test_read_path_joins_instead_of_storing_a_snapshot(client):
    import uuid as _uuid

    from conftest import seed_transcript
    from ipsr.db import utcnow

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4(), guest_names=["Ada"])
        tid, sid = tr.id, tr.speakers[0].id
    # edit the row behind the API and re-read: a snapshot column would be stale
    with Session(app.state.engine) as s:
        row = s.get(SpeakerRow, sid)
        row.display_name = "直接改库"
        row.updated_at = utcnow()
        s.commit()
    after = c.get("/api/ip/transcripts/" + str(tid)).json()
    names = {seg["speaker"]["display_name"] for seg in after["segments"] if seg["speaker"]}
    assert "直接改库" in names


def test_audience_role_is_rejected_on_a_dialogue(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4(), source_type="dialogue")
        tid, sid = tr.id, tr.speakers[0].id
    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, sid),
                json={"role": "audience"})
    assert r.status_code == 422
    assert "ROLE_NOT_ALLOWED_FOR_SOURCE" in r.json()["detail"]


def test_audience_role_is_accepted_on_an_onsite_source(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4(), source_type="onsite")
        tid, sid = tr.id, tr.speakers[0].id
    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, sid),
                json={"role": "audience"})
    assert r.status_code == 200
    assert r.json()["role"] == "audience"


def test_unknown_speaker_id_is_404(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4())
        tid = tr.id
    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, _uuid.uuid4()),
                json={"role": "guest"})
    assert r.status_code == 404


def test_speaker_of_another_transcript_is_404(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr_a = seed_transcript(s, _uuid.uuid4(), title="a")
        tr_b = seed_transcript(s, _uuid.uuid4(), title="b")
        tid_a, sid_b = tr_a.id, tr_b.speakers[0].id
    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid_a, sid_b),
                json={"display_name": "x"})
    assert r.status_code == 404


def test_empty_patch_body_is_422(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4())
        tid, sid = tr.id, tr.speakers[0].id
    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, sid), json={})
    assert r.status_code == 422


def test_unknown_transcript_is_404(client):
    import uuid as _uuid

    c, _ = client
    r = c.get("/api/ip/transcripts/" + str(_uuid.uuid4()))
    assert r.status_code == 404


def test_invalid_role_value_is_422(client):
    import uuid as _uuid

    from conftest import seed_transcript

    c, app = client
    with Session(app.state.engine) as s:
        tr = seed_transcript(s, _uuid.uuid4())
        tid, sid = tr.id, tr.speakers[0].id
    r = c.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, sid),
                json={"role": "moderator"})
    assert r.status_code == 422


def test_there_is_no_outbound_send_endpoint(client):
    c, app = client
    paths = {route.path for route in app.routes}
    assert not any(word in path for path in paths
                   for word in ("send", "publish", "dispatch", "outbound"))
    for method in ("post", "put", "delete"):
        assert all(not (getattr(route, "methods", set()) and method in route.methods
                        and "speakers" in getattr(route, "path", ""))
                   for route in app.routes)
