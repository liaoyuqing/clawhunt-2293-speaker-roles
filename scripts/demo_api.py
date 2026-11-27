#!/usr/bin/env python
"""End-to-end demo over the shipped two-speaker sample, writing a check log.

    python scripts/demo_api.py

It diarizes ``eval/audio/two_speaker.wav``, stores the result as a draft, then
renames one speaker through the HTTP API and reads the transcript back to show
that every linked segment carries the new name.
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

import os

os.environ.setdefault("LOKY_MAX_CPU_COUNT", "4")  # joblib core probe is noisy here

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from fastapi.testclient import TestClient  # noqa: E402
from sqlalchemy.orm import Session  # noqa: E402

from ipsr import service  # noqa: E402
from ipsr.api import create_app  # noqa: E402
from ipsr.diarize import diarize_file, speaker_share  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Run the draft + rename flow end to end")
    ap.add_argument("--log", default=None, help="write the transcript of the run here")
    args = ap.parse_args(argv)
    lines: list[str] = []

    def say(text: str) -> None:
        print(text)
        lines.append(text)

    app = create_app("sqlite+pysqlite:///:memory:")
    client = TestClient(app)
    result = diarize_file(ROOT / "eval" / "audio" / "two_speaker.wav")
    texts = {
        "spk1": ["这一期的主题怎么定？", "嘉宾先介绍一下背景。"],
        "spk2": ["我们先把数据整理好。", "没有问题。"],
    }
    org = uuid.uuid4()
    with Session(app.state.engine) as session:
        tr = service.create_transcript(session, org, "双人对谈样例", "dialogue",
                                      ["嘉宾甲"])
        service.persist_diarization(session, tr, result.segments, texts)
        session.commit()
        tid = tr.id

    first = client.get("/api/ip/transcripts/" + str(tid)).json()
    old_name = first["speakers"][0]["display_name"]
    old_ids = [seg["id"] for seg in first["segments"]
               if seg["speaker"] and seg["speaker"]["id"] == first["speakers"][0]["id"]]
    say("ac3 before: status=%s segments=%d linked_to_spk1=%d old_name=%s" % (
        first["status"], len(first["segments"]), len(old_ids), old_name))

    patch = client.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, first["speakers"][0]["id"]),
                         json={"display_name": "主持·林", "role": "host"})
    body = patch.json()
    say("ac3 patch: http=%d display_name=%s segments_affected=%d" % (
        patch.status_code, body["display_name"], body["segments_affected"]))

    after = client.get("/api/ip/transcripts/" + str(tid)).json()
    linked = [seg for seg in after["segments"]
              if seg["speaker"] and seg["speaker"]["id"] == first["speakers"][0]["id"]]
    stale = [seg["id"] for seg in linked if seg["speaker"]["display_name"] != "主持·林"]
    say("ac3 after: segments=%d linked=%d renamed=%d stale=%d new_name=%s" % (
        len(after["segments"]), len(linked), len(linked) - len(stale), len(stale),
        linked[0]["speaker"]["display_name"]))
    say("ac3 reader: every linked segment returns %s" % (
        "the same display_name" if not stale else "a stale name"))

    bad = client.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, uuid.uuid4()),
                       json={"role": "guest"})
    say("ac3 unknown_speaker: http=%d detail=%s" % (bad.status_code,
                                                      bad.json()["detail"]))
    audience = client.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, first["speakers"][0]["id"]),
                            json={"role": "audience"})
    say("ac3 audience_on_dialogue: http=%d detail=%s" % (audience.status_code,
                                                           audience.json()["detail"]))
    empty = client.patch("/api/ip/transcripts/%s/speakers/%s" % (tid, first["speakers"][1]["id"]),
                         json={})
    say("ac3 empty_body: http=%d detail=%s" % (empty.status_code, empty.json()["detail"]))

    queue = client.get("/api/ip/review-queue").json()
    say("draft: status=%s review_queue_rows=%d queue_items=%d" % (
        after["status"], after["review_queue_rows"], len(queue["items"])))
    say("roles: spots=%s" % json.dumps([{ "label": s["label"], "role": s["role"],
                                           "display_name": s["display_name"]}
                                          for s in after["speakers"]],
                                         ensure_ascii=False))
    say("share: %s" % json.dumps(speaker_share(result)))
    if args.log:
        Path(args.log).parent.mkdir(parents=True, exist_ok=True)
        with open(args.log, "w", encoding="utf-8", newline="\n") as fh:
            fh.write("\n".join(lines) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())