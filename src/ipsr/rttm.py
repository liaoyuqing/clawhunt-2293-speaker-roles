"""Minimal RTTM reader/writer (SPEAKER lines only).

Only the records this project emits are supported, which keeps the parser small
enough to unit test without a toolkit import.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass
class Turn:
    uri: str
    start: float
    duration: float
    speaker: str

    @property
    def end(self) -> float:
        return self.start + self.duration


def parse_rttm(text: str) -> list[Turn]:
    """Parse SPEAKER records; blank lines and comments are skipped."""
    turns: list[Turn] = []
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) < 9 or parts[0].upper() != "SPEAKER":
            raise ValueError("not a SPEAKER record: %r" % line)
        turns.append(Turn(uri=parts[1], start=float(parts[3]),
                          duration=float(parts[4]), speaker=parts[7]))
    return turns


def read_rttm(path) -> list[Turn]:
    return parse_rttm(Path(path).read_text(encoding="utf-8"))


def format_rttm(turns: list[Turn]) -> str:
    rows = []
    for t in turns:
        rows.append("SPEAKER {uri} 1 {start:.3f} {dur:.3f} <NA> <NA> {spk} <NA> <NA>".format(
            uri=t.uri, start=t.start, dur=t.duration, spk=t.speaker))
    return "\n".join(rows) + ("\n" if rows else "")


def write_rttm(path, turns: list[Turn]) -> None:
    # newline="\n" keeps the bytes identical on Windows and Linux, so a
    # regenerated hypothesis can be compared with the committed one.
    with open(path, "w", encoding="utf-8", newline="\n") as fh:
        fh.write(format_rttm(turns))
