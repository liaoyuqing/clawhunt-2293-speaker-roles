"""Question detection used by the role mapper.

A sentence counts as a question when it ends in a question mark or when it
carries an interrogative marker.  The marker list is deliberately explicit so
the rule can be unit tested sentence by sentence.
"""

from __future__ import annotations

INTERROGATIVES = (
    "什么", "怎么", "为什么", "是否", "能不能", "有没有", "吗", "如何", "哪", "多少",
    "是不是", "对不对", "何时", "谁",
)

QUESTION_ENDINGS = ("?", "？")


def split_sentences(text: str) -> list[str]:
    """Split on 。！？!? and newlines, keeping the terminator on each piece."""
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        buf.append(ch)
        if ch in "。！？!?\n":
            piece = "".join(buf).strip()
            if piece:
                out.append(piece)
            buf = []
    tail = "".join(buf).strip()
    if tail:
        out.append(tail)
    return out


def is_question(sentence: str) -> bool:
    """True when a sentence ends with a question mark or has a marker."""
    s = sentence.strip()
    if not s:
        return False
    if s[-1] in QUESTION_ENDINGS:
        return True
    return any(word in s for word in INTERROGATIVES)


def question_ratio(texts: list[str]) -> tuple[float, int, int]:
    """Return (ratio, questions, sentences) over the concatenated turns."""
    sentences: list[str] = []
    for text in texts:
        sentences.extend(split_sentences(text or ""))
    if not sentences:
        return 0.0, 0, 0
    hits = sum(1 for s in sentences if is_question(s))
    return round(hits / len(sentences), 4), hits, len(sentences)
