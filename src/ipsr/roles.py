"""Role mapping: question ratio decides the host, appearance order the rest."""

from __future__ import annotations

from dataclasses import dataclass, field

from .question import question_ratio

HOST = "host"
GUEST = "guest"
AUDIENCE = "audience"
UNKNOWN = "unknown"

ROLES = (HOST, GUEST, AUDIENCE, UNKNOWN)
UNDETERMINABLE_RATIO = 0.05


@dataclass
class SpeakerInput:
    label: str
    texts: list[str] = field(default_factory=list)
    first_seen: float = 0.0
    duration: float = 0.0

    @property
    def ratio(self) -> float:
        return question_ratio(self.texts)[0]


@dataclass
class SpeakerRole:
    label: str
    role: str
    display_name: str
    question_ratio: float = 0.0
    first_seen: float = 0.0
    guest_index: int | None = None


def map_roles(speakers: list[SpeakerInput], guest_names: list[str] | None = None,
              source: str = "dialogue", limit: int = 8) -> list[SpeakerRole]:
    """Map speakers to host / guest / audience / unknown.

    The speaker with the highest question ratio is the host; ties go to the one
    that appeared first.  The rest become guests in appearance order, taking
    ``guest_names`` positionally; on an on-site source anything past
    ``2 + len(guest_names)`` guests becomes the audience.  When every ratio is
    below ``UNDETERMINABLE_RATIO`` nobody is singled out as host and all roles
    are ``unknown`` so an employee resolves them in the proofreading editor.
    """
    if not speakers:
        return []
    guest_names = list(guest_names or [])
    ordered = sorted(speakers, key=lambda s: s.first_seen)
    ratios = {s.label: s.ratio for s in speakers}

    if max(ratios.values()) < UNDETERMINABLE_RATIO:
        return [SpeakerRole(label=s.label, role=UNKNOWN, display_name=s.label,
                            question_ratio=ratios[s.label], first_seen=s.first_seen)
                for s in ordered]

    host = max(ordered, key=lambda s: (ratios[s.label], -s.first_seen))
    rest = [s for s in ordered if s.label != host.label]

    out: list[SpeakerRole] = [
        SpeakerRole(label=host.label, role=HOST, display_name="host",
                    question_ratio=ratios[host.label], first_seen=host.first_seen)
    ]
    # On site, the named guests are the panel; anybody the diarizer splits off
    # beyond that list is an audience voice, not an extra panel member.
    audience_slots = None
    if source == "onsite":
        audience_slots = max(1, len(guest_names))
    for i, spk in enumerate(rest):
        if audience_slots is not None and i >= audience_slots:
            role = AUDIENCE
            name = "audience%d" % (i - audience_slots + 1)
        else:
            role = GUEST
            name = guest_names[i] if i < len(guest_names) else "guest%d" % (i + 1)
        out.append(SpeakerRole(label=spk.label, role=role, display_name=name,
                               question_ratio=ratios[spk.label],
                               first_seen=spk.first_seen,
                               guest_index=None if role == AUDIENCE else i))
    return out


def fold_overflow(roles: list[SpeakerRole], durations: dict[str, float],
                  limit: int = 8) -> tuple[list[SpeakerRole], list[str]]:
    """Fold the least speaking speakers into ``unknown`` until <= limit remain."""
    if len(roles) <= limit:
        return roles, []
    first_seen = {r.label: r.first_seen for r in roles}
    ranked = sorted(roles, key=lambda r: (durations.get(r.label, 0.0),
                                          first_seen.get(r.label, 0.0)))
    folded = [r.label for r in ranked[: len(roles) - limit]]
    keep = {r.label for r in ranked[len(roles) - limit:]}
    out = [r if r.label in keep else SpeakerRole(
        label=r.label, role=UNKNOWN, display_name=r.display_name,
        question_ratio=r.question_ratio, first_seen=r.first_seen) for r in roles]
    return out, sorted(folded)
