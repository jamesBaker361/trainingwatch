"""Conditioning schedules: decide, per epoch, whether the model trains with text conditioning.

A schedule is a comma-separated list of ``phase:epochs`` segments, run in order, e.g.

    "cond:100,uncond:100"   conditional for 100 epochs, then unconditional for 100
    "uncond:50,cond"        unconditional for 50 epochs, then conditional for the rest of --epochs
    "cond"                  always conditional (baseline)
    "uncond"                always unconditional (baseline)
    "cond:20,uncond:20,cond:20"   any number of segments

The final segment may omit its length; it then fills up to ``total_epochs``.

"uncond" means every sample sees the null context (p_drop = 1.0).
"cond" means samples see their caption, except each one is dropped to the null context with
probability ``p_uncond`` (the usual classifier-free-guidance dropout, so CFG still works).
"""
from dataclasses import dataclass
from typing import List, Optional

PHASES = ("cond", "uncond")


@dataclass
class Segment:
    phase: str
    start: int  # first epoch (1-indexed, inclusive)
    end: int  # last epoch (inclusive)


class ConditioningSchedule:
    def __init__(self, spec: str, total_epochs: Optional[int] = None, p_uncond: float = 0.1):
        if not 0.0 <= p_uncond <= 1.0:
            raise ValueError(f"p_uncond must be in [0,1], got {p_uncond}")
        self.spec = spec
        self.p_uncond = p_uncond
        self.segments: List[Segment] = []

        parts = [p.strip() for p in spec.split(",") if p.strip()]
        if not parts:
            raise ValueError("empty schedule")
        epoch = 1
        for i, part in enumerate(parts):
            if ":" in part:
                phase, n = part.split(":", 1)
                n = int(n)
                if n <= 0:
                    raise ValueError(f"segment length must be positive: {part!r}")
            else:
                phase, n = part, None
                if i != len(parts) - 1:
                    raise ValueError(f"only the last segment may omit its length: {part!r}")
                if total_epochs is None:
                    raise ValueError("open-ended last segment needs total_epochs")
                n = total_epochs - epoch + 1
                if n <= 0:
                    raise ValueError(f"no epochs left for final segment {part!r} (total_epochs={total_epochs})")
            phase = phase.strip().lower()
            if phase not in PHASES:
                raise ValueError(f"unknown phase {phase!r}; expected one of {PHASES}")
            self.segments.append(Segment(phase, epoch, epoch + n - 1))
            epoch += n
        self.total_epochs = epoch - 1
        if total_epochs is not None and self.total_epochs != total_epochs:
            raise ValueError(
                f"schedule {spec!r} covers {self.total_epochs} epochs but total_epochs={total_epochs}"
            )

    def segment(self, epoch: int) -> Segment:
        for s in self.segments:
            if s.start <= epoch <= s.end:
                return s
        raise IndexError(f"epoch {epoch} outside schedule 1..{self.total_epochs}")

    def phase(self, epoch: int) -> str:
        return self.segment(epoch).phase

    def drop_prob(self, epoch: int) -> float:
        """Probability that a training sample gets the null context at this epoch."""
        return 1.0 if self.phase(epoch) == "uncond" else self.p_uncond

    def is_boundary(self, epoch: int) -> bool:
        """True on the last epoch of a segment (a good moment to evaluate/checkpoint)."""
        return any(s.end == epoch for s in self.segments)

    def __repr__(self):
        segs = ", ".join(f"{s.phase}[{s.start}-{s.end}]" for s in self.segments)
        return f"ConditioningSchedule({segs}; p_uncond={self.p_uncond})"
