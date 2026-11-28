"""Explicit, model-free output geometry for the UI; core requests stay strict."""
from dataclasses import asdict, dataclass
import math
from numbers import Real
from typing import Any

from diffusion_editor.demo.workspace_state import integer


@dataclass(frozen=True)
class OutputSize:
    requested: tuple[float, float]
    size: tuple[int, int]
    alignment: int
    enabled: bool

    @classmethod
    def plan(cls, width: Any, height: Any, *, alignment: int = 8, enabled: bool = True) -> "OutputSize":
        """Shrink oversized requests proportionally, then round up to the grid/minimum."""
        if type(enabled) is not bool or alignment not in (8, 16):
            raise ValueError("Output fitting requires a boolean switch and alignment 8 or 16.")
        values = (width, height)
        if any(isinstance(n, bool) or not isinstance(n, Real) or not math.isfinite(n) or n <= 0 for n in values):
            raise ValueError("Output width and height must be finite positive numbers.")
        if enabled:
            scale = min(1., 1024 / max(values))
            size = tuple(min(1024, max(64, math.ceil(n * scale / alignment) * alignment)) for n in values)
        else:
            size = tuple(integer(n, "Output size") for n in values)
            if any(n < 64 or n > 1024 or n % alignment for n in size):
                raise ValueError(f"Output sides must be multiples of {alignment} in [64, 1024]; enable output fitting.")
        return cls(tuple(values), size, alignment, enabled)

    def summary(self) -> str:
        requested = " × ".join(f"{n:g}" for n in self.requested)
        return (f"Output {requested} → {self.size[0]} × {self.size[1]} px. "
                f"{'Automatic fitting on' if self.enabled else 'Strict sizing'} · grid {self.alignment} · sides 64–1024 px.")

    def to_dict(self) -> dict:
        return asdict(self)


def fit_margins(size: tuple[int, int], left: Any, right: Any, top: Any, bottom: Any,
                *, enabled: bool = True) -> tuple[int, int, int, int]:
    """Fit only extension margins. Never resize/move content within its source rectangle."""
    margins = tuple(integer(n, "Margins") for n in (left, right, top, bottom))
    if min(margins) < 0 or not any(margins):
        raise ValueError("Use nonnegative margins and expand at least one side.")
    if not enabled:
        return margins
    if min(size) < 8 or max(size) > 1024:
        raise ValueError("Prepare the source at 8–1024 pixels per side before fitting extension margins.")

    def axis(source: int, before: int, after: int) -> tuple[int, int]:
        requested = before + after
        if not requested and source % 8 == 0:
            return 0, 0
        total = min(1024, math.ceil((source + requested) / 8) * 8) - source
        # Preserve the requested side ratio, assigning alignment padding to the
        # requested trailing side (or leading side when it is the only side).
        first = (total * before // requested if requested else 0) if after else total
        return first, total - first

    l, r = axis(size[0], margins[0], margins[1])
    t, b = axis(size[1], margins[2], margins[3])
    if not any((l, r, t, b)):
        raise ValueError("No room for the requested extension within 1024 pixels. Use a smaller source or another side.")
    return l, r, t, b
