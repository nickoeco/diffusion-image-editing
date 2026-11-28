"""Explicit aspect-preserving preparation for model-aligned reference images."""
from dataclasses import asdict, dataclass

import numpy as np
from PIL import Image


@dataclass(frozen=True)
class CanvasFit:
    """Top-left content with replicated-edge padding on the right and bottom."""

    source_size: tuple[int, int]
    content_size: tuple[int, int]
    canvas_size: tuple[int, int]
    enabled: bool
    policy: str = "output_canvas"

    @classmethod
    def reference(cls, source: tuple[int, int]) -> "CanvasFit":
        """Shrink only above 1024; pad to multiples of 8 and at least 64 per side."""
        if len(source) != 2 or any(type(n) is not int or n < 1 for n in source):
            raise ValueError("Reference dimensions must be positive integers.")
        longest = max(source)
        content = tuple(max(1, (2 * side * 1024 + longest) // (2 * longest))
                        for side in source) if longest > 1024 else source
        canvas = tuple(max(64, (side + 7) // 8 * 8) for side in content)
        return cls(source, content, canvas, True, "reference_shrink_pad")

    @classmethod
    def plan(cls, source: tuple[int, int], target: tuple[int, int], *, enabled: bool) -> "CanvasFit":
        if type(enabled) is not bool:
            raise ValueError("Automatic resize must be a boolean switch.")
        if any(len(size) != 2 or any(type(n) is not int or n < 1 for n in size) for size in (source, target)):
            raise ValueError("Source and canvas dimensions must be positive integers.")
        if not enabled and source != target:
            raise ValueError(f"Input is {source[0]}×{source[1]}; set matching output dimensions "
                             "or enable automatic resize (resize_input=true).")
        # Integer half-up rounding avoids platform-dependent float rounding.
        numerator, denominator = (target[0], source[0]) if target[0] * source[1] <= target[1] * source[0] else (target[1], source[1])
        content = tuple(min(limit, max(1, (2 * side * numerator + denominator) // (2 * denominator)))
                        for side, limit in zip(source, target)) if enabled else source
        return cls(source, content, target, enabled)

    def image(self, source: Image.Image) -> Image.Image:
        if source.mode != "RGB" or source.size != self.source_size:
            raise ValueError("Resize requires the matching oriented RGB source image.")
        content = source.resize(self.content_size, Image.Resampling.LANCZOS) if self.content_size != source.size else source.copy()
        right, bottom = (a - b for a, b in zip(self.canvas_size, self.content_size))
        if right or bottom:
            content = Image.fromarray(np.pad(np.asarray(content), ((0, bottom), (0, right), (0, 0)), mode="edge"))
        return content

    def to_dict(self) -> dict:
        return {**{key: list(value) if isinstance(value, tuple) else value for key, value in asdict(self).items()},
                "padding_right": self.canvas_size[0] - self.content_size[0],
                "padding_bottom": self.canvas_size[1] - self.content_size[1],
                "resize_filter": "lanczos" if self.content_size != self.source_size else "none",
                "padding_mode": "replicate_edge", "anchor": "top_left", "crop": None,
                **({"alignment": 8, "max_side": 1024, "min_side": 64}
                   if self.policy == "reference_shrink_pad" else {}),
                **({"stage": "before_vae_encode", "allow_upscale": True,
                    "content_upscaled": any(a > b for a, b in zip(self.content_size, self.source_size)),
                    "latent_resampling": False}
                   if self.policy == "pixel_resize_before_encode" else {})}

    def summary(self) -> str:
        sizes = [f"{w} × {h}" for w, h in (self.source_size, self.content_size, self.canvas_size)]
        label = ("Resize reference to output" if self.policy == "pixel_resize_before_encode" else
                 "Reference fitting" if self.policy == "reference_shrink_pad" else
                 "Automatic resize" if self.enabled else "Fitting disabled")
        return (f"{label}: input {sizes[0]} → "
                f"content {sizes[1]} → output canvas {sizes[2]}. "
                f"Right/bottom edge padding: {self.canvas_size[0] - self.content_size[0]}/"
                f"{self.canvas_size[1] - self.content_size[1]} px. No cropping or stretching."
                + (" Content is never upscaled; output follows the fitted canvas." if self.policy == "reference_shrink_pad" else "")
                + (" Content may be enlarged; output follows your selected canvas." if self.policy == "pixel_resize_before_encode" else ""))
