"""Lightweight SDXL request validation; no model imports."""
from dataclasses import dataclass
import math


@dataclass(frozen=True)
class SDXLRequest:
    mode: str = "generate"
    prompt: str = "a photograph of a red apple on a wooden table, natural daylight"
    negative_prompt: str = ""
    width: int = 1024
    height: int = 1024
    steps: int = 30
    guidance: float = 5.0
    strength: float = 0.65
    seed: int = 42
    resize_input: bool = False
    resize_to_output: bool = False

    def __post_init__(self) -> None:
        if type(self.resize_input) is not bool:
            raise ValueError("Automatic resize must be a boolean switch.")
        if type(self.resize_to_output) is not bool:
            raise ValueError("Resize to output must be a boolean switch.")
        if self.mode == "generate":
            object.__setattr__(self, "resize_input", False)
            object.__setattr__(self, "resize_to_output", False)
        if self.mode not in ("generate", "img2img"):
            raise ValueError("SDXL supports generate and img2img in this entrypoint.")
        if not isinstance(self.prompt, str) or not self.prompt.strip() or len(self.prompt) > 8000:
            raise ValueError("Enter a prompt of 1–8000 characters.")
        if not isinstance(self.negative_prompt, str) or len(self.negative_prompt) > 8000:
            raise ValueError("Negative prompt must be text of at most 8000 characters.")
        if any(type(n) is not int or n < 64 or n > 1024 or n % 8 for n in (self.width, self.height)):
            raise ValueError("Width and height must be integer multiples of 8 in [64,1024].")
        if type(self.steps) is not int or not 1 <= self.steps <= 100:
            raise ValueError("Steps must be an integer in [1,100].")
        if type(self.seed) is not int or not 0 <= self.seed < 2**32:
            raise ValueError("Seed must be an integer in [0,2**32).")
        for name, maximum in (("guidance", 20), ("strength", 1)):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not 0 <= value <= maximum:
                raise ValueError(f"{name} must be finite in [0,{maximum}].")
