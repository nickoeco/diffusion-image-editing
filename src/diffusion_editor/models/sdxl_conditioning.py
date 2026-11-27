"""Dual penultimate CLIP states, projected pooled text and SDXL size IDs."""
from collections.abc import Callable, Sequence
import warnings

import torch
from torch import Tensor

from diffusion_editor.models.sdxl_backend import SDXLBackend


def _prompts(value: str | Sequence[str]) -> list[str]:
    result = [value] if isinstance(value, str) else list(value)
    if not result or any(not isinstance(item, str) for item in result):
        raise ValueError("Prompts must be a nonempty batch of strings.")
    return result


class SDXLTextEncoder:
    """Adapt the existing tensor conditioning contract without changing SD 1.5.

    One request owns this adapter. Its pooled states always belong to the most
    recent returned hidden-state batch. Empty negative text uses exact zeros.
    """

    def __init__(self, backend: SDXLBackend) -> None:
        self.backend = backend
        self.pooled: Tensor | None = None

    @torch.inference_mode()
    def _encode(self, prompts: list[str]) -> tuple[Tensor, Tensor]:
        self.backend.prepare_text()
        hidden = []
        pooled = None
        for tokenizer, encoder in zip(self.backend.tokenizers, self.backend.text_encoders):
            encoder.to(self.backend.device)
            try:
                untruncated = tokenizer(prompts, padding="longest", return_tensors="pt")["input_ids"]
                if untruncated.shape[-1] > tokenizer.model_max_length:
                    warnings.warn("SDXL prompt was truncated to the CLIP token limit.", UserWarning, stacklevel=2)
                tokens = tokenizer(prompts, padding="max_length", max_length=tokenizer.model_max_length,
                                   truncation=True, return_tensors="pt")
                result = encoder(tokens["input_ids"].to(self.backend.device), output_hidden_states=True)
                hidden.append(result.hidden_states[-2].detach())
                if getattr(result, "text_embeds", None) is not None:
                    pooled = result.text_embeds.detach()
            finally:
                encoder.to("cpu")
                self.backend._release_cache()
        if pooled is None or hidden[0].shape[:2] != hidden[1].shape[:2]:
            raise ValueError("SDXL requires aligned dual text states and projected pooled text from encoder 2.")
        self.backend.activate_vae()
        return torch.cat(hidden, dim=-1), pooled

    def encode_prompt(self, prompt: str | Sequence[str]) -> Tensor:
        hidden, self.pooled = self._encode(_prompts(prompt))
        return hidden

    def encode_prompt_pair(self, prompt: str | Sequence[str], negative_prompt: str | Sequence[str] = "") -> Tensor:
        positive = _prompts(prompt)
        negative = [negative_prompt] * len(positive) if isinstance(negative_prompt, str) else _prompts(negative_prompt)
        if len(negative) != len(positive):
            raise ValueError("Positive and negative prompt batch sizes must match.")
        if all(item == "" for item in negative):
            hidden, pooled = self._encode(positive)
            self.pooled = torch.cat((torch.zeros_like(pooled), pooled))
            return torch.cat((torch.zeros_like(hidden), hidden))
        hidden, self.pooled = self._encode(negative + positive)
        return hidden


class SDXLNoisePredictor:
    def __init__(self, backend: SDXLBackend, text: SDXLTextEncoder, spatial_factor: int) -> None:
        self.backend, self.text, self.spatial_factor = backend, text, spatial_factor
        self.calls = 0
        self.batch_elements = 0
        self.on_step: Callable[[int], None] | None = None

    @torch.inference_mode()
    def __call__(self, latent: Tensor, timestep: int, embeddings: Tensor) -> Tensor:
        pooled = self.text.pooled
        if pooled is None or pooled.shape[0] != embeddings.shape[0] or latent.shape[0] != embeddings.shape[0]:
            raise ValueError("SDXL latent, token and pooled conditioning batches must match.")
        self.backend.activate_unet()
        device, dtype = self.backend.device, self.backend.dtype
        height, width = (size * self.spatial_factor for size in latent.shape[-2:])
        # Inputs are never silently cropped or resized: original == target size.
        time_ids = torch.tensor([[height, width, 0, 0, height, width]], device=device, dtype=dtype)
        time_ids = time_ids.repeat(latent.shape[0], 1)
        output = self.backend.unet(latent.to(device=device, dtype=dtype), timestep,
            encoder_hidden_states=embeddings.to(device=device, dtype=dtype),
            added_cond_kwargs={"text_embeds": pooled.to(device=device, dtype=dtype), "time_ids": time_ids}).sample
        self.calls += 1
        self.batch_elements += latent.shape[0]
        if self.on_step is not None:
            self.on_step(self.calls)
        return output.float()
