"""SDXL adapters reuse the existing custom generation and noising algorithms."""
from typing import Any

from PIL import Image
from torch import Tensor

from diffusion_editor.models.sdxl_backend import SDXLBackend
from diffusion_editor.models.sdxl_conditioning import SDXLNoisePredictor, SDXLTextEncoder
from diffusion_editor.models.vae import VAEWrapper
from diffusion_editor.pipelines.forward_editing import ForwardEditingPipeline
from diffusion_editor.pipelines.generation import TextToImagePipeline


class SDXLVAE(VAEWrapper):
    def __init__(self, backend: SDXLBackend) -> None:
        super().__init__(backend.vae)
        self.backend = backend

    def encode_image(self, image: Image.Image | Tensor) -> Tensor:
        self.backend.activate_vae()
        return super().encode_image(image)

    def decode_latents(self, latents: Tensor) -> Tensor:
        self.backend.activate_vae()
        return super().decode_latents(latents)


def _initialize(pipeline: Any, backend: SDXLBackend) -> None:
    pipeline.backend = backend
    pipeline.vae = SDXLVAE(backend)
    pipeline.text = SDXLTextEncoder(backend)
    pipeline.predict_noise = SDXLNoisePredictor(backend, pipeline.text, pipeline.vae.spatial_factor)


class SDXLGenerationPipeline(TextToImagePipeline):
    """The shared Gaussian-prior, manual CFG and eta=0 DDIM implementation."""
    def __init__(self, backend: SDXLBackend) -> None:
        _initialize(self, backend)


class SDXLForwardEditingPipeline(ForwardEditingPipeline):
    """The shared forward-noising and updated-level known-region implementation.

    No inversion, refiner, nine-channel checkpoint or built-in editing pipeline.
    Masking remains available programmatically; the initial UI exposes Img2Img.
    """
    def __init__(self, backend: SDXLBackend) -> None:
        _initialize(self, backend)
