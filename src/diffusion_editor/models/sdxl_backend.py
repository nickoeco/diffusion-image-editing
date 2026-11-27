"""Pinned SDXL Base components with explicit, sequential device placement."""
from dataclasses import dataclass
from typing import Any

from diffusion_editor.config import ProjectConfig
from diffusion_editor.models.sd_backend import resolve_runtime

MODEL_ID = "stabilityai/stable-diffusion-xl-base-1.0"
REVISION = "462165984030d82259a11f4367a4eed129e94a7b"


@dataclass
class SDXLBackend:
    vae: Any
    tokenizers: tuple[Any, Any]
    text_encoders: tuple[Any, Any]
    unet: Any
    scheduler: Any
    device: str
    dtype: Any
    config: ProjectConfig
    _active: str | None = None

    @classmethod
    def load(cls, config: ProjectConfig) -> "SDXLBackend":
        """Load components on CPU; the orchestration stages activate them lazily.

        The official Euler config supplies training betas, not an Euler solver.
        DDIMScheduler supplies the existing custom sampler's integer grid only.
        """
        import torch
        from diffusers import AutoencoderKL, DDIMScheduler, UNet2DConditionModel
        from transformers import CLIPTextModel, CLIPTextModelWithProjection, CLIPTokenizer

        if config.model_id != MODEL_ID or config.revision != REVISION:
            raise ValueError("This SDXL adapter requires the verified Base 1.0 model and pinned revision.")
        device, dtype = resolve_runtime(config, torch)
        common = dict(revision=config.revision, cache_dir=config.cache_dir,
                      local_files_only=config.local_files_only, token=False)
        # The prepared cache contains FP16 neural weights; CPU explicitly upcasts
        # those same weights. It does not claim original FP32-weight execution.
        neural = dict(common, variant="fp16", use_safetensors=True, torch_dtype=dtype)
        scheduler = DDIMScheduler.from_pretrained(config.model_id, subfolder="scheduler",
                                                  clip_sample=False, **common)
        if scheduler.config.prediction_type != "epsilon":
            raise ValueError("SDXL custom DDIM requires epsilon prediction.")
        tokenizers = tuple(CLIPTokenizer.from_pretrained(config.model_id, subfolder=name, **common)
                           for name in ("tokenizer", "tokenizer_2"))
        encoders = (CLIPTextModel.from_pretrained(config.model_id, subfolder="text_encoder", **neural),
                    CLIPTextModelWithProjection.from_pretrained(config.model_id, subfolder="text_encoder_2", **neural))
        unet = UNet2DConditionModel.from_pretrained(config.model_id, subfolder="unet", **neural)
        vae = AutoencoderKL.from_pretrained(config.model_id, subfolder="vae", torch_dtype=torch.float32,
                                           use_safetensors=True, **common)
        for model in (*encoders, unet, vae):
            model.eval().requires_grad_(False)
        if unet.config.in_channels != vae.config.latent_channels or unet.config.addition_embed_type != "text_time":
            raise ValueError("Expected SDXL Base latent channels and text_time conditioning.")
        if unet.config.cross_attention_dim != sum(e.config.hidden_size for e in encoders):
            raise ValueError("SDXL text widths do not match the U-Net cross-attention width.")
        if unet.add_embedding.linear_1.in_features != 6 * unet.config.addition_time_embed_dim + encoders[1].config.projection_dim:
            raise ValueError("SDXL pooled text and six size/crop IDs do not match the U-Net projection.")
        vae.enable_tiling()
        vae.enable_slicing()
        return cls(vae, tokenizers, encoders, unet, scheduler, device, dtype, config)

    def activate_vae(self) -> None:
        """Keep the FP32 VAE and U-Net mutually exclusive on CUDA."""
        if self._active == "vae":
            return
        self.unet.to("cpu")
        self._release_cache()
        self.vae.to(self.device)
        self._active = "vae"

    def activate_unet(self) -> None:
        if self._active == "unet":
            return
        self.vae.to("cpu")
        self._release_cache()
        self.unet.to(self.device)
        self._active = "unet"

    def prepare_text(self) -> None:
        self.unet.to("cpu")
        self.vae.to("cpu")
        self._release_cache()
        self._active = "text"

    def _release_cache(self) -> None:
        if self.device == "cuda":
            import torch
            torch.cuda.empty_cache()
