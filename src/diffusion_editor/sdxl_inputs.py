"""Resolve SDXL reference geometry before launching model inference."""
from dataclasses import replace

from diffusion_editor.sdxl_config import SDXLRequest
from diffusion_editor.utils.image_resize import CanvasFit


def resolve_sdxl_input(request: SDXLRequest, source_size: tuple[int, int]) -> tuple[SDXLRequest, CanvasFit]:
    """Explicit pixel resize takes precedence; default reference fitting never upscales."""
    if request.mode != "img2img":
        raise ValueError("Reference preparation requires an Img2Img request.")
    if request.resize_to_output:
        fit = CanvasFit.plan(source_size, (request.width, request.height), enabled=True)
        return request, replace(fit, policy="pixel_resize_before_encode")
    if request.resize_input:
        fit = CanvasFit.reference(source_size)
        return replace(request, width=fit.canvas_size[0], height=fit.canvas_size[1]), fit
    return request, CanvasFit.plan(source_size, (request.width, request.height), enabled=False)
