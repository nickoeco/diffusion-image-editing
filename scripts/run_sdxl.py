"""Explicit SDXL GPU worker: components + our custom DDIM, never a pipeline."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

from diffusion_editor.config import load_config
from diffusion_editor.sdxl_config import SDXLRequest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/sdxl-base.yaml")
    parser.add_argument("--request", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--run-gpu", action="store_true", help="Explicitly authorize real GPU inference")
    parser.add_argument("--allow-download", action="store_true", help="Explicitly authorize uncached large weights")
    args = parser.parse_args()
    if not args.run_gpu:
        parser.error("Real-weight execution requires --run-gpu.")
    request = SDXLRequest(**json.loads(args.request.read_text(encoding="utf-8")))
    config = replace(load_config(args.config), device="cuda", local_files_only=not args.allow_download)
    if (request.mode == "img2img") != (args.image is not None):
        parser.error("Supply --image exactly when mode is img2img.")
    from PIL import Image, ImageOps
    from diffusion_editor.sdxl_inputs import resolve_sdxl_input

    original = source = fit = None
    if args.image:
        with Image.open(args.image) as opened:
            original = ImageOps.exif_transpose(opened).convert("RGB")
        request, fit = resolve_sdxl_input(request, original.size)
        source = fit.image(original)

    import torch
    from diffusion_editor.models.sdxl_backend import SDXLBackend
    from diffusion_editor.pipelines.sdxl import SDXLForwardEditingPipeline, SDXLGenerationPipeline
    from diffusion_editor.utils.environment import inspect_environment
    from diffusion_editor.utils.image_utils import tensor_to_images

    def notify(fraction: float, message: str) -> None:
        print("SDXL_PROGRESS " + json.dumps({"fraction": fraction, "message": message}), flush=True)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    notify(0.08, "Loading pinned SDXL components")
    torch.cuda.reset_peak_memory_stats()
    backend = SDXLBackend.load(config)
    loaded = time.perf_counter()
    notify(0.22, "Encoding dual CLIP conditioning and sampling with custom DDIM")
    common = dict(num_steps=request.steps, guidance_scale=request.guidance, seed=request.seed,
                  negative_prompt=request.negative_prompt)
    pipeline = SDXLGenerationPipeline(backend) if source is None else SDXLForwardEditingPipeline(backend)
    pipeline.predict_noise.on_step = lambda count: notify(0.25 + 0.55 * count / request.steps,
                                                         f"Custom SDXL DDIM: {count} reverse updates completed")
    with torch.inference_mode():
        if request.mode == "generate":
            result = pipeline.generate(request.prompt, width=request.width, height=request.height, **common)
            output = result.image
        else:
            result = pipeline.img2img(source, request.prompt, strength=request.strength, **common)
            output = result.edited_image
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - loaded
    notify(0.9, "Saving image and reproducibility report")
    target = args.output_dir / "output.png"
    tensor_to_images(output)[0].save(target)
    if source is not None:
        original.save(args.output_dir / "input.png")
        source.save(args.output_dir / "prepared_input.png")
        tensor_to_images(result.vae_reconstruction)[0].save(args.output_dir / "vae.png")
    initial = result.initial_latent if source is None else result.noise
    report = {"backend": "sdxl_base_1_0", "method": "custom_ddim_eta0_cfg", "config": config.to_dict(),
        "run_id": args.output_dir.name,
        "request": asdict(request), "license": "CreativeML Open RAIL++-M", "model_load_seconds": loaded - started,
        "compute_seconds": elapsed, "timesteps": list(result.sampling.timesteps),
        "reverse_steps": len(result.sampling.timesteps) - 1, "unet_forward_calls": pipeline.predict_noise.calls,
        "unet_batch_elements": pipeline.predict_noise.batch_elements,
        "conditioning": {"hidden_states": "concatenated penultimate layers from both CLIPs",
            "pooled": "projected encoder-2 text_embeds", "cfg_order": "unconditional,conditional",
            "empty_negative": "zero token and pooled embeddings", "time_ids": [request.height, request.width, 0, 0, request.height, request.width]},
        "scheduler": {"checkpoint": "EulerDiscreteScheduler", "grid": "DDIMScheduler leading, steps_offset=1",
            "solver": "custom DDIM eta=0", "clean_alpha": 1.0, "clean_timestep": -1},
        "noise": {"device": "cpu", "dtype": "float32", "sha256": hashlib.sha256(initial.cpu().numpy().tobytes()).hexdigest()},
        "runtime": {"device": backend.device, "neural_dtype": str(backend.dtype), "vae_dtype": "torch.float32",
            "weight_files": "FP16 U-Net/CLIPs; original FP32 VAE", "placement": "sequential component offload",
            "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated()},
        "output_png_sha256": hashlib.sha256(target.read_bytes()).hexdigest(), "environment": inspect_environment(),
        "metrics": None, "acceptance": "Technical smoke only; semantic acceptance has not been established."}
    if source is not None:
        report["input_png_sha256"] = hashlib.sha256((args.output_dir / "input.png").read_bytes()).hexdigest()
        report["prepared_input_png_sha256"] = hashlib.sha256((args.output_dir / "prepared_input.png").read_bytes()).hexdigest()
        report["input_preprocessing"] = fit.to_dict()
        report["input_encoding"] = {"prepared_image_size": list(source.size),
            "vae_spatial_factor": pipeline.vae.spatial_factor,
            "encoded_latent_shape": list(result.noise.shape),
            "pixel_resize_before_encode": request.resize_to_output, "latent_resampling": False}
        from diffusion_editor.evaluation.metrics import reconstruction_metrics
        report["source_comparison"] = {**reconstruction_metrics(result.original, output),
            "coordinate_space": "prepared_input_canvas",
            "note": "Compared against the prepared input, including padding. Source similarity is not semantic editing acceptance."}
        # Exact agreement is represented without invalid JSON Infinity literals.
        import math
        if not math.isfinite(report["source_comparison"]["psnr_db"]):
            report["source_comparison"]["psnr_db"] = "Infinity"
    (args.output_dir / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    notify(1.0, "SDXL complete")


if __name__ == "__main__":
    main()
