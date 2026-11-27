"""Separate SDXL workspace; leave established SD 1.5 and FLUX controls intact."""
from dataclasses import asdict
import json
from typing import Any

from diffusion_editor.sdxl_config import SDXLRequest


def build_sdxl_tab(gr: Any, service: Any, coffee: Any) -> None:
    gr.Markdown("## Stable Diffusion XL\nSDXL Base 1.0 · custom DDIM · generation and forward-noising Img2Img. "
                "1024 × 1024 is the native model resolution. Lower resolutions are supported for smoke checks.")
    with gr.Row(elem_classes="workspace-row"):
        with gr.Column(scale=0, min_width=300, elem_classes="workspace-sidebar"):
            mode = gr.Radio([("Generate", "generate"), ("Img2Img", "img2img")], value="generate", label="SDXL operation", elem_id="sdxl-mode")
            image = gr.Image(value=coffee, type="pil", image_mode="RGB", sources=["upload"], label="SDXL input image", visible=False)
            prompt = gr.Textbox(value=SDXLRequest().prompt, label="SDXL prompt", lines=3, elem_id="sdxl-prompt")
            negative = gr.Textbox(value="", label="SDXL negative prompt")
            with gr.Row():
                width = gr.Number(1024, precision=0, label="SDXL width")
                height = gr.Number(1024, precision=0, label="SDXL height")
            steps = gr.Slider(1, 100, value=30, step=1, label="SDXL steps")
            guidance = gr.Slider(0, 20, value=5, step=0.5, label="SDXL guidance")
            strength = gr.Slider(0, 1, value=0.65, step=0.05, label="SDXL Img2Img strength", visible=False)
            seed = gr.Number(42, precision=0, label="SDXL seed")
            gr.Markdown("Img2Img keeps the uploaded dimensions; set width and height to match. "
                        "No automatic resize. The worker loads cached weights per run and releases them on exit.")
            run = gr.Button("Run SDXL", variant="primary", elem_id="sdxl-run")
        with gr.Column(elem_classes="workspace-stage"):
            result_image = gr.Image(type="pil", label="SDXL result", interactive=False, elem_id="sdxl-result")
            status = gr.Textbox(value="Ready. Weights load only when Run is pressed.", label="SDXL status", interactive=False)
            association = gr.Markdown("No completed SDXL run.")
            with gr.Row():
                png = gr.File(label="SDXL PNG", interactive=False)
                archive = gr.File(label="SDXL archive", interactive=False)
                report_file = gr.File(label="SDXL JSON", interactive=False)
            report = gr.JSON(label="SDXL executed settings and report")
    controls = [mode, prompt, negative, width, height, steps, guidance, strength, seed, image]
    mode.change(lambda value: (gr.update(visible=value == "img2img"), gr.update(visible=value == "img2img")),
                mode, [image, strength], queue=False, api_name=False)

    def execute(operation, text, neg, w, h, count, cfg, amount, random_seed, source, progress=gr.Progress()):
        try:
            from diffusion_editor.demo.app import _integer
            request = SDXLRequest(operation, text, neg, _integer(w, "Width"), _integer(h, "Height"),
                                  _integer(count, "Steps"), cfg, amount, _integer(random_seed, "Seed"))
            result = service.run(request, source, progress=lambda fraction, message: progress(fraction, desc=message))
            saved = "Executed settings: `" + json.dumps(asdict(request), ensure_ascii=True) + "`"
            return result.image, result.status, result.result_file, result.archive_file, result.report_file, result.report, saved
        except Exception as exc:
            return gr.skip(), f"Failed: {type(exc).__name__}: {exc}. Previous results were retained.", *([gr.skip()] * 5)

    outputs = [result_image, status, png, archive, report_file, report, association]
    run.click(execute, controls, outputs, api_name="sdxl_run", concurrency_id="inference", concurrency_limit=1)
    for component in controls:
        component.input(lambda: "Settings changed. Any displayed output belongs to its saved executed settings.",
                        outputs=status, queue=False, api_name=False)
