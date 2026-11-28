"""Separate SDXL workspace; leave established SD 1.5 and FLUX controls intact."""
import json
from typing import Any

from diffusion_editor.sdxl_config import SDXLRequest
from diffusion_editor.demo.inputs import normalize_image
from diffusion_editor.sdxl_inputs import resolve_sdxl_input
from diffusion_editor.demo.output_size import OutputSize


def build_sdxl_tab(gr: Any, service: Any, coffee: Any) -> None:
    gr.Markdown("## Stable Diffusion XL\nSDXL Base 1.0 · custom DDIM · generation and forward-noising Img2Img. "
                "1024 × 1024 is the native model resolution. Lower resolutions are supported for smoke checks.")
    with gr.Row(elem_classes="workspace-row"):
        with gr.Column(scale=0, min_width=300, elem_classes="workspace-sidebar"):
            mode = gr.Radio([("Generate", "generate"), ("Img2Img", "img2img")], value="generate", label="SDXL operation", elem_id="sdxl-mode")
            image = gr.Image(value=coffee, type="pil", image_mode="RGB", format="png", sources=["upload"], label="SDXL input image", visible=False)
            prompt = gr.Textbox(value=SDXLRequest().prompt, label="SDXL prompt", lines=3, elem_id="sdxl-prompt")
            negative = gr.Textbox(value="", label="SDXL negative prompt")
            with gr.Row():
                width = gr.Number(1024, precision=0, label="SDXL width", elem_id="sdxl-width")
                height = gr.Number(1024, precision=0, label="SDXL height", elem_id="sdxl-height")
            auto_output = gr.Checkbox(True, label="Adapt output size to model", elem_id="sdxl-auto-output")
            output_sizing = gr.Markdown(OutputSize.plan(1024, 1024).summary(), elem_id="sdxl-output-sizing")
            with gr.Group(visible=False) as resizing:
                resize_to_output = gr.Checkbox(False, label="Resize reference to output canvas (allow upscaling)",
                    info="Scheme 1: choose a larger width/height above. Resize pixels before encoding; preserve aspect ratio and pad edges.",
                    elem_id="sdxl-resize-to-output")
                resize_input = gr.Checkbox(True, label="Fit reference to model (shrink / pad)", elem_id="sdxl-resize")
                sizing = gr.Markdown("Shrink only above 1024 pixels; pad to multiples of 8. Output follows the prepared reference.", elem_id="sdxl-sizing")
                prepared_preview = gr.Image(type="pil", format="png", interactive=False, height=180,
                                            label="Prepared SDXL input", elem_id="sdxl-prepared-input")
            steps = gr.Slider(1, 100, value=30, step=1, label="SDXL steps")
            guidance = gr.Slider(0, 20, value=5, step=0.5, label="SDXL guidance")
            strength = gr.Slider(0, 1, value=0.65, step=0.05, label="SDXL Img2Img strength", visible=False)
            seed = gr.Number(42, precision=0, label="SDXL seed")
            gr.Markdown("Default reference fitting only shrinks/pads. To enlarge a small image, enable **Resize reference to output canvas** "
                        "and choose the output dimensions. This overrides shrink-only fitting, preserves aspect ratio and may add edge padding. "
                        "Original and prepared inputs are saved. Enlarging does not guarantee recovered detail or a particular style. "
                        "The worker loads cached weights per run and releases them on exit.")
            run = gr.Button("Run SDXL", variant="primary", elem_id="sdxl-run")
        with gr.Column(elem_classes="workspace-stage"):
            result_image = gr.Image(type="pil", format="png", label="SDXL result", interactive=False, elem_id="sdxl-result")
            status = gr.Textbox(value="Ready. Weights load only when Run is pressed.", label="SDXL status", interactive=False)
            association = gr.Markdown("No completed SDXL run.")
            with gr.Row():
                png = gr.File(label="SDXL PNG", interactive=False)
                archive = gr.File(label="SDXL archive", interactive=False)
                report_file = gr.File(label="SDXL JSON", interactive=False)
            report = gr.JSON(label="SDXL executed settings and report")
    controls = [mode, prompt, negative, width, height, steps, guidance, strength, seed, image, resize_input, auto_output, resize_to_output]
    mode.change(lambda value: tuple(gr.update(visible=value == "img2img") for _ in range(3)),
                mode, [image, strength, resizing], queue=False, api_name=False)

    def preview(operation, source, w, h, enabled, to_output=False):
        if operation != "img2img" or source is None:
            return None, "Upload an image to preview the input transform."
        try:
            from diffusion_editor.demo.app import _integer
            automatic = enabled and not to_output
            request = SDXLRequest(mode="img2img", width=1024 if automatic else _integer(w, "Width"),
                                  height=1024 if automatic else _integer(h, "Height"), resize_input=enabled,
                                  resize_to_output=to_output)
            original = normalize_image(source)
            request, fit = resolve_sdxl_input(request, original.size)
            return fit.image(original), fit.summary()
        except ValueError as exc:
            return None, str(exc)

    def reference_changed(operation, source, w, h, enabled, auto_enabled, to_output=False):
        automatic = operation == "img2img" and enabled and not to_output
        # Reference fitting determines the size independently of stale manual fields.
        if automatic:
            w, h = 1024, 1024
            prepared, summary = preview(operation, source, 1024, 1024, enabled, to_output)
        else:
            try:
                fit = OutputSize.plan(w, h, enabled=auto_enabled)
            except ValueError as exc:
                return None, str(exc), gr.update(interactive=True), gr.update(interactive=True), str(exc)
            w, h = fit.size
            prepared, summary = preview(operation, source, w, h, enabled, to_output)
        if prepared is not None and automatic:
            return prepared, summary, gr.update(value=prepared.width, interactive=False), gr.update(value=prepared.height, interactive=False), f"Output {prepared.width} × {prepared.height} px · follows the prepared reference."
        if operation == "img2img" and to_output:
            # A blur response must not overwrite a later edit to the other field.
            # Keep typed requests; show the effective canvas in the preview/text
            # and normalize the same raw pair again at execution.
            return prepared, summary, gr.update(interactive=True), gr.update(interactive=True), fit.summary()
        return prepared, summary, gr.update(value=w, interactive=not automatic), gr.update(value=h, interactive=not automatic), OutputSize.plan(w, h, enabled=auto_enabled).summary()

    resize_to_output.change(lambda flag: gr.update(interactive=not flag), resize_to_output, resize_input,
                            queue=False, api_name=False)
    for component in (mode, image, resize_input, auto_output, resize_to_output):
        component.change(reference_changed, [mode, image, width, height, resize_input, auto_output, resize_to_output],
                         [prepared_preview, sizing, width, height, output_sizing], queue=False, api_name=False)
    for component in (width, height):
        component.blur(reference_changed, [mode, image, width, height, resize_input, auto_output, resize_to_output], [prepared_preview, sizing, width, height, output_sizing],
                         queue=False, api_name=False)

    def execute(operation, text, neg, w, h, count, cfg, amount, random_seed, source, resize=True, automatic=True, to_output=False, progress=gr.Progress()):
        try:
            from diffusion_editor.demo.app import _integer
            dimensions = (1024, 1024) if operation == "img2img" and resize and not to_output else OutputSize.plan(w, h, enabled=automatic).size
            request = SDXLRequest(operation, text, neg, *dimensions,
                                  _integer(count, "Steps"), cfg, amount, _integer(random_seed, "Seed"), resize,
                                  resize_to_output=to_output)
            result = service.run(request, source, progress=lambda fraction, message: progress(fraction, desc=message))
            saved = "Executed settings: `" + json.dumps(result.report["request"], ensure_ascii=True) + "`"
            return result.image, result.status, result.result_file, result.archive_file, result.report_file, result.report, saved
        except Exception as exc:
            return gr.skip(), f"Failed: {type(exc).__name__}: {exc}. Previous results were retained.", *([gr.skip()] * 5)

    outputs = [result_image, status, png, archive, report_file, report, association]
    run.click(execute, controls, outputs, api_name="sdxl_run", concurrency_id="inference", concurrency_limit=1)
    for component in controls:
        component.input(lambda: "Settings changed. Any displayed output belongs to its saved executed settings.",
                        outputs=status, queue=False, api_name=False)
