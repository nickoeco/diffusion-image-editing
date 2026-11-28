"""Persistent Gradio page for the isolated, labelled FLUX reference backend."""
from __future__ import annotations

import logging
from typing import Any

from PIL import Image

from diffusion_editor.demo.flux_service import FluxRequest, request_digest
from diffusion_editor.demo.workspace_state import integer
from diffusion_editor.demo.image_fit import ImageFit
from diffusion_editor.demo.inputs import normalize_image
from diffusion_editor.demo.output_size import OutputSize

logger = logging.getLogger(__name__)


def build_flux_tab(gr: Any, service: Any, coffee: Image.Image) -> None:
    gr.Markdown("# FLUX · Klein 4B\nGenerate an image or describe a change to an uploaded image. Runs locally with four sampling steps.")
    saved = gr.State(None)
    with gr.Row(elem_classes="workspace-row"):
        with gr.Column(scale=0, min_width=300, elem_classes="workspace-sidebar"):
            with gr.Column(elem_classes="workspace-controls"):
                operation = gr.Radio(["Generate", "Edit image"], value="Generate", label="Task", elem_id="flux-operation")
                with gr.Group(visible=False) as reference_group:
                    original = gr.Image(type="pil", image_mode="RGB", format="png", sources=["upload"],
                                        label="Reference image", height=200, elem_id="flux-reference")
                    fit_reference = gr.Checkbox(True, label="Fit reference to model (shrink / pad)", elem_id="flux-fit")
                    size_info = gr.Markdown("Automatic fitting is on: shrink if needed and pad to multiples of 16.", elem_id="flux-sizing")
                    reference_preview = gr.Image(type="pil", format="png", height=200, interactive=False,
                                                 label="Reference sent to FLUX", elem_id="flux-prepared-reference")
                    example = gr.Button("Load coffee example (fit to model)", size="sm", elem_id="flux-example")
                    gr.Markdown("Describe the change in the instruction. This edits the whole image; it does not use a spatial mask.")
                    follow_reference = gr.Checkbox(True, label="Match output to prepared reference", elem_id="flux-follow-reference")
                prompt = gr.Textbox(label="Prompt / editing instruction", lines=4, elem_id="flux-prompt",
                                   value="A photograph of a red ceramic mug on a wooden table, soft daylight, a plain neutral background.")
                with gr.Row():
                    width = gr.Number(512, precision=0, label="Output width", min_width=100, elem_id="flux-width")
                    height = gr.Number(512, precision=0, label="Output height", min_width=100, elem_id="flux-height")
                auto_output = gr.Checkbox(True, label="Adapt output size to model", elem_id="flux-auto-output")
                output_sizing = gr.Markdown(OutputSize.plan(512, 512, alignment=16).summary(), elem_id="flux-output-sizing")
                seed = gr.Number(42, precision=0, label="Seed", elem_id="flux-seed")
                gr.Markdown("Distilled Klein 4B · protected INT8 · 4 steps · guidance 1", elem_classes="workspace-summary")
            run = gr.Button("Run FLUX", variant="primary", elem_id="flux-run")
            status = gr.Textbox(value="Ready. The FLUX runtime starts only when you run.", label="FLUX status",
                                interactive=False, lines=3, elem_id="flux-status")
        with gr.Column(elem_classes="workspace-stage"):
            badge = gr.Markdown("No completed FLUX run yet.", elem_id="flux-badge")
            result_image = gr.Image(label="FLUX result", type="pil", format="png", interactive=False,
                                    height=490, elem_id="flux-result")
            with gr.Row():
                png = gr.File(label="Result PNG", interactive=False)
                report_file = gr.File(label="Run JSON", interactive=False)
                archive = gr.File(label="Run archive", interactive=False)
            with gr.Accordion("Run details", open=False):
                gr.Markdown("FLUX reference backend. The archive preserves the literal prompt, input image, model revision and quantization settings. Judge editing quality separately from successful execution.")
                report = gr.JSON(label="Executed FLUX request and runtime", elem_id="flux-report")
    controls = [operation, prompt, width, height, seed, original, fit_reference, auto_output, follow_reference]

    def output_plan(mode, image, w, h, fit, automatic, follow):
        if mode == "Edit image" and follow and image is not None:
            w, h = ImageFit.plan(normalize_image(image).size, enabled=fit, alignment=16).canvas_size
        return OutputSize.plan(w, h, alignment=16, enabled=automatic)

    def request(mode, text, w, h, number, image=None, fit=True, automatic=True, follow=True):
        output = output_plan(mode, image, w, h, fit, automatic, follow)
        return FluxRequest(mode, text, *output.size, integer(number, "Seed"), fit)

    def association(mode, text, w, h, number, image, fit, automatic, follow, previous):
        if previous is None:
            return "No completed FLUX run yet."
        try:
            current = request_digest(request(mode, text, w, h, number, image, fit, automatic, follow), image)
        except ValueError:
            current = None
        prefix = "Completed" if current == previous["digest"] else "Settings changed — showing previous result"
        return f"{prefix} · run `{previous['run_id']}`"

    operation.input(lambda mode: gr.update(visible=mode == "Edit image"), operation, reference_group,
                    queue=False, api_name=False)
    example.click(lambda: (coffee.copy(), "Change the ceramic cup to blue. Keep the coffee and wooden table.", True),
                  outputs=[original, prompt, fit_reference], queue=False, api_name=False)

    def preview(image, enabled):
        if image is None:
            return None, "Upload a reference image."
        source = normalize_image(image)
        fit = ImageFit.plan(source.size, enabled=enabled, alignment=16)
        return fit.image(source), fit.summary()

    original.change(preview, [original, fit_reference], [reference_preview, size_info], queue=False, api_name=False)
    fit_reference.change(preview, [original, fit_reference], [reference_preview, size_info], queue=False, api_name=False)
    def adapt_output(mode, image, w, h, fit, automatic, follow):
        locked = mode == "Edit image" and follow and image is not None
        try:
            plan = output_plan(mode, image, w, h, fit, automatic, follow)
            return (gr.update(value=plan.size[0], interactive=not locked),
                    gr.update(value=plan.size[1], interactive=not locked),
                    plan.summary() + (" Follows the prepared reference." if locked else " Independent output dimensions."))
        except ValueError as exc:
            return gr.update(interactive=not locked), gr.update(interactive=not locked), str(exc)

    sizing_inputs = [operation, original, width, height, fit_reference, auto_output, follow_reference]
    sizing_outputs = [width, height, output_sizing]
    for component in (operation, original, fit_reference, auto_output, follow_reference):
        component.change(adapt_output, sizing_inputs, sizing_outputs, queue=False, api_name=False)
    for component in (width, height):
        component.blur(adapt_output, sizing_inputs, sizing_outputs, queue=False, api_name=False)
    for control in controls:
        control.change(association, controls + [saved], badge, queue=False, api_name=False)

    outputs = [result_image, status, report, png, report_file, archive, saved]

    def execute(mode, text, w, h, number, image, fit=True, automatic=True, follow=True, progress=gr.Progress()):
        try:
            result = service.run(request(mode, text, w, h, number, image, fit, automatic, follow), image,
                                 progress=lambda fraction, message: progress(fraction, desc=message))
            return (result.image, result.status, result.report, result.result_file, result.report_file,
                    result.archive_file, {"digest": result.digest, "run_id": result.run_id})
        except Exception as exc:
            logger.exception("FLUX reference request failed")
            retained = [gr.skip() for _ in outputs]
            retained[1] = f"Failed: {type(exc).__name__}: {exc}. Previous completed result, if any, was retained."
            return tuple(retained)

    run.click(execute, controls, outputs, api_name="flux_run", concurrency_limit=1,
              concurrency_id="inference").then(association, controls + [saved], badge,
                                                queue=False, api_name=False)
