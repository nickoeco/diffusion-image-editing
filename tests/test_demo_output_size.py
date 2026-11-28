"""UI geometry contracts, independent of checkpoints and CUDA."""
from unittest.mock import Mock

from PIL import Image
import pytest

from diffusion_editor.demo.output_size import OutputSize, fit_margins
from diffusion_editor.demo.workspace_state import outpaint_preview


@pytest.mark.parametrize("alignment,raw,expected", [
    (8, (600, 401), (600, 408)), (16, (600, 401), (608, 416)),
    (8, (1501, 1001), (1024, 688)), (16, (1001, 1501), (688, 1024)),
    (8, (1, 1), (64, 64)), (16, (10000, 1), (1024, 64)),
    (8, (512, 768), (512, 768)), (16, (64.1, 80), (80, 80)),
])
def test_output_geometry_and_idempotence(alignment, raw, expected):
    fit = OutputSize.plan(*raw, alignment=alignment)
    assert fit.size == expected
    assert OutputSize.plan(*fit.size, alignment=alignment).size == expected
    assert fit.to_dict()["requested"] == raw


@pytest.mark.parametrize("size", [(0, 64), (-1, 64), (None, 64), (True, 64), (float("nan"), 64), (64, float("inf"))])
def test_invalid_output_sizes_fail_before_inference(size):
    with pytest.raises(ValueError, match="finite positive"):
        OutputSize.plan(*size)


@pytest.mark.parametrize("alignment,size", [(8, (65, 64)), (16, (72, 64)), (8, (2048, 1024)), (8, (1, 64))])
def test_disabled_output_fit_stays_strict(alignment, size):
    with pytest.raises(ValueError):
        OutputSize.plan(*size, alignment=alignment, enabled=False)


@pytest.mark.parametrize("size,margins,expected", [
    ((512, 512), (0, 7, 0, 0), (0, 8, 0, 0)),
    ((1000, 800), (30, 30, 0, 500), (12, 12, 0, 224)),
    ((512, 512), (7, 0, 0, 0), (8, 0, 0, 0)),
    ((61, 57), (0, 7, 0, 0), (0, 11, 7, 0)),
])
def test_extension_fits_margins_without_resampling_source(size, margins, expected):
    fitted = fit_margins(size, *margins)
    assert fitted == expected
    image = Image.new("RGB", size, (123, 45, 67))
    canvas, _, _ = outpaint_preview(image, *fitted, 0, "edge")
    l, r, t, b = fitted
    assert canvas.size == (size[0] + l + r, size[1] + t + b)
    assert canvas.crop((l, t, l + size[0], t + size[1])).tobytes() == image.tobytes()
    assert max(canvas.size) <= 1024 and all(n % 8 == 0 for n in canvas.size)


def test_full_canvas_and_invalid_margins_fail_actionably():
    with pytest.raises(ValueError, match="No room"):
        fit_margins((1024, 1024), 0, 1, 0, 0)
    for margins in ((0, 0, 0, 0), (-1, 8, 0, 0), (0, 1.5, 0, 0)):
        with pytest.raises(ValueError):
            fit_margins((512, 512), *margins)
    assert fit_margins((512, 512), 0, 7, 0, 0, enabled=False) == (0, 7, 0, 0)


@pytest.mark.demo
def test_visible_tab_geometry_callbacks_and_execution_preflight():
    gr = pytest.importorskip("gradio")
    from diffusion_editor.demo.app import create_app
    owner, flux, sdxl = Mock(), Mock(), Mock()
    app = create_app(service=owner, flux_service=flux, sdxl_service=sdxl)
    events = [event for event in app.fns.values() if event.fn]

    def event(name, input_id):
        return next(e for e in events if e.fn.__name__ == name and
                    any(getattr(c, "elem_id", None) == input_id for c in e.inputs))

    source = Image.new("RGB", (600, 401), "blue")
    flux_size = event("adapt_output", "flux-operation").fn
    fitted = flux_size("Edit image", source, 512, 512, True, True, True)
    assert fitted[0]["value"] == 608 and fitted[1]["value"] == 416
    assert fitted[0]["interactive"] is False
    independent = flux_size("Edit image", source, 601, 401, True, True, False)
    assert independent[0]["value"] == 608 and independent[0]["interactive"] is True
    assert "Independent" in independent[2]
    generation = flux_size("Generate", source, 1501, 1001, True, True, True)
    assert generation[0]["value"] == 1024 and generation[1]["value"] == 688

    sdxl_size = event("reference_changed", "sdxl-mode").fn
    fitted = sdxl_size("img2img", source, None, -10, True, True)
    assert fitted[0].size == (600, 408) and fitted[2]["interactive"] is False
    fitted = sdxl_size("generate", None, 1501, 1001, True, True)
    assert fitted[2]["value"] == 1024 and fitted[3]["value"] == 688
    assert fitted[2]["interactive"] is True

    # Scheme 1 previews normalize geometry without writing stale values back
    # over a later edit to the other dimension.
    enlarged = sdxl_size("img2img", source, 1009, 673, True, True, True)
    assert enlarged[0].size == (1016,680)
    assert "value" not in enlarged[2] and "value" not in enlarged[3]
    assert enlarged[2]["interactive"] and enlarged[3]["interactive"]
    assert "1009 × 673 → 1016 × 680" in enlarged[4]

    # Execution must repeat preparation even if Run overtakes a blur callback.
    flux.run.side_effect = RuntimeError("stop after capturing request")
    flux_execute = event("execute", "flux-operation").fn
    failed = flux_execute("Edit image", "blue cup", None, None, 42, source, True, True, True)
    assert (flux.run.call_args.args[0].width, flux.run.call_args.args[0].height) == (608, 416)
    assert all(value == gr.skip() for i, value in enumerate(failed) if i != 1)
    sdxl.run.side_effect = RuntimeError("stop after capturing request")
    event("execute", "sdxl-mode").fn("generate", "apple", "", 601, 401, 3, 5, .65, 42, None, True, True)
    assert (sdxl.run.call_args.args[0].width, sdxl.run.call_args.args[0].height) == (608, 408)
    event("execute", "sdxl-mode").fn("img2img", "cup", "",1009,673,3,5,.65,42,source,True,True,True)
    assert sdxl.run.call_args.args[0].resize_to_output
    assert (sdxl.run.call_args.args[0].width, sdxl.run.call_args.args[0].height) == (1016,680)
    for task in ("edit", "extend", "diagnostics"):
        component = next(c for c in app.blocks.values() if getattr(c, "elem_id", None) == f"workspace-{task}-output-width")
        assert component.interactive is False
