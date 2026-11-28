"""Offline geometry and pixel contracts for explicit canvas fitting."""
import numpy as np
from PIL import Image
import pytest

from diffusion_editor.utils.image_resize import CanvasFit
from diffusion_editor.demo.image_fit import ImageFit


@pytest.mark.parametrize("source,target,content", [((600, 400), (1024, 1024), (1024, 683)),
    ((400, 600), (1024, 1024), (683, 1024)), ((600, 400), (600, 400), (600, 400)),
    ((2000, 1000), (512, 512), (512, 256)), ((1, 10000), (64, 64), (1, 64))])
def test_aspect_fit_rounding_and_bounds(source, target, content):
    fit = CanvasFit.plan(source, target, enabled=True)
    assert fit.content_size == content and fit.canvas_size == target
    assert fit.to_dict()["crop"] is None


def test_preserves_pixels_and_pads_from_corresponding_edges():
    pixels = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    original = Image.fromarray(pixels)
    fit = CanvasFit.plan(original.size, (4, 4), enabled=True)
    prepared = np.asarray(fit.image(original))
    np.testing.assert_array_equal(prepared[:2], pixels)
    np.testing.assert_array_equal(prepared[2:], np.repeat(pixels[-1:], 2, axis=0))
    assert original.tobytes() == pixels.tobytes()
    unchanged = CanvasFit.plan(original.size, original.size, enabled=False).image(original)
    assert unchanged is not original and unchanged.tobytes() == original.tobytes()
    with pytest.raises(ValueError, match="matching output dimensions"):
        CanvasFit.plan(original.size, (8, 8), enabled=False)


@pytest.mark.parametrize("size", [(600, 400), (601, 399), (2000, 1000), (1000, 2000), (1, 10000)])
def test_reference_fitting_matches_sd15_without_upscaling(size):
    fit = CanvasFit.reference(size)
    baseline = ImageFit.plan(size)
    assert fit.content_size == baseline.content_size
    assert fit.canvas_size == tuple(max(64, n) for n in baseline.canvas_size)
    assert all(content <= original for content, original in zip(fit.content_size, size))
    assert all(64 <= n <= 1024 and n % 8 == 0 for n in fit.canvas_size)


def test_reference_padding_keeps_all_input_pixels():
    source = Image.fromarray(np.arange(65 * 67 * 3, dtype=np.uint8).reshape(65, 67, 3))
    fit = CanvasFit.reference(source.size)
    prepared = fit.image(source)
    assert prepared.size == (72, 72)
    assert prepared.crop((0, 0, *source.size)).tobytes() == source.tobytes()
    assert prepared.getpixel((71, 71)) == source.getpixel((66, 64))
