# SDXL Scheme 1 verification

Date: November 27, 2026 (America/Los_Angeles).

Scheme 1 explicitly resizes RGB pixels before VAE encoding and custom DDIM
Img2Img. It defaults off. The inspected worker, saved prepared pixels, actual
encoded latent dimensions and U-Net size IDs establish the implemented route;
the feature does not interpolate latents or enlarge a finished output image.

## Final lossless-input checks

The original coffee reference is 600x400. Both final runs use exactly its RGB
pixels, CFG 5, seed 42, strength 0.65, 30 selected schedule levels and 19 reverse
updates. Each executed 19 U-Net forwards / 38 CFG batch elements. Inputs, prepared
pixels, PNG hashes, reports and ZIP contents were checked independently.

| Run | Source / prepared / output | Encoded latent BCHW | Load / compute seconds | Peak allocated CUDA bytes |
| --- | --- | --- | --- | --- |
| `09ed533acbba4809910ecd5b2236ec7d` | 600x400 / 600x400 / 600x400 | 1,4,50,75 | 2.65 / 6.64 | 5,367,461,888 |
| `a11dc3eb33cd4c5d8450a737ea8ee73d` | 600x400 / 1008x672 / 1008x672 | 1,4,84,126 | 2.82 / 10.11 | 5,483,219,456 |

The baseline used the final local HTTP service. The enlarged run was submitted
through the corrected browser UI. Its prepared reference matches a direct Lanczos
resize to 1008x672 exactly, without cropping, stretching or padding. The uploaded
600x400 original remains separately retained. Size IDs were
`[672,1008,0,0,672,1008]`; `latent_resampling=false`.

The browser confirmed the default-off checkbox, editable dimensions while the
override is on, the disabled shrink-only checkbox, accurate preview dimensions,
live denoising progress, the rendered 1008x672 output and literal executed settings.
Switching the option off restored 600x400 read-only fields and default reference
preparation, preserving the completed large output and its saved settings.
The 1024x1024 preview also showed aspect-preserving 1024x683 content and 341 pixels
of bottom edge padding; that geometry was not sent through a real model here.

## Failures found and retained

The first browser pass exposed a blur race: an older width callback could overwrite
a newly typed height. The explicit mode now updates preview/effective-size text
without writing old values back to the request fields. Execution independently
normalizes the current raw pair. The regression test and rapid browser edits both
confirmed that 1008x672 remains intact.

An initial artifact audit incorrectly assumed that the UI's built-in example had
the same RGB pixels as the original PNG. The assertion failed: the old default
Gradio WebP round-trip altered reference pixels. All three initial runs had the
same actual worker-input hash, so that comparison remains valid within its family.
Their images/reports are retained under `initial-webp-ui/`; two identical enlarged
requests produced the same PNG hash in that runtime. This is an observed inference
repeat, not a claim about repeatable calibration optimization.

The SDXL input and result components were then explicitly changed to PNG. The two
final records under `final-png-ui/` use the unchanged original RGB reference. Do
not compare PNG hashes or image metrics across these different input families as
though only output geometry changed.

## Tests and limits

The full offline plus opt-in local HTTP suite passed **429 tests, 24 skipped**
in 52.60 seconds after the race fix. After the final PNG-only component adjustment,
the SDXL/output-sizing/UI/HTTP suite passed **50 tests** in 10.98 seconds, with five
existing Gradio/Starlette deprecation warnings. The PNG component format is
asserted by that final test. All GPU checks here were explicit cached-weight jobs;
the pytest integration/GPU flags were not enabled for the full offline/HTTP run.

The larger output has different detail and structures, including an altered spoon
and handle. It still has stylized rendering. This single development example is
not evidence that Scheme 1 universally removes painterly style, performs faithful
super-resolution, or passes the twelve-case semantic gate. PSNR/SSIM are measured
against each run's own prepared canvas; different-resolution values are not a
controlled quality ranking. No new human acceptance scores were created.

See [comparison](comparison.jpg), [final browser result](final-png-result.jpg),
[browser checklist](browser-observations.json), [run data](runs.json),
[metrics](metrics.csv), and [artifact hashes](manifest.json). Native browser
download completion was not newly established; archive integrity is verified
separately. SD1.5/FLUX real inference and SD1.5 painting were not rerun.

Publication keeps the native browser-frame capture locally under ignored
`outputs/sdxl-scheme1-20261127/private-native-captures/`; its unrelated browser
chrome is excluded from Git. Published screenshots show the application in the
in-app browser. Original model inputs, outputs and all five run records remain
in this portable evidence bundle.
