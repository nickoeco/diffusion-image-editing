# Stable Diffusion XL integration

Date: November 21, 2026 (America/Los_Angeles).

The user requested SDXL and authorized downloading its components and real GPU
verification. This is a separate Base 1.0 backend, preserving the existing
SD 1.5 custom-inversion/forward-noising routes and labelled FLUX reference.

## Model and runtime

- Official repository: [stabilityai/stable-diffusion-xl-base-1.0](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0).
- Verified public, ungated revision: `462165984030d82259a11f4367a4eed129e94a7b`.
- License: CreativeML Open RAIL++-M (`openrail++` in the model metadata).
- Cache: `.cache/huggingface`; approximately 7.1 GB decimal for the selected
  FP16 U-Net/CLIP weights, original FP32 VAE and configuration/tokenizer files.
- No refiner and no new dependencies. Uses the project's existing Python,
  PyTorch 2.5.1, Diffusers 0.35.1 and Transformers 4.44.2 environment.
- Native resolution is 1024 pixels. Smaller grids are useful for technical smoke
  checks but do not establish native-resolution quality.

The local Hugging Face credential was expired. Public metadata and weights were
retrieved anonymously with `token=False`, without changing authentication state.
The UI is strictly offline. Prepare the cache before running; for a fresh machine,
explicitly authorize downloads and use `--allow-download` in the opt-in CLI.

## Mathematical and architectural contracts

`models/sdxl_backend.py` loads individual pretrained components. It does not load
a built-in SDXL pipeline. The official scheduler configuration declares Euler;
we preserve its training betas but obtain an integer leading grid from
`DDIMScheduler`, with the shared custom sampler's explicit clean boundary -1,
alpha=1, and eta=0 updates. This is deliberately a custom DDIM execution policy,
not a claim to reproduce official Euler-pipeline outputs.

`models/sdxl_conditioning.py` concatenates both CLIPs' penultimate hidden states
and takes `text_embeds` from the projection-equipped second CLIP. CFG batches are
unconditional first, conditional second. An entirely empty negative prompt batch
uses exact zero hidden and pooled states; explicit nonempty negative text is
encoded normally. The UI convention treats its empty text field as the official
checkpoint's zero-negative option. Guidance 1 uses conditional states only;
guidance 0 still executes the unconditional branch.

The U-Net receives `added_cond_kwargs` with projected pooled text and six IDs:
`[original_height, original_width, crop_y, crop_x, target_height, target_width]`.
The model receives the prepared input canvas, so crop is zero and its original
size IDs equal the target canvas dimensions. Uploaded dimensions and the explicit
preprocessing transform are recorded separately; they are not substituted into
these IDs after resizing. No cropping occurs.
The loader validates cross-attention and additional-projection dimensions.

`pipelines/sdxl.py` adapts the existing generation and forward-noising classes.
Sampling, manual CFG, local CPU-seeded FP32 noise, `floor(strength*N)` selection,
matching-level known-region blending and independent pixel compositing remain
the existing implementations. No source inversion or training is introduced.
Programmatic masked methods inherit those contracts; the initial UI exposes
only generation and Img2Img. This is a four-channel Base model, not a trained
nine-channel inpainting checkpoint.

The VAE stays FP32, uses posterior mode and its configured scaling factor, and
enables slicing/tiling. Neural weights use FP16 on CUDA; CPU upcasts the selected
FP16-rounded neural weights rather than claiming original FP32 weights. Text
encoders, U-Net and VAE execute in successive device-placement stages; inactive
components move to CPU and cached CUDA allocations are released at transitions.

`demo/sdxl_service.py` releases cached SD components under the shared inference
lock, launches a supervised offline worker in the existing SD Python runtime,
forwards progress and waits for process exit. It checks requested settings,
model revision, output size and PNG hash before publishing PNG/JSON/ZIP files.
Failures retain logs and request records; the UI retains prior completed outputs
and displays their executed settings. The SDXL worker and FLUX worker cannot
overlap through this application. Standalone CLI jobs must also be run serially
when sharing this GPU.

## Usage

Start the existing demo and select **SDXL**:

```powershell
.venv/Scripts/python.exe -m diffusion_editor.demo.app
```

Generation defaults to 1024x1024, 30 steps, guidance 5 and seed 42. The UI's
**Adapt output size to model** switch defaults on, shrinking oversized manual
requests proportionally and rounding sides up to multiples of 8 in [64,1024].
Disable it for strict manual validation; direct request objects remain strict.
In the UI,
Img2Img enables **Fit reference to model (shrink / pad)** by default, matching
the SD 1.5 reference-fitting policy. It uses Lanczos to shrink only when the
longest input side exceeds 1024 pixels, preserving aspect ratio. It then
replicates edge pixels into right/bottom padding to reach multiples of 8 and
at least 64 pixels per side. With this default policy, content is never upscaled,
stretched or cropped.
For example, 600x400 stays 600x400; 601x399 is padded to 608x400; 2000x1000
shrinks to 1024x512. A preview and exact sizes are displayed before running.
Output dimensions follow the prepared reference. Width/height fields are
read-only in this mode; they remain editable for generation and strict Img2Img.
These padded
pixels are part of the input and may affect the generated image; this is input
preparation, not a masked outpainting operation. Disable fitting to require exact
input/output dimensions manually. Output sizes remain multiples of 8 in [64,1024].
Strength 0 decodes the prepared clean VAE latent without
U-Net updates; it does not promise pixel-identical source reconstruction.

### Explicit resize before encoding (Scheme 1)

The default-off **Resize reference to output canvas (allow upscaling)** checkbox
adds an explicit Img2Img policy. Enable it, then set the output width and height
above. Those fields become editable even if ordinary reference fitting was on;
the shrink-only checkbox is disabled while this override is selected. Disabling
the new option restores the existing reference-fit behavior and read-only sizes.

The original oriented RGB image is resized with Lanczos to fit the selected
canvas while preserving aspect ratio. Right/bottom edges are replicated to fill
any remaining canvas area. There is no stretching or cropping. For example,
600x400 becomes exactly 1008x672 on that canvas; on a 1024x1024 canvas it becomes
1024x683 content plus 341 pixels of bottom padding. The preview and sizing text
show the original, content and final canvas sizes before inference. The UI's
ordinary output-size fitting/strict switch still normalizes or validates the
selected target, and preparation is repeated during execution.
In this mode width/height retain the typed request while the preview and sizing
text show the effective canvas. Asynchronous preview callbacks never write old
dimension values over a newer edit to the other field.

Only after pixel preparation does the FP32 VAE encode posterior-mode latents.
The existing local-noise forward process, custom DDIM/CFG and VAE decoding then
operate at that larger geometry. Latents are never interpolated. No model,
dependency, checkpoint, prompt or core diffusion equation changes are introduced.

Direct requests opt in with `resize_to_output=true`; it takes precedence over
`resize_input` and uses the explicit `width`/`height` rather than deriving them
from the source. Both switches default false for direct requests. Generate
normalizes both switches to false because it has no reference image.

```json
{
  "mode": "img2img",
  "prompt": "a photograph of a ceramic coffee cup on a wooden table",
  "width": 1008,
  "height": 672,
  "steps": 30,
  "guidance": 5,
  "strength": 0.65,
  "seed": 42,
  "resize_to_output": true
}
```

Save that JSON and pass it to `scripts/run_sdxl.py --run-gpu --request PATH
--image PATH --output-dir PATH`. Weight downloads remain disabled by default.
Archives retain `input.png`, `prepared_input.png`, `vae.png`, the result, request,
report and worker log. Input and result preview components explicitly use PNG to
avoid the former default WebP round-trip changing reference or display pixels.
Transform metadata labels `pixel_resize_before_encode` and records permission/
actual enlargement, original/content/canvas sizes, padding,
filter and hashes. `input_encoding` records the prepared VAE input size, actual
encoded latent shape, VAE factor and absence of latent resampling. Size/crop
conditioning uses the prepared canvas dimensions, consistently with the existing
SDXL contract. The service verifies prepared pixels as well as hashes/metadata.

This is an explicit processing choice, not a super-resolution model or a guarantee
against painterly output. It can invent details or change structures during
diffusion. Source metrics compare output against the prepared canvas; numbers
from different canvas resolutions are not directly comparable quality rankings.

The [Scheme 1 verification bundle](results/sdxl-scheme1-20261127/README.md)
retains actual 600x400 and 1008x672 Img2Img runs, prepared inputs, VAE baselines,
encoded shapes, JSON/CSV metrics, browser observations and original failure
evidence. The final PNG-input enlarged run encoded `[1,4,84,126]` directly from
1008x672 pixels, with no latent resampling. The implementation also corrects a
preview blur race and makes the SDXL image component transport explicitly PNG.

Create a JSON file containing the `SDXLRequest` fields and use the explicit CLI:

```powershell
.venv/Scripts/python.exe -B scripts/run_sdxl.py --run-gpu `
  --request outputs/sdxl-smoke/generation-request.json `
  --output-dir outputs/sdxl-smoke/generation
```

For Img2Img, set `mode` to `img2img` and supply `--image PATH`. Set
`"resize_input": true` in the request JSON to enable the same preprocessing;
the service and standalone CLI resolve width/height from the reference before
sampling, regardless of the request's initial width/height values. The executed
request and six SDXL conditioning IDs record these resolved dimensions.
Direct `SDXLRequest`/CLI construction defaults to strict matching for compatibility
with earlier requests. Validation and preparation occur before model loading.
The archive retains oriented RGB `input.png`, model-ready `prepared_input.png`,
both PNG hashes and `input_preprocessing` (source/content/canvas sizes, interpolation,
padding and anchor). The service checks the prepared pixels against the requested
transform. Source comparison metrics use the prepared canvas, including padding,
rather than the original upload. An unprepared cache fails offline by default.
The worker records prompts, seed, revision, dimensions, guidance, strength,
training IDs, reverse work, local noise hash, output hash, execution precision,
device placement, timings and software/device information. Source PSNR/SSIM are
diagnostic similarities, not semantic acceptance scores.

## Verification

Offline tests and real GPU/browser observations are recorded separately. Early
parallel verification exhausted Windows virtual-memory commit and produced
`WinError 1455` in a concurrent PyTorch import. Two early worker attempts exited
without a Python traceback or output. They are failed attempts, not successes.
Verification was changed to serial execution without changing system settings.

The full offline and opt-in HTTP regression run passed **381 tests, 24 skipped**
in 71.09 seconds before the final input-association test was added. The latest
focused offline SDXL run passed **18 tests, 1 skipped** in 1.90 seconds. GPU and
real-weight checks were executed through the explicit CLI and browser workers,
not enabled implicitly by pytest. Skipped integration checks remain unexecuted.

### Browser execution

On November 21 the ChatGPT in-app browser drove the real local Gradio service.
The earlier native-Chrome URL-identification interruption was not a successful
browser check; the new run used an available in-app browser connection.

| Operation | Size | Requested / reverse steps | U-Net calls / batch elements | Load / compute seconds | Peak allocated CUDA bytes |
| --- | --- | --- | --- | --- | --- |
| Generation | 1024x1024 | 20 / 20 | 20 / 40 | 3.77 / 15.42 | 5,593,541,120 |
| Img2Img | 600x400 | 20 / 13 | 13 / 26 | 4.27 / 9.99 | 5,367,458,816 |

Both requests used CFG 5 and seed 42; Img2Img used strength 0.65. See the
[retained generation report](results/sdxl/15d2b226d30348b19b06c5b97d117690/report.json),
[Img2Img report](results/sdxl/dad7842c768f43c6aceb13ecc45252bc/report.json) and
[metrics CSV](results/sdxl/metrics.csv). These are individual smoke timings, not a
controlled performance comparison with the earlier memory-pressure attempt.

Browser observations established visible sampling progress, result rendering,
the generation/Img2Img control transition, image removal and explicit file-chooser
upload. A mismatched size and an empty prompt produced actionable errors while
preserving prior output/report/download associations. Changing the seed to 43
kept the literal executed seed at 42 and displayed a stale-settings notice.
Navigating to FLUX and back preserved the SDXL output; no FLUX inference ran.

The three generation file URLs observed in the DOM returned valid PNG, JSON and
ZIP files when fetched over local HTTP. PNG hashes and archive contents matched
the run report. **Native browser download completion remains unconfirmed:** the
browser download helper timed out, and clicking the JSON link did not produce a
download-completion event within ten seconds. This is retained as a limitation,
not counted as a passed end-to-end download check. The captured console warning
and error are preserved without attributing an unverified cause.

The uploaded coffee image remained exactly 600x400 with unchanged RGB input
pixels. Its edited cup/saucer remained red/brown despite the blue target prompt,
so it failed that requested semantic outcome. Source similarity was PSNR
16.1731 dB and SSIM 0.39299; these values do not override the failed recoloring.

See the [complete browser checklist](results/sdxl/browser-observations.json),
[generation screenshot](results/sdxl/generation-result.jpg),
[Img2Img screenshot](results/sdxl/img2img-result.jpg) and
[artifact hashes](results/sdxl/manifest.json). No technical smoke advances the
frozen twelve-case semantic acceptance gate. Refiner, SDXL inversion/calibration,
instruction-following claims and SDXL masked/outpaint quality acceptance remain
outside this deliverable. SD1.5 painting was not rerun during this SDXL check.

## November 27 pre-push revalidation

The complete current workspace passed **409 tests**, with all HTTP, CUDA and
cached-weight integration opt-ins enabled (zero skipped, 33 existing dependency
warnings, 171.52 s). The 19 historical SDXL artifact hashes matched their manifest.
Fresh serial bridge checks completed 1024×1024 generation (20 reverse updates,
20 forwards/40 batch elements) and 600×400 Img2Img (13 reverse updates, 13/26).
The generation PNG hash matched the original native-resolution record exactly.
See the [consolidated verification bundle](results/workspace-verification-20261127/README.md)
for actual reports, PNGs, scope and limits. No new browser or semantic-acceptance
claim is made; the native download limitation above remains open.
