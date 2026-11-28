# FLUX Gradio reference backend

The **FLUX** task page uses the locally prepared distilled
`black-forest-labs/FLUX.2-klein-4B` checkpoint at revision
`e7b7dc27f91deacad38e78976d1f2b499d76a294`. The protected export has 100 INT8
Transformer linear layers and 252 INT8 Qwen3 linear layers. Sensitive conditioning
and projection groups, other unquantized floating-point layers and the VAE retain
BF16. Sampling uses four steps, guidance 1 and a local seeded generator. Original
Base weights and the rejected all-linear INT8 export remain available. See
[quantization evidence](flux-klein-int8.md).

## Launch and use

Keep the existing SD1.5 environment unchanged. FLUX requires a separate compatible
Python runtime. The project-local `.venv-flux` is selected automatically when
present, so all backends stay in the same Gradio interface:

```powershell
.\.venv\Scripts\python.exe -m diffusion_editor.demo.app --port 7860
```

Open `http://127.0.0.1:7860` and choose **FLUX**. Interpreter selection order is
explicit `--flux-python`, `DIFFUSION_EDITOR_FLUX_PYTHON`, project-local
`.venv-flux/Scripts/python.exe`, then the historical adjacent
`../FLUX/.venv/Scripts/python.exe`. Explicit settings are never silently replaced
if their paths are invalid. `--flux-config` selects the local FLUX JSON
configuration. No model is loaded on navigation. Models are offline-only and
must have been prepared before launching a job. The UI never exports/updates
checkpoints or installs dependencies.

### Restore an isolated runtime

The historical adjacent FLUX directory was absent during the November 27, 2026
environment check. Recreate only the FLUX environment; do not upgrade the SD
`.venv`. With `uv` and Python 3.12 installed, run from the project root:

```powershell
uv venv --python 3.12 .venv-flux
uv pip install --python .venv-flux/Scripts/python.exe --index-url https://download.pytorch.org/whl/cu128 torch==2.11.0+cu128
uv pip install --python .venv-flux/Scripts/python.exe -r configs/requirements-flux.txt
uv pip check --python .venv-flux/Scripts/python.exe
```

Only run the environment-creation command when `.venv-flux` is absent. The
[requirements](../configs/requirements-flux.txt) pin Torch 2.11.0+cu128,
Diffusers 0.40.0, Transformers 5.15.0, bitsandbytes 0.50.1 and Accelerate 1.14.0.
The earlier unidentified Diffusers 0.40.0.dev0 checkout is historical evidence;
the pinned release must be reverified against the protected export. This setup
downloads software packages, not model weights, and never re-exports a checkpoint.
The [tested Windows/Python 3.12/CUDA 12.8 constraints](../configs/constraints-flux-windows-py312-cu128.txt)
record all 50 installed packages; add `-c configs/constraints-flux-windows-py312-cu128.txt`
to the requirements-install command to reproduce their resolved versions.
After changing worker selection, restart the existing demo process yourself so
it reads the updated service code. No server is automatically stopped by setup.

The November 27 repair used the existing Python 3.12.11 installation. Dependency
consistency and imports of `Flux2KleinPipeline`, `Flux2Transformer2DModel` and
`Qwen3ForCausalLM` passed, with CUDA and BF16 available. The isolated runtime uses
the pinned 0.40.0 release, not the historical unidentified development checkout;
bitwise reproduction of the older images is not claimed.

Through the same `FluxDemoService` bridge used by Gradio, one 512x512 generation
and one 512x512 instruction-editing request completed with the existing protected
export, four steps and guidance 1. Both recorded 100/252 INT8 Transformer/text
layers and worker completion. The lock was released after both requests and the
SD `.venv` package versions matched the pre-repair snapshot. No model weights
were downloaded or re-exported. Artifacts and logs are retained under
`outputs/flux-runtime-repair-20261127/`, with `verification.json` associating the
two run reports. This is runtime/bridge verification, not semantic acceptance.

Focused worker-selection, lifecycle, workspace and HTTP regression checks passed
**55 tests**, with six existing Gradio/Starlette deprecation warnings. The real
checks above explicitly invoked the GPU worker; the synthetic HTTP tests alone
are not evidence of model compatibility. No running user/main-thread demo process
was restarted or terminated, and no acceptance ratings were changed.

- **Generate:** enter a prompt, select output dimensions and seed, then run.
- **Edit image:** upload a reference or load the coffee example, describe the
  change, review the reference-derived output dimensions and run. Disable
  **Match output to prepared reference** to choose independent dimensions.
  This is instruction editing of the
  whole image; exact unrelated-pixel preservation is not guaranteed.
- **Fit reference to model:** enabled by default in the UI; aspect-preserving shrink/right-bottom
  edge padding to multiples of 16, at most 1024 pixels per side. The preview and
  source/content/canvas dimensions are visible before inference. Disable it to
  require an already compatible reference. Direct `FluxRequest` construction
  retains `fit_reference=False` for compatibility; pass `True` to opt in. The 600x400 coffee
  source becomes 608x400, with no content resizing and eight right-edge pixels.
- Download the output PNG, UI JSON or ZIP. The ZIP retains the request, worker
  report/log, prepared reference and oriented RGB original when fitting changes
  geometry. Output matching defaults on for editing; independent sizing remains
  available. **Adapt output size to model** defaults on and fits manual sizes
  to multiples of 16 in [64,1024], shrinking oversized requests proportionally.
  Actual output dimensions are shown before inference and prepared again at Run.

Masks, DDIM strength, negative prompts, source reconstruction and canvas margins
remain on the existing SD pages. They are not presented as supported FLUX options.

## Runtime and state boundaries

All routes share the existing inference concurrency group and `DemoService`
lock. Before a FLUX job, the SD backend/editor/reconstructor cache is released
and its allocator cache cleared. The worker uses the separate FLUX runtime,
computes prompt embeddings with INT8 Qwen3, releases that model, then loads the
INT8 Transformer. Workers exit after each request; repeated requests include
startup/loading overhead. Subsequent SD tasks reload their own backend lazily.

Structured worker progress is displayed for startup, text encoding, Transformer
loading and each sampling step. A bounded supervisor terminates only its own
worker on timeout. Errors retain raw logs/failure records and the previous
completed image/downloads. Changes to inputs or controls mark prior results as
stale without relabelling their prompt, run ID, hash or settings.

## Verification

Focused offline and opt-in HTTP checks passed **52 tests**, with six existing
Gradio/Starlette HTTP-422 deprecation warnings. They validate input constraints,
unused-image handling, literal prompt transport, explicit fitting/original-pixel
retention, revision/protection checks, SD cache release/reload, mutual exclusion,
worker progress/timeout/failure handling, output integrity, downloadable archives,
FLUX routing and legacy route compatibility. Synthetic checks do not prove model
compatibility.

Real local browser verification uses a fresh headless Chrome profile and the
prepared local weights. Evidence is saved under `docs/results/flux-ui/` and full
run artifacts under `outputs/flux-ui-verification/flux/`. The browser checks
generation, coffee-image editing, rendered progress/output, literal fitting sizes,
actual downloads, stale labels, invalid-prompt retention, FLUX tab result
retention and the existing painted SD canvas before/after navigation. The test
does not modify acceptance tables or fabricate review ratings.

The final browser check also ran cached real SD1.5 generation before and after
the FLUX jobs. Both SD reports identify the pinned SD revision and the latter
reports `model_first_load=true`, confirming cache eviction and subsequent reload.
The browser recorded all five FLUX progress stages, no JavaScript page errors,
512x512 rendered outputs with opacity 1, working downloads and retained paint.
Generation/edit UI wall times in that run were 26.7/21.7 seconds respectively;
they include per-request startup and loading and are not benchmark comparisons.

To reproduce the optional browser checks, install Playwright into a separate
test-tool target and use an existing Chrome executable. No browser download is
required:

```powershell
.\.venv\Scripts\python.exe -m pip install --target .cache/flux-ui-tools playwright
.\.venv\Scripts\python.exe -B scripts/verify_flux_ui.py --run-demo --run-gpu --check-sd-switch
```

`--probe` replaces `--run-gpu` for a model-free UI inspection. The optional
`--check-sd-switch` check also runs tiny cached real SD generations before/after
FLUX to verify backend eviction/reload. HTTP checks require `--run-demo`; browser
GPU checks require `--run-gpu`. The automation blocks non-local page requests.

These are compatibility and UI checks at 512x512, not a general memory/performance
benchmark. Larger images/reference batches have not been validated here. In the
coffee regression, both cup and saucer become blue and framing differs at the
selected square output size. This is not an exact-preservation claim or a pass
of the twelve-case semantic acceptance protocol.
