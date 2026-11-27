# Workspace verification, November 27, 2026

This bundle contains the actual reports and PNGs from the final serial SDXL and
FLUX worker/bridge checks before committing the pending workspace. It contains
no model weights. Files were copied byte-for-byte from their local run directories;
[SHA256.json](SHA256.json) binds the copied reports and images. The machine and
execution paths in reports describe their original runtime.

The complete regression command was:

```powershell
.\.venv\Scripts\python.exe -B -m pytest -q --run-demo --run-gpu --run-integration --tb=short
```

Observed result: **409 passed, zero skipped, 33 warnings, 171.52 seconds**. Nine
warnings are the pinned Transformers tokenizer-default FutureWarning; 24 are
Gradio's deprecated Starlette HTTP-422 constant. No warnings were suppressed.
The SD environment's `pip check` and the isolated FLUX environment's `uv pip check`
passed. The FLUX restoration left the recorded SD package versions unchanged.

| Case | Output / report | Execution |
| --- | --- | --- |
| SDXL generation | [PNG](sdxl_generate/output.png), [JSON](sdxl_generate/report.json) | 1024×1024, 20 custom DDIM updates, CFG 5, seed 42; 20 U-Net forwards / 40 batch elements |
| SDXL Img2Img | [PNG](sdxl_img2img/output.png), [JSON](sdxl_img2img/report.json) | 600×400, strength 0.65, 13 custom DDIM updates, CFG 5, seed 42; 13 forwards / 26 batch elements |
| FLUX generation | [PNG](flux_generate/output.png), [JSON](flux_generate/report.json) | 512×512, protected INT8 export, four steps, guidance 1, seed 42 |
| FLUX instruction edit | [PNG](flux_edit_image/output.png), [JSON](flux_edit_image/report.json) | 512×512 output, explicit reference fitting, protected INT8 export, four steps, guidance 1, seed 42 |

SDXL ran through the existing SD runtime with the FP32 VAE and sequential component
placement. The generated PNG's SHA-256 matches the preserved November 21 native
generation exactly in this tested runtime. The fresh Img2Img request is recorded
independently; it is not asserted to reproduce a different historical prompt.
The shared lock was released after each job and output dimensions, hashes and
work counts were checked. Nineteen historical SDXL artifacts also passed their
stored hash manifest without changes to the earlier experimental records.

FLUX used project-local `.venv-flux` with Python 3.12.11, Torch 2.11.0+cu128,
Diffusers 0.40.0, Transformers 5.15.0, bitsandbytes 0.50.1 and Accelerate 1.14.0.
Both runs reloaded 100 INT8 Transformer and 252 INT8 text-encoder layers from the
existing protected export. No weights were downloaded or re-exported. The new
release runtime is distinct from the historical unidentified Diffusers dev build.

[checks.json](checks.json) records the verification scope and run associations.
Raw supervised worker logs and ZIPs remain under the local ignored
`outputs/workspace-verification-20261127/` and
`outputs/flux-runtime-repair-20261127/` directories. No existing user/main-thread
server was restarted or terminated during these checks.

These are technical compatibility checks, not twelve-case semantic acceptance.
No human rating table was edited. The earlier SDXL failed blue-cup outcome remains
recorded, and native SDXL browser download completion remains unconfirmed.
This audit did not rerun browser interaction; the separately preserved November 21
browser observations must not be relabelled as a new browser pass.
