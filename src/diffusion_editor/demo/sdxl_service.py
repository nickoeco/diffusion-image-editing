"""Offline, per-request SDXL workers sharing the application's inference lock."""
from collections.abc import Callable
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any
from uuid import uuid4
import zipfile

from PIL import Image

from diffusion_editor.demo.inputs import normalize_image
from diffusion_editor.sdxl_config import SDXLRequest
from diffusion_editor.sdxl_inputs import resolve_sdxl_input

ROOT = Path(__file__).resolve().parents[3]


def run_worker(command: list[str], log: Path, notify: Callable, timeout: float) -> None:
    env = dict(os.environ, HF_HUB_OFFLINE="1", HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
               PYTHONDONTWRITEBYTECODE="1", PYTHONIOENCODING="utf-8")
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        started = time.monotonic()
        try:
            with log.open(encoding="utf-8", errors="replace") as reader:
                while True:
                    for line in reader:
                        if line.startswith("SDXL_PROGRESS "):
                            update = json.loads(line.removeprefix("SDXL_PROGRESS "))
                            notify(float(update["fraction"]), str(update["message"]))
                    if process.poll() is not None:
                        break
                    if time.monotonic() - started > timeout:
                        raise TimeoutError(f"SDXL exceeded {timeout:g} seconds.")
                    time.sleep(0.2)
            if process.returncode:
                raise RuntimeError(f"SDXL worker failed; see {log}.\n" + log.read_text(encoding="utf-8", errors="replace")[-1800:])
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)


@dataclass
class SDXLResult:
    image: Image.Image
    status: str
    report: dict[str, Any]
    result_file: str
    archive_file: str
    report_file: str


class SDXLDemoService:
    def __init__(self, owner: Any, *, config_path: str | Path | None = None,
                 worker_runner: Callable = run_worker, timeout: float = 900) -> None:
        self.owner = owner
        self.config_path = Path(config_path or ROOT / "configs/sdxl-base.yaml").resolve()
        self.worker_runner, self.timeout = worker_runner, timeout

    def run(self, request: SDXLRequest, image: Image.Image | None = None,
            progress: Callable | None = None) -> SDXLResult:
        from diffusion_editor.config import load_config
        config = load_config(self.config_path)
        if not config.local_files_only:
            raise ValueError("The SDXL demo requires offline cached weights.")
        source = normalize_image(image) if request.mode == "img2img" else None
        fit = None
        if source is not None:
            request, fit = resolve_sdxl_input(request, source.size)
        notify = progress or (lambda fraction, message: None)
        with self.owner.external_inference():
            directory = self.owner.output_dir / "sdxl" / uuid4().hex
            directory.mkdir(parents=True)
            request_path = directory / "request.json"
            request_path.write_text(json.dumps(asdict(request), indent=2) + "\n", encoding="utf-8")
            command = [sys.executable, "-B", "-u", str(ROOT / "scripts/run_sdxl.py"),
                       "--run-gpu", "--config", str(self.config_path), "--request", str(request_path),
                       "--output-dir", str(directory)]
            if source is not None:
                source.save(directory / "input.png")
                input_digest = hashlib.sha256((directory / "input.png").read_bytes()).hexdigest()
                command.extend(["--image", str(directory / "input.png")])
            try:
                notify(0.02, "Starting isolated SDXL worker; other models were released")
                self.worker_runner(command, directory / "worker.log", notify, self.timeout)
                report_path, output_path = directory / "report.json", directory / "output.png"
                report = json.loads(report_path.read_text(encoding="utf-8"))
                if report.get("config", {}).get("revision") != config.revision or report.get("method") != "custom_ddim_eta0_cfg":
                    raise RuntimeError("SDXL worker report has an unexpected model revision or method.")
                if report.get("request") != asdict(request):
                    raise RuntimeError("SDXL worker report does not match the requested settings.")
                if report.get("output_png_sha256") != hashlib.sha256(output_path.read_bytes()).hexdigest():
                    raise RuntimeError("SDXL output hash does not match its report.")
                if source is not None and (report.get("input_png_sha256") != input_digest
                        or hashlib.sha256((directory / "input.png").read_bytes()).hexdigest() != input_digest):
                    raise RuntimeError("SDXL input hash does not match its report.")
                if fit is not None and (request.resize_input or request.resize_to_output):
                    if report.get("input_preprocessing") != fit.to_dict():
                        raise RuntimeError("SDXL input preprocessing does not match the requested resize.")
                    prepared_path = directory / "prepared_input.png"
                    if report.get("prepared_input_png_sha256") != hashlib.sha256(prepared_path.read_bytes()).hexdigest():
                        raise RuntimeError("SDXL prepared input hash does not match its report.")
                    with Image.open(prepared_path) as prepared:
                        if prepared.size != fit.canvas_size or prepared.convert("RGB").tobytes() != fit.image(source).tobytes():
                            raise RuntimeError("SDXL prepared input does not match the requested transform.")
                with Image.open(output_path) as opened:
                    output = opened.convert("RGB")
                if output.size != (request.width, request.height):
                    raise RuntimeError("SDXL worker returned unexpected output dimensions.")
                archive = directory / "run.zip"
                with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as bundle:
                    for path in sorted(directory.iterdir()):
                        if path.is_file() and path != archive:
                            bundle.write(path, path.name)
                return SDXLResult(output, f"SDXL {request.mode} complete · {request.width} × {request.height} · custom DDIM", report,
                                  str(output_path), str(archive), str(report_path))
            except Exception as exc:
                (directory / "failure.json").write_text(json.dumps({"error": type(exc).__name__, "message": str(exc),
                    "request": asdict(request)}, indent=2) + "\n", encoding="utf-8")
                raise
