"""Offline SDXL conditioning, shared solver contracts and worker isolation."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import zipfile

from PIL import Image
import pytest
import torch
from torch import nn

from diffusion_editor.config import ProjectConfig, load_config
from diffusion_editor.demo.sdxl_service import SDXLDemoService, run_worker
from diffusion_editor.demo.service import DemoService
from diffusion_editor.models.sdxl_backend import MODEL_ID, REVISION, SDXLBackend
from diffusion_editor.models.sdxl_conditioning import SDXLNoisePredictor, SDXLTextEncoder
from diffusion_editor.pipelines.sdxl import SDXLForwardEditingPipeline, SDXLGenerationPipeline
from diffusion_editor.sdxl_config import SDXLRequest
from diffusion_editor.sdxl_inputs import resolve_sdxl_input
from test_reconstruction import FakeScheduler, FakeTokenizer, FakeVAE


class Text(nn.Module):
    def __init__(self, width, projected=False):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.config = SimpleNamespace(hidden_size=width, projection_dim=width)
        self.projected = projected

    def forward(self, ids, output_hidden_states):
        assert output_hidden_states
        hidden = ids.float().unsqueeze(-1).expand(-1, -1, self.config.hidden_size)
        return SimpleNamespace(hidden_states=(hidden - 1, hidden, hidden + 100),
                               text_embeds=hidden[:, 0] + 10 if self.projected else None)


class UNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = nn.Parameter(torch.zeros(()))
        self.calls = []

    def forward(self, z, t, encoder_hidden_states, added_cond_kwargs):
        self.calls.append((z.clone(), encoder_hidden_states.clone(), {k: v.clone() for k, v in added_cond_kwargs.items()}))
        assert added_cond_kwargs["text_embeds"].shape == (z.shape[0], 3)
        assert added_cond_kwargs["time_ids"].shape == (z.shape[0], 6)
        assert encoder_hidden_states.shape == (z.shape[0], 4, 5)
        return SimpleNamespace(sample=torch.zeros_like(z) + encoder_hidden_states[:, 0, 0, None, None, None] * .1)


def backend():
    scheduler = FakeScheduler()
    scheduler.init_noise_sigma = 1.0
    return SDXLBackend(FakeVAE(), (FakeTokenizer(), FakeTokenizer()), (Text(2), Text(3, True)),
                       UNet(), scheduler, "cpu", torch.float32, ProjectConfig(model_id=MODEL_ID, revision=REVISION))


def test_dual_penultimate_projection_zeros_and_batch_order():
    text = SDXLTextEncoder(backend())
    result = text.encode_prompt_pair(["red", "blue"])
    assert result.shape == (4, 4, 5) and text.pooled.shape == (4, 3)
    assert torch.equal(result[:2], torch.zeros_like(result[:2]))
    assert torch.equal(text.pooled[:2], torch.zeros_like(text.pooled[:2]))
    assert (result[2:] == 1).all() and (text.pooled[2:] == 11).all()
    result = text.encode_prompt_pair(["red", "blue"], ["", "negative"])
    assert (result[0] == 0).all() and (result[1:] == 1).all()
    assert (text.pooled[0] == 10).all() and (text.pooled[1:] == 11).all()
    with pytest.raises(ValueError, match="batch"):
        text.encode_prompt_pair(["one", "two"], ["negative"])


@pytest.mark.parametrize("guidance", [0, 1, 5])
def test_generation_reuses_custom_math_and_size_ids(guidance):
    model = backend()
    state = torch.random.get_rng_state().clone()
    pipeline = SDXLGenerationPipeline(model)
    result = pipeline.generate("apple", width=24, height=16, num_steps=3,
                                                   guidance_scale=guidance, seed=17)
    assert torch.equal(state, torch.random.get_rng_state())
    alpha = model.scheduler.alphas_cumprod[6]
    expected = (result.initial_latent - (1-alpha).sqrt() * .1 * guidance) / alpha.sqrt()
    torch.testing.assert_close(result.sampling.final_latent, expected, atol=1e-6, rtol=1e-6)
    assert result.image.shape == (1, 3, 16, 24) and result.sampling.timesteps == (6, 2, 0, -1)
    assert len(model.unet.calls) == 3
    assert pipeline.predict_noise.calls == 3
    assert pipeline.predict_noise.batch_elements == 3 * (1 if guidance == 1 else 2)
    for z, hidden, added in model.unet.calls:
        assert z.shape[0] == (1 if guidance == 1 else 2)
        assert added["time_ids"].tolist() == [[16, 24, 0, 0, 16, 24]] * z.shape[0]


def test_forward_strength_clean_and_matching_level_masks():
    model = backend()
    pipeline = SDXLForwardEditingPipeline(model)
    image = torch.linspace(0, 1, 3*16*24).reshape(1, 3, 16, 24)
    zero = pipeline.img2img(image, "apple", strength=0, num_steps=3)
    assert zero.sampling.timesteps == (-1,) and not model.unet.calls
    mask = torch.zeros(16, 24)
    masked = pipeline.inpaint(image, mask, "apple", strength=1, num_steps=3, return_trajectory=True)
    clean = pipeline.vae.encode_image(image)
    torch.testing.assert_close(masked.sampling.final_latent, clean, atol=0, rtol=0)
    torch.testing.assert_close(masked.edited_image, image, atol=0, rtol=0)
    assert masked.sampling.trajectory[-1].dtype == torch.float32


@pytest.mark.parametrize("key,value", [("mode", "inpaint"), ("width", 65), ("height", True),
    ("steps", 0), ("guidance", float("nan")), ("strength", 1.1), ("seed", -1), ("prompt", ""),
    ("resize_input", "true"), ("resize_to_output", "true")])
def test_request_validation(key, value):
    with pytest.raises(ValueError):
        SDXLRequest(**{key: value})


def test_noise_predictor_rejects_stale_batch():
    model = backend()
    text = SDXLTextEncoder(model)
    predictor = SDXLNoisePredictor(model, text, 2)
    with pytest.raises(ValueError, match="batches"):
        predictor(torch.zeros(1,3,8,12), 6, torch.zeros(1,4,5))


@pytest.fixture
def service(tmp_path):
    owner = DemoService(ProjectConfig(device="cpu"), tmp_path)
    owner._backend = owner._editor = owner._reconstructor = object()
    def worker(command, log, notify, timeout):
        assert owner._lock.locked() and owner._backend is owner._editor is owner._reconstructor is None
        assert "--allow-download" not in command and "--run-gpu" in command
        folder = Path(command[command.index("--output-dir") + 1])
        request = json.loads(Path(command[command.index("--request") + 1]).read_text())
        Image.new("RGB", (request["width"], request["height"]), "red").save(folder / "output.png")
        report = {"config": {"revision": REVISION}, "method": "custom_ddim_eta0_cfg", "request": request,
                  "output_png_sha256": hashlib.sha256((folder / "output.png").read_bytes()).hexdigest()}
        if request["mode"] == "img2img":
            report["input_png_sha256"] = hashlib.sha256((folder / "input.png").read_bytes()).hexdigest()
            with Image.open(folder / "input.png") as original:
                _, fit = resolve_sdxl_input(SDXLRequest(**request), original.size)
                fit.image(original.convert("RGB")).save(folder / "prepared_input.png")
            report["prepared_input_png_sha256"] = hashlib.sha256((folder / "prepared_input.png").read_bytes()).hexdigest()
            report["input_preprocessing"] = fit.to_dict()
        (folder / "report.json").write_text(json.dumps(report))
        log.write_text("synthetic worker\n")
    return SDXLDemoService(owner, worker_runner=worker)


def test_lazy_worker_lock_reports_and_failure_releases(service):
    request = SDXLRequest(width=64, height=64, steps=3)
    result = service.run(request)
    assert result.image.size == (64,64) and result.report["request"] == asdict(request)
    assert not service.owner._lock.locked()
    with zipfile.ZipFile(result.archive_file) as bundle:
        assert {"output.png", "report.json", "request.json", "worker.log"} <= set(bundle.namelist())
    service.worker_runner = Mock(side_effect=RuntimeError("synthetic failure"))
    with pytest.raises(RuntimeError, match="synthetic failure"):
        service.run(request)
    assert not service.owner._lock.locked() and list(service.owner.output_dir.rglob("failure.json"))
    assert Path(result.result_file).is_file()


def test_img2img_rejects_silent_resize(service):
    with pytest.raises(ValueError, match="matching output dimensions"):
        service.run(SDXLRequest(mode="img2img", width=64,height=64), Image.new("RGB", (128,64)))


def test_img2img_worker_input_association(service):
    result = service.run(SDXLRequest(mode="img2img", width=64,height=64), Image.new("RGB", (64,64), "blue"))
    assert result.report["input_png_sha256"] == hashlib.sha256((Path(result.result_file).parent / "input.png").read_bytes()).hexdigest()


def test_img2img_explicit_resize_preserves_original_and_rejects_stale_preparation(service):
    request = SDXLRequest(mode="img2img", width=64, height=80, resize_input=True)
    source = Image.new("RGB", (600, 400), "blue")
    result = service.run(request, source)
    assert result.report["input_preprocessing"]["content_size"] == [600, 400]
    assert result.image.size == (600, 400)
    assert result.report["request"]["width"] == 600 and result.report["request"]["height"] == 400
    with zipfile.ZipFile(result.archive_file) as bundle:
        assert {"input.png", "prepared_input.png"} <= set(bundle.namelist())
    with Image.open(Path(result.result_file).parent / "input.png") as original:
        assert original.size == source.size and original.tobytes() == source.tobytes()
    worker = service.worker_runner

    def corrupt(command, log, notify, timeout):
        worker(command, log, notify, timeout)
        folder = Path(command[command.index("--output-dir") + 1])
        report = json.loads((folder / "report.json").read_text())
        report["input_preprocessing"]["content_size"] = [64, 80]
        (folder / "report.json").write_text(json.dumps(report))

    service.worker_runner = corrupt
    with pytest.raises(RuntimeError, match="preprocessing"):
        service.run(request, source)
    assert not service.owner._lock.locked() and Path(result.result_file).is_file()


@pytest.mark.parametrize("to_output,target,content,canvas", [
    (False, (64, 80), [119, 79], [120, 80]),
    (True, (240, 160), [240, 159], [240, 160])])
def test_worker_resizes_before_custom_sampling_and_records_actual_canvas(tmp_path, monkeypatch, to_output, target, content, canvas):
    import importlib.util
    import sys

    spec = importlib.util.spec_from_file_location("sdxl_resize_worker", "scripts/run_sdxl.py")
    worker = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(worker)
    model = backend()
    model.vae.encode = Mock(wraps=model.vae.encode)
    monkeypatch.setattr(SDXLBackend, "load", lambda config: model)
    for name in ("reset_peak_memory_stats", "synchronize"):
        monkeypatch.setattr(torch.cuda, name, lambda: None)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 0)
    monkeypatch.setattr("diffusion_editor.utils.environment.inspect_environment", lambda: {"test": "synthetic CPU backend"})
    source = Image.new("RGB", (119, 79), "blue")
    source.save(tmp_path / "upload.png")
    request = SDXLRequest(mode="img2img", width=target[0], height=target[1], steps=3,
                          resize_input=not to_output, resize_to_output=to_output)
    (tmp_path / "request.json").write_text(json.dumps(asdict(request)))
    folder = tmp_path / "run"
    monkeypatch.setattr(sys, "argv", ["run_sdxl.py", "--run-gpu", "--request", str(tmp_path / "request.json"),
                                     "--image", str(tmp_path / "upload.png"), "--output-dir", str(folder)])
    worker.main()
    report = json.loads((folder / "report.json").read_text())
    assert report["input_preprocessing"]["source_size"] == [119, 79]
    assert report["input_preprocessing"]["content_size"] == content
    assert report["input_preprocessing"]["canvas_size"] == canvas
    assert report["source_comparison"]["coordinate_space"] == "prepared_input_canvas"
    assert report["conditioning"]["time_ids"] == [canvas[1], canvas[0], 0, 0, canvas[1], canvas[0]]
    assert model.vae.encode.call_count == 1
    assert list(model.vae.encode.call_args.args[0].shape) == [1, 3, canvas[1], canvas[0]]
    assert report["input_encoding"]["encoded_latent_shape"] == [1, 3, canvas[1]//2, canvas[0]//2]
    assert report["input_encoding"]["pixel_resize_before_encode"] is to_output
    assert report["input_encoding"]["latent_resampling"] is False
    for _, _, added in model.unet.calls:
        assert added["time_ids"].tolist() == [[canvas[1], canvas[0], 0, 0, canvas[1], canvas[0]]] * 2
    with Image.open(folder / "input.png") as original:
        assert original.tobytes() == source.tobytes() and original.size == source.size
    with Image.open(folder / "prepared_input.png") as prepared:
        assert prepared.size == tuple(canvas)
    assert report["prepared_input_png_sha256"] == hashlib.sha256((folder / "prepared_input.png").read_bytes()).hexdigest()


def test_scheme1_is_explicit_and_preserves_aspect_ratio():
    default, default_fit = resolve_sdxl_input(SDXLRequest(mode="img2img", resize_input=True), (600,400))
    assert (default.width, default.height) == (600,400) and not default.resize_to_output
    request = SDXLRequest(mode="img2img", width=1024, height=1024, resize_to_output=True)
    actual, fit = resolve_sdxl_input(request, (600,400))
    assert actual == request and fit.content_size == (1024,683) and fit.canvas_size == (1024,1024)
    assert fit.to_dict()["padding_bottom"] == 341
    assert fit.to_dict()["content_upscaled"] is True
    assert fit.to_dict()["stage"] == "before_vae_encode"
    assert fit.to_dict()["latent_resampling"] is False
    assert SDXLRequest(mode="generate", resize_to_output=True).resize_to_output is False


def test_scheme1_service_rejects_rehashed_wrong_prepared_pixels(service):
    request = SDXLRequest(mode="img2img", width=1008, height=672, resize_to_output=True)
    source = Image.new("RGB", (600,400), "blue")
    result = service.run(request, source)
    assert result.image.size == (1008,672)
    assert result.report["input_preprocessing"]["content_size"] == [1008,672]
    worker = service.worker_runner
    def corrupt(command, log, notify, timeout):
        worker(command, log, notify, timeout)
        folder = Path(command[command.index("--output-dir")+1])
        Image.new("RGB", (1008,672), "red").save(folder / "prepared_input.png")
        report = json.loads((folder / "report.json").read_text())
        report["prepared_input_png_sha256"] = hashlib.sha256((folder / "prepared_input.png").read_bytes()).hexdigest()
        (folder / "report.json").write_text(json.dumps(report))
    service.worker_runner = corrupt
    with pytest.raises(RuntimeError, match="requested transform"):
        service.run(request, source)
    assert not service.owner._lock.locked() and Path(result.result_file).is_file()


def test_offline_pinned_configuration():
    cfg = load_config("configs/sdxl-base.yaml")
    assert cfg.local_files_only and cfg.revision == REVISION and cfg.model_id == MODEL_ID


@pytest.mark.demo
def test_sdxl_ui_construction_and_http(service):
    import socket
    from gradio_client import Client, handle_file
    from diffusion_editor.demo.app import create_app
    with socket.socket() as sock:
        sock.bind(("127.0.0.1",0))
        port = sock.getsockname()[1]
    app = create_app(service=service.owner, sdxl_service=service)
    for label in ("SDXL input image", "SDXL result"):
        assert next(component for component in app.blocks.values() if getattr(component,"label",None)==label).format == "png"
    try:
        app.launch(server_name="127.0.0.1",server_port=port, share=False,prevent_thread_lock=True,
                   allowed_paths=[str(service.owner.output_dir)], quiet=True)
        client = Client(f"http://127.0.0.1:{port}", verbose=False)
        result = client.predict("generate", "apple", "",64,64,3,5,.65,42,None,api_name="/sdxl_run")
        assert result[5]["request"]["prompt"] == "apple" and Path(result[2]).is_file()
        failed = client.predict("generate", "", "",64,64,3,5,.65,42,None,api_name="/sdxl_run")
        assert failed[1].startswith("Failed:") and Path(result[2]).is_file()
        source = service.owner.output_dir / "resize-test.png"
        Image.new("RGB", (600, 400), "blue").save(source)
        edited = client.predict("img2img", "blue cup", "",64,80,3,5,.65,42,handle_file(source),True,api_name="/sdxl_run")
        assert edited[5]["input_preprocessing"]["content_size"] == [600, 400]
        assert edited[5]["request"]["width"] == 600 and edited[5]["request"]["height"] == 400
        rejected = client.predict("img2img", "blue cup", "",64,80,3,5,.65,42,handle_file(source),False,api_name="/sdxl_run")
        assert "enable automatic resize" in rejected[1] and Path(edited[2]).is_file()
        enlarged = client.predict("img2img", "blue cup", "",1008,672,3,5,.65,42,handle_file(source),
                                  True,True,True,api_name="/sdxl_run")
        assert enlarged[5]["request"]["resize_to_output"] is True
        assert enlarged[5]["input_preprocessing"]["source_size"] == [600,400]
        assert enlarged[5]["input_preprocessing"]["content_size"] == [1008,672]
        assert enlarged[5]["input_preprocessing"]["stage"] == "before_vae_encode"
    finally:
        app.close()
