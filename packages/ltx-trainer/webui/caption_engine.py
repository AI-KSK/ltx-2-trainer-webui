from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .caption_presets import get_preset
from .command_runner import RunningCommand
from .gpu_guard import GpuGuard
from .state import PYTHON, TRAINER_DIR


def caption_command(
    input_path: Path,
    output_path: Path,
    *,
    backend: str,
    preset_id: str,
    vllm_url: str = "http://127.0.0.1:8001/v1",
    num_workers: int = 3,
    override: bool = False,
) -> list[str]:
    argv = [
        str(PYTHON),
        "scripts/caption_videos.py",
        str(input_path),
        "--output",
        str(output_path),
        "--instruction",
        get_preset(preset_id),
    ]
    if backend == "gemini_flash":
        argv += ["--captioner-type", "gemini_flash", "--num-workers", str(min(max(num_workers, 1), 5))]
    elif backend in ("qwen_omni_remote_vllm", "qwen_omni_local"):
        argv += ["--captioner-type", "qwen_omni", "--vllm-url", vllm_url]
    if override:
        argv.append("--override")
    return argv


def serve_captioner_command(*, host: str = "127.0.0.1", port: int = 8001, quantization: str = "fp8", hf_home: str | None = None, print_cmd: bool = False) -> list[str]:
    argv = [str(PYTHON), "scripts/serve_captioner.py", "--host", host, "--port", str(port), "--quantization", quantization]
    if hf_home:
        argv += ["--hf-home", hf_home]
    if print_cmd:
        argv.append("--print-cmd")
    return argv


def test_vllm(base_url: str) -> dict:
    p = subprocess.run(["curl", "-sS", "-m", "8", f"{base_url.rstrip('/')}/models"], text=True, capture_output=True)
    return {"ok": p.returncode == 0, "stdout": p.stdout[-1000:], "stderr": p.stderr[-1000:]}


def gemini_available() -> bool:
    return bool(os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY"))


class CaptionerService:
    def __init__(self, gpu_guard: GpuGuard | None = None) -> None:
        self.command: RunningCommand | None = None
        self.gpu_guard = gpu_guard
        self.owner = "captioner"

    def running(self) -> bool:
        return self.command is not None and self.command.process is not None and self.command.process.poll() is None

    def start(self, log_path: Path, **kwargs) -> None:
        if self.running():
            return
        if self.gpu_guard:
            acquired, msg = self.gpu_guard.acquire(self.owner)
            if not acquired:
                raise RuntimeError(msg)
        env = os.environ.copy()
        argv = serve_captioner_command(**kwargs)
        def done(_code: int) -> None:
            if self.gpu_guard:
                self.gpu_guard.release(self.owner)

        self.command = RunningCommand(argv, TRAINER_DIR, env, log_path, done)
        self.command.start()

    def stop(self) -> None:
        if self.command:
            self.command.stop()
        if self.gpu_guard:
            self.gpu_guard.release(self.owner)
