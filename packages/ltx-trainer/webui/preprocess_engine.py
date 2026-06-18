from __future__ import annotations

from pathlib import Path

from .state import PYTHON


def split_scenes_command(input_video: Path, output_dir: Path, detector: str = "content", threshold: str | None = None, filter_shorter_than: str | None = "5s", max_scenes: int | None = None) -> list[str]:
    argv = [str(PYTHON), "scripts/split_scenes.py", str(input_video), str(output_dir), "--detector", detector]
    if threshold:
        argv += ["--threshold", str(threshold)]
    if filter_shorter_than:
        argv += ["--filter-shorter-than", filter_shorter_than]
    if max_scenes:
        argv += ["--max-scenes", str(max_scenes)]
    return argv


def compute_reference_command(input_path: Path, dataset_path: Path, override: bool = False) -> list[str]:
    argv = [str(PYTHON), "scripts/compute_reference.py", str(input_path), "--output", str(dataset_path)]
    if override:
        argv.append("--override")
    return argv


def process_dataset_command(
    dataset_path: Path,
    *,
    resolution_buckets: str,
    model_path: Path,
    text_encoder_path: Path,
    output_dir: Path | None = None,
    lora_trigger: str | None = None,
    overwrite: bool = False,
    decode: bool = False,
    skip_audio: bool = False,
    audio_durations: str | None = None,
    reference_downscale_factor: int = 1,
    reference_temporal_scale_factor: int = 1,
    accelerate: bool = False,
    num_processes: int = 1,
) -> list[str]:
    base = [str(PYTHON), "scripts/process_dataset.py"]
    if accelerate and num_processes > 1:
        base = [str(PYTHON), "-m", "accelerate.commands.launch", "--num_processes", str(num_processes), "scripts/process_dataset.py"]
    argv = base + [
        str(dataset_path),
        "--resolution-buckets",
        resolution_buckets,
        "--model-path",
        str(model_path),
        "--text-encoder-path",
        str(text_encoder_path),
        "--reference-downscale-factor",
        str(reference_downscale_factor),
        "--reference-temporal-scale-factor",
        str(reference_temporal_scale_factor),
        "--load-text-encoder-in-8bit",
    ]
    if output_dir:
        argv += ["--output-dir", str(output_dir)]
    if lora_trigger:
        argv += ["--lora-trigger", lora_trigger]
    if overwrite:
        argv.append("--overwrite")
    if decode:
        argv.append("--decode")
    if skip_audio:
        argv.append("--skip-audio")
    if audio_durations:
        argv += ["--audio-durations", audio_durations]
    return argv


def decode_latents_command(latents_dir: Path, output_dir: Path, model_path: Path, with_audio: bool = False, vae_tiling: bool = True) -> list[str]:
    argv = [str(PYTHON), "scripts/decode_latents.py", str(latents_dir), "--output-dir", str(output_dir), "--model-path", str(model_path)]
    if with_audio:
        argv.append("--with-audio")
    if vae_tiling:
        argv.append("--vae-tiling")
    return argv

