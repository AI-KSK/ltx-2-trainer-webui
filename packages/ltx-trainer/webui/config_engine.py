from __future__ import annotations

import copy
import time
from pathlib import Path
from typing import Any

import yaml

from .config_validator import validate_config_dict
from .mode_registry import ModeSpec, load_template
from .validation_builder import build_validation_samples


TARGET_MODULE_PRESETS = {
    "video_only": ["attn1.to_k", "attn1.to_q", "attn1.to_v", "attn1.to_out.0", "attn2.to_k", "attn2.to_q", "attn2.to_v", "attn2.to_out.0"],
    "audio_only": ["audio_attn1.to_k", "audio_attn1.to_q", "audio_attn1.to_v", "audio_attn1.to_out.0", "audio_attn2.to_k", "audio_attn2.to_q", "audio_attn2.to_v", "audio_attn2.to_out.0"],
    "audio_video_cross_modal": ["to_k", "to_q", "to_v", "to_out.0"],
    "high_capacity_video": ["attn1.to_k", "attn1.to_q", "attn1.to_v", "attn1.to_out.0", "attn2.to_k", "attn2.to_q", "attn2.to_v", "attn2.to_out.0", "ff.net.0.proj", "ff.net.2"],
    "high_capacity_av": ["to_k", "to_q", "to_v", "to_out.0", "ff.net.0.proj", "ff.net.2", "audio_ff.net.0.proj", "audio_ff.net.2"],
    "none": [],
}


def _path(value: str | Path, root: Path) -> str:
    p = Path(value).expanduser()
    return str(p if p.is_absolute() else root / p)


def generate_config(trainer_dir: Path, root: Path, out_dir: Path, mode: ModeSpec, payload: dict[str, Any]) -> dict[str, Any]:
    config = copy.deepcopy(load_template(trainer_dir, mode))
    run_name = payload.get("run_name") or f"{mode.mode_id}-{time.strftime('%Y%m%d-%H%M%S')}"
    safe = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in run_name)
    config.setdefault("model", {})
    config.setdefault("data", {})
    config.setdefault("optimization", {})
    config.setdefault("acceleration", {})
    config.setdefault("lora", {})
    config.setdefault("validation", {})
    config.setdefault("checkpoints", {})
    model_path = payload.get("model_path") or root / "models" / "LTX-2.3" / "ltx-2.3-22b-dev.safetensors"
    text_encoder_path = payload.get("text_encoder_path") or root / "models" / "gemma-3-12b-it-qat-q4_0-unquantized"
    pre_root = payload.get("preprocessed_data_root") or root / "data" / "precomputed"
    config["model"]["model_path"] = _path(model_path, root)
    config["model"]["text_encoder_path"] = _path(text_encoder_path, root)
    config["model"]["training_mode"] = payload.get("training_mode") or ("full" if mode.mode_id == "full_finetune_t2v_experimental" else "lora")
    config["data"]["preprocessed_data_root"] = _path(pre_root, root)
    config["output_dir"] = _path(payload.get("output_dir") or root / "outputs" / safe, root)
    for key in ("steps", "batch_size", "gradient_accumulation_steps"):
        if payload.get(key) not in (None, ""):
            config["optimization"][key] = int(payload[key])
    for key in ("learning_rate", "max_grad_norm"):
        if payload.get(key) not in (None, ""):
            config["optimization"][key] = float(payload[key])
    for key in ("optimizer_type", "scheduler_type"):
        if payload.get(key):
            config["optimization"][key] = payload[key]
    for key in ("enable_gradient_checkpointing",):
        if key in payload:
            config["optimization"][key] = bool(payload[key])
    if mode.low_vram_defaults and payload.get("apply_low_vram", True):
        low = mode.low_vram_defaults
        config["optimization"]["batch_size"] = int(payload.get("batch_size") or low["batch_size"])
        config["optimization"]["gradient_accumulation_steps"] = int(payload.get("gradient_accumulation_steps") or low["gradient_accumulation_steps"])
        config["optimization"]["optimizer_type"] = payload.get("optimizer_type") or low["optimizer_type"]
        config["optimization"]["enable_gradient_checkpointing"] = True
        config["acceleration"]["quantization"] = payload.get("quantization") or low["quantization"]
        config["acceleration"]["mixed_precision_mode"] = payload.get("mixed_precision_mode") or low["mixed_precision_mode"]
        config["acceleration"]["load_text_encoder_in_8bit"] = True
        config["acceleration"]["offload_optimizer_during_validation"] = True
    else:
        if payload.get("quantization") != "":
            config["acceleration"]["quantization"] = payload.get("quantization")
        if payload.get("mixed_precision_mode"):
            config["acceleration"]["mixed_precision_mode"] = payload["mixed_precision_mode"]
        for key in ("load_text_encoder_in_8bit", "offload_optimizer_during_validation"):
            if key in payload:
                config["acceleration"][key] = bool(payload[key])
    if config["model"]["training_mode"] == "lora":
        if payload.get("rank"):
            config["lora"]["rank"] = int(payload["rank"])
        if payload.get("alpha"):
            config["lora"]["alpha"] = int(payload["alpha"])
        elif payload.get("rank"):
            config["lora"]["alpha"] = int(payload["rank"])
        if payload.get("dropout") not in (None, ""):
            config["lora"]["dropout"] = float(payload["dropout"])
        preset = payload.get("target_modules_preset") or mode.lora_target_modules_preset
        if preset == "custom" and payload.get("target_modules"):
            config["lora"]["target_modules"] = [x.strip() for x in str(payload["target_modules"]).splitlines() if x.strip()]
        elif preset in TARGET_MODULE_PRESETS and TARGET_MODULE_PRESETS[preset]:
            config["lora"]["target_modules"] = TARGET_MODULE_PRESETS[preset]
    if payload.get("video_width") and payload.get("video_height") and payload.get("video_frames"):
        config["validation"]["video_dims"] = [int(payload["video_width"]), int(payload["video_height"]), int(payload["video_frames"])]
    for key in ("frame_rate", "guidance_scale", "stg_scale"):
        if payload.get(key) not in (None, ""):
            config["validation"][key] = float(payload[key])
    for key in ("inference_steps", "interval", "seed"):
        if payload.get(key) not in (None, ""):
            config["validation"][key] = int(payload[key])
    for key in ("generate_audio", "generate_video", "skip_initial_validation"):
        if key in payload:
            config["validation"][key] = bool(payload[key])
    if payload.get("negative_prompt"):
        config["validation"]["negative_prompt"] = payload["negative_prompt"]
    config["validation"]["samples"] = build_validation_samples(mode, payload)
    if mode.mode_id == "full_finetune_t2v_experimental":
        config["model"]["training_mode"] = "full"
        config.pop("lora", None)
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"{safe}.yaml"
    with path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)
    return {"path": str(path), "run_name": safe, "config": config, "validation": validate_config_dict(config)}

