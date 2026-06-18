from __future__ import annotations

from typing import Any

from .mode_registry import ModeSpec


def build_validation_samples(mode: ModeSpec, payload: dict[str, Any]) -> list[dict[str, Any]]:
    prompt_text = payload.get("validation_prompt") or "A clean training validation sample with coherent motion and consistent lighting."
    prompts = [p.strip() for p in str(prompt_text).split("\n") if p.strip()] or [prompt_text]
    samples = []
    for prompt in prompts:
        conditions = []
        if "first_frame" in mode.validation_schema and payload.get("first_frame_path"):
            conditions.append({"type": "first_frame", "image_or_video": payload["first_frame_path"]})
        if "prefix" in mode.validation_schema:
            if payload.get("prefix_video"):
                conditions.append({"type": "prefix", "video": payload["prefix_video"], "num_frames": int(payload.get("prefix_frames") or 9)})
            elif payload.get("prefix_audio"):
                conditions.append({"type": "prefix", "audio": payload["prefix_audio"], "duration": float(payload.get("prefix_duration") or 2.0)})
        if "suffix" in mode.validation_schema:
            if payload.get("suffix_video"):
                conditions.append({"type": "suffix", "video": payload["suffix_video"], "num_frames": int(payload.get("suffix_frames") or 8)})
            elif payload.get("suffix_audio"):
                conditions.append({"type": "suffix", "audio": payload["suffix_audio"], "duration": float(payload.get("suffix_duration") or 2.0)})
        if "spatial_crop" in mode.validation_schema and payload.get("spatial_crop_video"):
            region = [int(x) for x in str(payload.get("spatial_region") or "0,0,288,576").replace(" ", "").split(",")]
            conditions.append({"type": "spatial_crop", "video": payload["spatial_crop_video"], "spatial_region": region})
        if "mask" in mode.validation_schema:
            mask = payload.get("video_mask_path") or payload.get("audio_mask_path")
            if mask and payload.get("mask_video"):
                conditions.append({"type": "mask", "video": payload["mask_video"], "mask": mask})
            elif mask and payload.get("mask_audio"):
                conditions.append({"type": "mask", "audio": payload["mask_audio"], "mask": mask})
        if "reference" in mode.validation_schema:
            if payload.get("reference_video"):
                conditions.append({"type": "reference", "video": payload["reference_video"], "downscale_factor": int(payload.get("reference_downscale_factor") or 1), "temporal_scale_factor": int(payload.get("reference_temporal_scale_factor") or 1), "include_in_output": bool(payload.get("include_reference_in_output"))})
            if payload.get("reference_audio"):
                conditions.append({"type": "reference", "audio": payload["reference_audio"], "downscale_factor": 1, "temporal_scale_factor": 1, "include_in_output": bool(payload.get("include_reference_in_output"))})
        if "audio_to_video" in mode.validation_schema and payload.get("validation_audio"):
            conditions.append({"type": "audio_to_video", "audio": payload["validation_audio"]})
        if "video_to_audio" in mode.validation_schema and payload.get("validation_video"):
            conditions.append({"type": "video_to_audio", "video": payload["validation_video"]})
        samples.append({"prompt": prompt, "conditions": conditions})
    return samples

