from __future__ import annotations

from pathlib import Path
from typing import Any

from .mode_registry import ModeSpec


PATH_COLUMNS = {"video", "media_path", "audio", "reference_video", "reference_audio", "video_mask", "audio_mask"}


def validate_resolution_buckets(bucket_string: str) -> list[str]:
    errors: list[str] = []
    for bucket in [x.strip() for x in bucket_string.split(";") if x.strip()]:
        try:
            w, h, f = [int(x) for x in bucket.lower().split("x")]
        except Exception:
            errors.append(f"Invalid bucket format: {bucket}")
            continue
        if w % 32:
            errors.append(f"Width must be divisible by 32: {bucket}")
        if h % 32:
            errors.append(f"Height must be divisible by 32: {bucket}")
        if f % 8 != 1:
            errors.append(f"Frames must satisfy frames % 8 == 1: {bucket}")
    return errors


def validate_dataset(rows: list[dict[str, Any]], mode: ModeSpec, base_dir: Path | None = None) -> dict[str, Any]:
    errors: list[str] = []
    warnings: list[str] = []
    if not rows:
        errors.append("Dataset is empty.")
    for i, row in enumerate(rows):
        has_video = bool(row.get("video") or row.get("media_path"))
        has_image_or_video = has_video
        needs_visual_media = mode.mode_id in {"t2v_lora", "t2v_lora_low_vram", "i2v_lora"}
        if needs_visual_media and not has_image_or_video:
            errors.append(f"row {i}: missing required video/image media_path")
        if mode.supports_video and "video" in mode.required_dataset_columns and not has_image_or_video:
            errors.append(f"row {i}: missing required video/image media_path")
        for col in mode.required_dataset_columns:
            if col == "video" and has_video:
                continue
            if col == "caption" and str(row.get("caption", "")).strip():
                continue
            if col not in row or row.get(col) in (None, ""):
                errors.append(f"row {i}: missing required column {col}")
        if mode.mode_id == "av2av_ic_lora" and not (row.get("reference_video") or row.get("reference_audio")):
            errors.append(f"row {i}: av2av requires reference_video or reference_audio")
        for col in PATH_COLUMNS:
            val = row.get(col)
            if val and base_dir:
                p = Path(val)
                if not p.is_absolute():
                    p = base_dir / p
                if not p.exists():
                    errors.append(f"row {i}: {col} path does not exist: {val}")
        if row.get("caption") and any(x in str(row["caption"]).lower() for x in ("<think>", "```", "tags:")):
            warnings.append(f"row {i}: caption may contain thinking/markdown/tag text")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "count": len(rows)}


def validate_precomputed(root: Path, mode: ModeSpec) -> dict[str, Any]:
    missing = [d for d in mode.required_precomputed_dirs if not (root / d).is_dir()]
    return {"ok": not missing, "missing": missing, "required": mode.required_precomputed_dirs}
