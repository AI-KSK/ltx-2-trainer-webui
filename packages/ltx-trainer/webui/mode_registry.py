from __future__ import annotations

from dataclasses import asdict, dataclass, field
from pathlib import Path

import yaml


@dataclass
class ModeSpec:
    mode_id: str
    display_name: str
    official_template_candidates: list[str]
    required_dataset_columns: list[str]
    optional_dataset_columns: list[str]
    required_precomputed_dirs: list[str]
    default_resolution_buckets: str
    supports_images: bool
    supports_video: bool
    supports_audio: bool
    supports_reference_video: bool
    supports_reference_audio: bool
    supports_video_mask: bool
    supports_audio_mask: bool
    training_strategy_generator: str
    validation_schema: list[str]
    caption_preset_id: str
    lora_target_modules_preset: str
    low_vram_defaults: dict = field(default_factory=dict)
    safety_checks: list[str] = field(default_factory=list)
    command_pipeline: list[str] = field(default_factory=lambda: ["dataset", "caption", "preprocess", "config", "train"])
    resolved_template: str | None = None

    def to_dict(self) -> dict:
        return asdict(self)


LOW_VRAM = {
    "quantization": "int8-quanto",
    "mixed_precision_mode": "bf16",
    "batch_size": 1,
    "gradient_accumulation_steps": 1,
    "enable_gradient_checkpointing": True,
    "load_text_encoder_in_8bit": True,
    "offload_optimizer_during_validation": True,
    "optimizer_type": "adamw8bit",
    "rank": 16,
    "alpha": 16,
}


def _spec(
    mode_id: str,
    display_name: str,
    templates: list[str],
    required_cols: list[str],
    required_dirs: list[str],
    caption_preset: str,
    *,
    optional_cols: list[str] | None = None,
    bucket: str = "576x576x49",
    images: bool = False,
    video: bool = True,
    audio: bool = False,
    ref_video: bool = False,
    ref_audio: bool = False,
    video_mask: bool = False,
    audio_mask: bool = False,
    validation: list[str] | None = None,
    target_modules: str = "audio_video_cross_modal",
    safety: list[str] | None = None,
    low_vram: bool = True,
) -> ModeSpec:
    return ModeSpec(
        mode_id=mode_id,
        display_name=display_name,
        official_template_candidates=templates,
        required_dataset_columns=required_cols,
        optional_dataset_columns=optional_cols or [],
        required_precomputed_dirs=required_dirs,
        default_resolution_buckets=bucket,
        supports_images=images,
        supports_video=video,
        supports_audio=audio,
        supports_reference_video=ref_video,
        supports_reference_audio=ref_audio,
        supports_video_mask=video_mask,
        supports_audio_mask=audio_mask,
        training_strategy_generator="official_template_or_flexible",
        validation_schema=validation or ["prompt"],
        caption_preset_id=caption_preset,
        lora_target_modules_preset=target_modules,
        low_vram_defaults=LOW_VRAM.copy() if low_vram else {},
        safety_checks=safety or [],
    )


def build_registry(trainer_dir: Path) -> dict[str, ModeSpec]:
    configs = {p.name for p in (trainer_dir / "configs").glob("*.yaml")}
    modes = [
        _spec("t2v_lora", "T2V LoRA", ["t2v_lora.yaml"], ["caption"], ["latents", "conditions"], "t2v_visual_caption", optional_cols=["video", "media_path", "audio"], images=True, audio=True),
        _spec("t2v_lora_low_vram", "T2V LoRA Low VRAM", ["t2v_lora_low_vram.yaml", "t2v_lora.yaml"], ["caption"], ["latents", "conditions"], "t2v_visual_caption", optional_cols=["video", "media_path", "audio"], images=True, audio=True),
        _spec("i2v_lora", "I2V LoRA", ["i2v_lora.yaml"], ["caption"], ["latents", "conditions"], "i2v_caption", optional_cols=["video", "media_path"], images=True, validation=["prompt", "first_frame"], target_modules="video_only"),
        _spec("v2v_ic_lora", "V2V IC-LoRA", ["v2v_ic_lora.yaml"], ["video", "reference_video", "caption"], ["latents", "conditions", "reference_latents"], "v2v_ic_lora_caption", ref_video=True, validation=["prompt", "reference"], target_modules="video_only"),
        _spec("a2v_lora", "A2V LoRA", ["a2v_lora.yaml"], ["video", "audio", "caption"], ["latents", "conditions", "audio_latents"], "a2v_caption", audio=True, validation=["prompt", "audio_to_video"]),
        _spec("v2a_lora", "V2A LoRA", ["v2a_lora.yaml"], ["video", "audio", "caption"], ["latents", "conditions", "audio_latents"], "v2a_caption", audio=True, validation=["prompt", "video_to_audio"]),
        _spec("video_extension_lora", "Video Extension LoRA", ["video_extend_lora.yaml"], ["video", "caption"], ["latents", "conditions"], "video_extension_caption", audio=True, validation=["prompt", "prefix"]),
        _spec("video_suffix_lora", "Video Suffix LoRA", ["video_suffix_lora.yaml"], ["video", "caption"], ["latents", "conditions"], "video_suffix_caption", audio=True, validation=["prompt", "suffix"]),
        _spec("video_inpainting_lora", "Video Inpainting LoRA", ["video_inpainting_lora.yaml"], ["video", "video_mask", "caption"], ["latents", "conditions", "video_masks"], "video_inpainting_caption", video_mask=True, validation=["prompt", "mask"], target_modules="video_only"),
        _spec("video_outpainting_lora", "Video Outpainting LoRA", ["video_outpainting_lora.yaml"], ["video", "caption"], ["latents", "conditions"], "video_outpainting_caption", validation=["prompt", "spatial_crop"], target_modules="video_only"),
        _spec("t2a_lora", "T2A LoRA", ["t2a_lora.yaml"], ["audio", "caption"], ["audio_latents", "conditions"], "t2a_caption", video=False, audio=True, validation=["prompt"], target_modules="audio_only", bucket="512x512x81"),
        _spec("audio_extension_lora", "Audio Extension LoRA", ["audio_extend_lora.yaml"], ["audio", "caption"], ["audio_latents", "conditions"], "audio_extension_caption", video=False, audio=True, validation=["prompt", "prefix"], target_modules="audio_only", bucket="512x512x81"),
        _spec("audio_suffix_lora", "Audio Suffix LoRA", ["audio_suffix_lora.yaml"], ["audio", "caption"], ["audio_latents", "conditions"], "audio_suffix_caption", video=False, audio=True, validation=["prompt", "suffix"], target_modules="audio_only", bucket="512x512x81"),
        _spec("audio_inpainting_lora", "Audio Inpainting LoRA", ["audio_inpainting_lora.yaml"], ["audio", "audio_mask", "caption"], ["audio_latents", "conditions", "audio_masks"], "audio_inpainting_caption", video=False, audio=True, audio_mask=True, validation=["prompt", "mask"], target_modules="audio_only", bucket="512x512x81"),
        _spec("a2a_ic_lora", "A2A IC-LoRA", ["a2a_ic_lora.yaml"], ["audio", "reference_audio", "caption"], ["audio_latents", "conditions", "reference_audio_latents"], "a2a_ic_lora_caption", video=False, audio=True, ref_audio=True, validation=["prompt", "reference"], target_modules="audio_only", bucket="512x512x81"),
        _spec("av2av_ic_lora", "AV2AV IC-LoRA", ["av2av_ic_lora.yaml"], ["video", "audio", "caption"], ["latents", "audio_latents", "conditions"], "av2av_ic_lora_caption", audio=True, ref_video=True, ref_audio=True, optional_cols=["reference_video", "reference_audio"], validation=["prompt", "reference"]),
        _spec("full_finetune_t2v_experimental", "Full Fine-tune T2V Experimental", ["t2v_lora.yaml"], ["video", "caption"], ["latents", "conditions"], "t2v_visual_caption", safety=["locked_full_finetune", "requires_high_vram"], low_vram=False, target_modules="none"),
    ]
    registry = {}
    for mode in modes:
        mode.resolved_template = next((name for name in mode.official_template_candidates if name in configs), None)
        registry[mode.mode_id] = mode
    return registry


def load_template(trainer_dir: Path, mode: ModeSpec) -> dict:
    if not mode.resolved_template:
        raise FileNotFoundError(f"No official template found for {mode.mode_id}: {mode.official_template_candidates}")
    with (trainer_dir / "configs" / mode.resolved_template).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)

