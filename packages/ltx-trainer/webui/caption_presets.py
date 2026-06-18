from __future__ import annotations


BASE_RULES = (
    "Write one concise English paragraph for LTX-2 training. Describe only what is visible and audible in the clip. "
    "Use chronological order. Include the main subject, action, environment, camera movement, lighting, colors, "
    "style, motion direction, and audio when present. Do not use bullet points, markdown, JSON, tag lists, or "
    "speculation. Do not mention file names. Keep it literal, precise, and training-friendly."
)


PRESETS: dict[str, str] = {
    "t2v_visual_caption": BASE_RULES + " Focus on the target video itself: subject, action chain, scene, camera, motion, light, style, and sound.",
    "i2v_caption": BASE_RULES + " Describe the initial frame first, then explain how the scene changes from that starting image.",
    "video_extension_caption": BASE_RULES + " Describe the complete target clip as a natural continuation with consistent motion direction and camera continuity.",
    "video_suffix_caption": BASE_RULES + " Describe how the action naturally transitions into the known ending without technical terms.",
    "video_inpainting_caption": BASE_RULES + " Describe the complete repaired video, including continuous lighting, background, subject motion, and plausible filled content.",
    "video_outpainting_caption": BASE_RULES + " Describe the expanded full frame, original subject, newly visible surrounding environment, perspective, camera, and light.",
    "v2v_ic_lora_caption": BASE_RULES + " Describe the reference-to-target mapping in one natural paragraph: reference provides structure, motion, or control; target shows final appearance.",
    "a2v_caption": BASE_RULES + " Include sound type, rhythm, intensity changes, and synchronized visual motion or scene reaction.",
    "v2a_caption": BASE_RULES + " Describe the audio the video should produce: action sounds, environment, music, voice, rhythm, and spatial feel.",
    "t2a_caption": "Write one concise English paragraph describing only the audio: sources, music, voice, ambience, rhythm, mood, space, and dynamic changes. Do not describe visuals.",
    "audio_extension_caption": "Write one concise English paragraph describing the natural continuation of the existing audio, preserving rhythm, timbre, ambience, and continuity.",
    "audio_suffix_caption": "Write one concise English paragraph describing how the audio naturally enters the known ending with consistent transition, rhythm, and timbre.",
    "audio_inpainting_caption": "Write one concise English paragraph describing the complete repaired audio with continuity, timbre, rhythm, space, and ambience.",
    "a2a_ic_lora_caption": "Write one concise English paragraph describing the reference-to-target audio transformation while preserving reference structure or rhythm and producing the target sound style.",
    "av2av_ic_lora_caption": BASE_RULES + " Describe reference audio/video cues and the target final picture and sound result.",
    "product_ad_caption": BASE_RULES + " Emphasize product appearance, material, placement, camera, commercial lighting, background, hands, and visible brand mark positions. Do not invent unreadable brand text.",
    "character_caption": BASE_RULES + " Emphasize identity consistency, facial features, hair, clothes, action, camera, emotion, and environment. Do not use real names unless explicitly authorized.",
    "style_lora_caption": BASE_RULES + " Emphasize visual style, colors, texture, composition, camera language, and lighting as prose, not tags.",
    "motion_lora_caption": BASE_RULES + " Emphasize motion direction, speed, body mechanics, camera motion, and continuous action chain.",
    "audio_visual_sync_caption": BASE_RULES + " Emphasize exact timing links between sound events and visible actions.",
}


def get_preset(preset_id: str) -> str:
    return PRESETS.get(preset_id, BASE_RULES)

