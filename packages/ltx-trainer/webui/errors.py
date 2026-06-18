from __future__ import annotations


ERROR_PATTERNS: list[tuple[str, str, str]] = [
    ("CUDA out of memory", "CUDA out of memory", "显存不足。降低分辨率/帧数、启用 INT8、batch=1，或停止其它 GPU 任务。"),
    ("Model path does not exist", "missing model checkpoint", "基础模型路径不存在。请检查 .safetensors 路径。"),
    ("text encoder", "missing Gemma text encoder", "Gemma 文本编码器缺失或路径错误。"),
    ("Width", "invalid resolution bucket", "宽度必须是 32 的倍数。"),
    ("Height", "invalid resolution bucket", "高度必须是 32 的倍数。"),
    ("Frames", "frames not 8n+1", "帧数必须满足 frames % 8 == 1。"),
    ("caption", "missing caption column", "数据集中缺少 caption 字段。"),
    ("reference", "reference and target mismatch", "参考素材缺失或与目标素材不匹配。"),
    ("quantization", "unsupported quantization", "量化参数不受支持。"),
    ("ffmpeg", "ffmpeg not found", "找不到 ffmpeg/ffprobe。"),
    ("Connection", "caption server unreachable", "caption 服务不可达。"),
    ("GEMINI_API_KEY", "Gemini API key missing", "缺少 GEMINI_API_KEY 或 GOOGLE_API_KEY。"),
    ("KeyboardInterrupt", "process stopped by user", "任务已由用户停止。"),
]


def classify_error(text: str) -> dict[str, str]:
    lower = text.lower()
    for needle, code, zh in ERROR_PATTERNS:
        if needle.lower() in lower:
            return {"code": code, "message_zh": zh, "message_en": code}
    return {"code": "unknown", "message_zh": "未知错误，请查看日志。", "message_en": "Unknown error; inspect the log."}

