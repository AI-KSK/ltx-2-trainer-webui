from __future__ import annotations

import csv
import json
import subprocess
import time
from pathlib import Path
from typing import Any

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm"}
IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".webp"}
AUDIO_EXTS = {".wav", ".mp3", ".flac", ".m4a"}
MASK_EXTS = VIDEO_EXTS | IMAGE_EXTS | AUDIO_EXTS


def ffprobe(path: Path) -> dict[str, Any]:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "stream=codec_type,width,height,nb_frames,r_frame_rate:format=duration",
        "-of",
        "json",
        str(path),
    ]
    p = subprocess.run(cmd, text=True, capture_output=True)
    if p.returncode != 0:
        return {"error": p.stderr.strip()}
    data = json.loads(p.stdout or "{}")
    streams = data.get("streams", [])
    video = next((s for s in streams if s.get("codec_type") == "video"), {})
    audio = any(s.get("codec_type") == "audio" for s in streams)
    fps = None
    if video.get("r_frame_rate") and video["r_frame_rate"] != "0/0":
        a, b = video["r_frame_rate"].split("/")
        fps = round(float(a) / float(b), 3) if float(b) else None
    return {
        "width": video.get("width"),
        "height": video.get("height"),
        "fps": fps,
        "frames": int(video["nb_frames"]) if str(video.get("nb_frames", "")).isdigit() else None,
        "duration": float(data.get("format", {}).get("duration", 0) or 0),
        "has_audio": audio,
    }


def _rel(path: Path, base: Path) -> str:
    try:
        return str(path.resolve().relative_to(base.resolve()))
    except ValueError:
        return str(path.resolve())


def scan_dataset(raw_dir: Path) -> list[dict[str, Any]]:
    raw_dir = raw_dir.expanduser().resolve()
    media = sorted([p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in VIDEO_EXTS | IMAGE_EXTS | AUDIO_EXTS])
    by_role = {
        "target": raw_dir / "target",
        "reference": raw_dir / "reference",
        "masks": raw_dir / "masks",
        "audio": raw_dir / "audio",
        "reference_audio": raw_dir / "reference_audio",
    }
    samples: list[dict[str, Any]] = []
    targets = [p for p in media if not any(str(p).startswith(str(d)) for k, d in by_role.items() if k != "target")]
    targets += [p for p in media if str(p).startswith(str(by_role["target"]))]
    seen = set()
    for idx, target in enumerate(targets):
        if target in seen:
            continue
        seen.add(target)
        stem = target.stem
        sample: dict[str, Any] = {
            "sample_id": f"s{idx:05d}",
            "caption": "",
            "validation_status": "needs_caption",
        }
        if target.suffix.lower() in AUDIO_EXTS:
            sample["audio"] = _rel(target, raw_dir)
        else:
            sample["video"] = _rel(target, raw_dir)
        for col, folder, exts in [
            ("reference_video", "reference", VIDEO_EXTS | IMAGE_EXTS),
            ("video_mask", "masks", MASK_EXTS),
            ("audio", "audio", AUDIO_EXTS),
            ("reference_audio", "reference_audio", AUDIO_EXTS),
        ]:
            match = next((p for p in by_role[folder].glob(stem + ".*") if p.suffix.lower() in exts), None)
            if match:
                sample[col] = _rel(match, raw_dir)
        meta = ffprobe(target)
        sample.update({k: meta.get(k) for k in ("width", "height", "fps", "frames", "duration", "has_audio")})
        samples.append(sample)
    return samples


def read_dataset(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            return [{"video": k, "caption": v} for k, v in data.items()]
        return data
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))
    raise ValueError(f"Unsupported dataset format: {path.suffix}")


def write_dataset(rows: list[dict[str, Any]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix.lower()
    if suffix == ".json":
        path.write_text(json.dumps(rows, indent=2, ensure_ascii=False), encoding="utf-8")
    elif suffix == ".jsonl":
        path.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n", encoding="utf-8")
    elif suffix == ".csv":
        cols = sorted({k for row in rows for k in row})
        with path.open("w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(rows)
    else:
        raise ValueError(f"Unsupported dataset format: {path.suffix}")


def snapshot_dataset(rows: list[dict[str, Any]], out_dir: Path, label: str = "dataset") -> Path:
    path = out_dir / f"{label}-{time.strftime('%Y%m%d-%H%M%S')}.json"
    write_dataset(rows, path)
    return path

