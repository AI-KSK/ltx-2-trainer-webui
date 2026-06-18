#!/usr/bin/env python
from __future__ import annotations

import json
import os
from pathlib import Path

from huggingface_hub import snapshot_download


ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
MANIFEST = MODELS / "official_assets_manifest.json"

REPOS = {
    "LTX-2.3": "Lightricks/LTX-2.3",
    "gemma-3-12b-it-qat-q4_0-unquantized": "google/gemma-3-12b-it-qat-q4_0-unquantized",
    "LTX-2.3-22b-IC-LoRA-Union-Control": "Lightricks/LTX-2.3-22b-IC-LoRA-Union-Control",
    "LTX-2.3-22b-IC-LoRA-Motion-Track-Control": "Lightricks/LTX-2.3-22b-IC-LoRA-Motion-Track-Control",
    "LTX-2-19b-IC-LoRA-Detailer": "Lightricks/LTX-2-19b-IC-LoRA-Detailer",
    "LTX-2-19b-IC-LoRA-Pose-Control": "Lightricks/LTX-2-19b-IC-LoRA-Pose-Control",
    "LTX-2-19b-LoRA-Camera-Control-Dolly-In": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-In",
    "LTX-2-19b-LoRA-Camera-Control-Dolly-Left": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Left",
    "LTX-2-19b-LoRA-Camera-Control-Dolly-Out": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Out",
    "LTX-2-19b-LoRA-Camera-Control-Dolly-Right": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Dolly-Right",
    "LTX-2-19b-LoRA-Camera-Control-Jib-Down": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Down",
    "LTX-2-19b-LoRA-Camera-Control-Jib-Up": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Jib-Up",
    "LTX-2-19b-LoRA-Camera-Control-Static": "Lightricks/LTX-2-19b-LoRA-Camera-Control-Static",
    "LTX-2.3-22b-IC-LoRA-HDR": "Lightricks/LTX-2.3-22b-IC-LoRA-HDR",
    "LTX-2.3-22b-IC-LoRA-LipDub": "Lightricks/LTX-2.3-22b-IC-LoRA-LipDub",
}


def dir_size(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file())


def main() -> None:
    token = os.environ.get("HF_TOKEN")
    if not token:
        raise SystemExit("HF_TOKEN is required")

    workers = int(os.environ.get("HF_DOWNLOAD_WORKERS", "16"))
    MODELS.mkdir(exist_ok=True)
    results: list[dict[str, object]] = []

    for name, repo_id in REPOS.items():
        local_dir = MODELS / name
        print(f"\n==> Downloading {repo_id} -> {local_dir}", flush=True)
        path = snapshot_download(
            repo_id=repo_id,
            local_dir=local_dir,
            token=token,
            max_workers=workers,
            resume_download=True,
        )
        size = dir_size(Path(path))
        results.append({"name": name, "repo_id": repo_id, "path": str(path), "bytes": size})
        MANIFEST.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"OK {name}: {size / 1024**3:.2f} GiB", flush=True)

    print(f"\nManifest written to {MANIFEST}")


if __name__ == "__main__":
    main()
