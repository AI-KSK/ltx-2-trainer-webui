from __future__ import annotations

import json
import shutil
import time
from pathlib import Path


def list_outputs(outputs_root: Path, snapshots_root: Path) -> list[dict]:
    runs = []
    for p in sorted(outputs_root.glob("*"), key=lambda x: x.stat().st_mtime if x.exists() else 0, reverse=True):
        if p.is_dir():
            runs.append({"run_name": p.name, "output_dir": str(p), "updated_at": p.stat().st_mtime})
    for p in sorted(snapshots_root.glob("*")):
        if p.is_dir() and not any(r["run_name"] == p.name for r in runs):
            runs.append({"run_name": p.name, "output_dir": "", "snapshot_dir": str(p)})
    return runs


def create_run_bundle(run_name: str, bundle_dir: Path, files: list[Path]) -> Path:
    target = bundle_dir / f"{run_name}-{time.strftime('%Y%m%d-%H%M%S')}"
    target.mkdir(parents=True, exist_ok=True)
    manifest = []
    for f in files:
        if f and f.exists():
            dest = target / f.name
            shutil.copy2(f, dest)
            manifest.append(str(dest))
    (target / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return target

