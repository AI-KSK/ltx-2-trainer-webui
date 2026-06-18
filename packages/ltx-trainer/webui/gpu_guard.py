from __future__ import annotations

import subprocess
import threading


class GpuGuard:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.owner: str | None = None

    def query(self) -> dict:
        cmd = [
            "nvidia-smi",
            "--query-gpu=name,memory.total,memory.used,memory.free",
            "--format=csv,noheader,nounits",
        ]
        p = subprocess.run(cmd, text=True, capture_output=True)
        if p.returncode != 0:
            return {"available": False, "error": p.stderr.strip()}
        name, total, used, free = [x.strip() for x in p.stdout.strip().split(",", 3)]
        total_i, used_i, free_i = int(total), int(used), int(free)
        return {
            "available": True,
            "name": name,
            "total_mb": total_i,
            "used_mb": used_i,
            "free_mb": free_i,
            "low_vram": total_i <= 40000,
            "recommendation": "32GB detected: use low VRAM defaults, INT8 Quanto, bf16, batch_size=1.",
        }

    def acquire(self, owner: str, *, force: bool = False) -> tuple[bool, str]:
        if force:
            self.owner = owner
            return True, "forced"
        ok = self._lock.acquire(blocking=False)
        if not ok:
            return False, f"GPU is busy: {self.owner}"
        self.owner = owner
        return True, "acquired"

    def release(self, owner: str) -> None:
        if self.owner == owner:
            self.owner = None
            try:
                self._lock.release()
            except RuntimeError:
                pass

