from __future__ import annotations

import json
import os
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from .command_runner import RunningCommand
from .errors import classify_error
from .gpu_guard import GpuGuard
from .state import TRAINER_DIR, WEBUI_DATA


STATES = [
    "IDLE",
    "SCANNING_DATASET",
    "SPLITTING_SCENES",
    "CAPTIONER_STARTING",
    "CAPTIONING",
    "CAPTION_REVIEW_REQUIRED",
    "REFERENCE_COMPUTING",
    "PREPROCESSING",
    "DECODING_VERIFY",
    "CONFIG_GENERATING",
    "CONFIG_VALIDATING",
    "READY_TO_TRAIN",
    "TRAINING",
    "VALIDATING",
    "STOPPING",
    "STOPPED",
    "FAILED",
    "COMPLETED",
]


class JobManager:
    def __init__(self, db_path: Path | None = None, gpu_guard: GpuGuard | None = None) -> None:
        self.db_path = db_path or WEBUI_DATA / "jobs.sqlite"
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self.gpu_guard = gpu_guard or GpuGuard()
        self.commands: dict[str, RunningCommand] = {}
        self._init_db()

    def _init_db(self) -> None:
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                """
                create table if not exists jobs (
                    job_id text primary key,
                    run_name text,
                    state text,
                    kind text,
                    payload text,
                    log_path text,
                    created_at real,
                    updated_at real,
                    returncode integer,
                    error_json text
                )
                """
            )

    def create_job(self, kind: str, run_name: str, payload: dict[str, Any], state: str) -> dict[str, Any]:
        job_id = uuid.uuid4().hex[:12]
        log_path = WEBUI_DATA / "logs" / f"{run_name}-{job_id}.log"
        now = time.time()
        with sqlite3.connect(self.db_path) as con:
            con.execute(
                "insert into jobs values (?,?,?,?,?,?,?,?,?,?)",
                (job_id, run_name, state, kind, json.dumps(payload, ensure_ascii=False), str(log_path), now, now, None, None),
            )
        return self.get_job(job_id)

    def update_job(self, job_id: str, **fields: Any) -> None:
        if not fields:
            return
        fields["updated_at"] = time.time()
        keys = list(fields)
        vals = [fields[k] if not isinstance(fields[k], (dict, list)) else json.dumps(fields[k], ensure_ascii=False) for k in keys]
        with sqlite3.connect(self.db_path) as con:
            con.execute(f"update jobs set {', '.join(k + '=?' for k in keys)} where job_id=?", vals + [job_id])

    def get_job(self, job_id: str) -> dict[str, Any]:
        with sqlite3.connect(self.db_path) as con:
            con.row_factory = sqlite3.Row
            row = con.execute("select * from jobs where job_id=?", (job_id,)).fetchone()
        if not row:
            raise KeyError(job_id)
        data = dict(row)
        for key in ("payload", "error_json"):
            if data.get(key):
                try:
                    data[key] = json.loads(data[key])
                except Exception:
                    pass
        return data

    def list_jobs(self) -> list[dict[str, Any]]:
        with sqlite3.connect(self.db_path) as con:
            con.row_factory = sqlite3.Row
            rows = con.execute("select * from jobs order by created_at desc limit 100").fetchall()
        return [dict(r) for r in rows]

    def run_command(self, kind: str, run_name: str, argv: list[str], state: str, gpu: bool = False, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        job = self.create_job(kind, run_name, payload or {"argv": argv}, state)
        job_id = job["job_id"]
        acquired = False
        if gpu:
            acquired, msg = self.gpu_guard.acquire(job_id)
            if not acquired:
                self.update_job(job_id, state="FAILED", error_json={"code": "gpu_busy", "message_zh": msg, "message_en": msg})
                return self.get_job(job_id)
        env = os.environ.copy()
        env.setdefault("HF_HOME", str(WEBUI_DATA.parent.parent.parent / "cache" / "huggingface"))
        env.setdefault("WANDB_MODE", "offline")
        env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

        def done(code: int) -> None:
            error = None
            final_state = "COMPLETED" if code == 0 else "FAILED"
            try:
                text = Path(job["log_path"]).read_text(encoding="utf-8", errors="replace")[-8000:]
                if code != 0:
                    error = classify_error(text)
            except Exception:
                pass
            self.update_job(job_id, state=final_state, returncode=code, error_json=error)
            if gpu:
                self.gpu_guard.release(job_id)

        cmd = RunningCommand(argv, TRAINER_DIR, env, Path(job["log_path"]), done)
        self.commands[job_id] = cmd
        cmd.start()
        return self.get_job(job_id)

    def stop(self, job_id: str) -> dict[str, Any]:
        self.update_job(job_id, state="STOPPING")
        cmd = self.commands.get(job_id)
        if cmd:
            cmd.stop()
        self.gpu_guard.release(job_id)
        self.update_job(job_id, state="STOPPED", error_json={"code": "process stopped by user", "message_zh": "任务已由用户停止。", "message_en": "Stopped by user."})
        return self.get_job(job_id)

    def tail(self, job_id: str, size: int = 30000) -> str:
        job = self.get_job(job_id)
        p = Path(job["log_path"])
        if not p.exists():
            return ""
        return p.read_text(encoding="utf-8", errors="replace")[-size:]

