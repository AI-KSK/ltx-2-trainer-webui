#!/usr/bin/env python
from __future__ import annotations

import json
import os
import signal
import subprocess
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

import yaml


ROOT = Path(__file__).resolve().parents[2]
TRAINER_DIR = ROOT / "packages" / "ltx-trainer"
RUNS_DIR = ROOT / "runs"
PYTHON = ROOT / ".venv" / "bin" / "python"
TRAIN_SCRIPT = TRAINER_DIR / "scripts" / "train.py"

RUNS_DIR.mkdir(exist_ok=True)

PROCESS: subprocess.Popen[str] | None = None
CURRENT_RUN: dict[str, str] = {}

MODES = {
    "t2v_low_vram": "configs/t2v_lora_low_vram.yaml",
    "t2v": "configs/t2v_lora.yaml",
    "i2v": "configs/i2v_lora.yaml",
    "v2v_ic_lora": "configs/v2v_ic_lora.yaml",
    "a2v": "configs/a2v_lora.yaml",
    "v2a": "configs/v2a_lora.yaml",
    "av2av_ic_lora": "configs/av2av_ic_lora.yaml",
    "video_extend": "configs/video_extend_lora.yaml",
    "video_inpainting": "configs/video_inpainting_lora.yaml",
    "video_outpainting": "configs/video_outpainting_lora.yaml",
    "t2a": "configs/t2a_lora.yaml",
    "a2a_ic_lora": "configs/a2a_ic_lora.yaml",
}


def _read_json(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    length = int(handler.headers.get("content-length", "0"))
    raw = handler.rfile.read(length) if length else b"{}"
    return json.loads(raw.decode("utf-8"))


def _send(handler: BaseHTTPRequestHandler, status: int, payload: Any, content_type: str = "application/json") -> None:
    data = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("content-type", f"{content_type}; charset=utf-8")
    handler.send_header("content-length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _apply_payload_to_config(config: dict[str, Any], payload: dict[str, Any], run_dir: Path) -> dict[str, Any]:
    model = config.setdefault("model", {})
    data = config.setdefault("data", {})
    optimization = config.setdefault("optimization", {})
    lora = config.setdefault("lora", {})
    validation = config.setdefault("validation", {})
    checkpoints = config.setdefault("checkpoints", {})

    def normalize_path(value: str | None) -> str | None:
        if not value:
            return None
        path = Path(value).expanduser()
        return str(path if path.is_absolute() else ROOT / path)

    model_path = normalize_path(payload.get("model_path"))
    text_encoder_path = normalize_path(payload.get("text_encoder_path"))
    preprocessed_root = normalize_path(payload.get("preprocessed_data_root"))
    if model_path:
        model["model_path"] = model_path
    if text_encoder_path:
        model["text_encoder_path"] = text_encoder_path
    if preprocessed_root:
        data["preprocessed_data_root"] = preprocessed_root

    for key in ("steps", "batch_size", "gradient_accumulation_steps"):
        if payload.get(key) not in (None, ""):
            optimization[key] = int(payload[key])
    if payload.get("learning_rate") not in (None, ""):
        optimization["learning_rate"] = float(payload["learning_rate"])
    if payload.get("rank") not in (None, ""):
        lora["rank"] = int(payload["rank"])
        lora["alpha"] = int(payload.get("alpha") or payload["rank"])
    if payload.get("training_mode"):
        model["training_mode"] = payload["training_mode"]
    if payload.get("quantization") != "":
        config.setdefault("acceleration", {})["quantization"] = payload.get("quantization")
    if payload.get("mixed_precision_mode"):
        config.setdefault("acceleration", {})["mixed_precision_mode"] = payload["mixed_precision_mode"]

    prompt = payload.get("validation_prompt")
    if prompt:
        validation["samples"] = [{"prompt": prompt}]
    if payload.get("video_width") and payload.get("video_height") and payload.get("video_frames"):
        validation["video_dims"] = [int(payload["video_width"]), int(payload["video_height"]), int(payload["video_frames"])]

    config["output_dir"] = str(run_dir / "output")
    checkpoints.setdefault("checkpoint_dir", str(run_dir / "checkpoints"))
    return config


def create_config(payload: dict[str, Any]) -> dict[str, str]:
    mode = payload.get("mode") or "t2v_low_vram"
    template = MODES.get(mode)
    if not template:
        raise ValueError(f"unknown mode: {mode}")

    run_name = payload.get("run_name") or f"{mode}-{time.strftime('%Y%m%d-%H%M%S')}"
    safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in run_name)
    run_dir = RUNS_DIR / safe_name
    run_dir.mkdir(parents=True, exist_ok=True)

    with (TRAINER_DIR / template).open("r", encoding="utf-8") as f:
        config = yaml.safe_load(f)
    config = _apply_payload_to_config(config, payload, run_dir)

    config_path = run_dir / "config.yaml"
    with config_path.open("w", encoding="utf-8") as f:
        yaml.safe_dump(config, f, sort_keys=False, allow_unicode=True)

    return {"run_name": safe_name, "run_dir": str(run_dir), "config_path": str(config_path)}


def status_payload() -> dict[str, Any]:
    global PROCESS
    running = PROCESS is not None and PROCESS.poll() is None
    if PROCESS is not None and not running:
        CURRENT_RUN["returncode"] = str(PROCESS.returncode)
        PROCESS = None
    gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,memory.used", "--format=csv,noheader"], text=True, capture_output=True)
    return {
        "running": running,
        "current_run": CURRENT_RUN,
        "gpu": gpu.stdout.strip() if gpu.returncode == 0 else "nvidia-smi unavailable",
    }


def start_training(payload: dict[str, Any]) -> dict[str, Any]:
    global PROCESS, CURRENT_RUN
    if PROCESS is not None and PROCESS.poll() is None:
        raise RuntimeError("training is already running")

    info = create_config(payload)
    log_path = Path(info["run_dir"]) / "train.log"
    env = os.environ.copy()
    env.setdefault("HF_HOME", str(ROOT / "cache" / "huggingface"))
    env.setdefault("WANDB_MODE", payload.get("wandb_mode") or "offline")
    env.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

    log_file = log_path.open("a", encoding="utf-8")
    PROCESS = subprocess.Popen(
        [str(PYTHON), str(TRAIN_SCRIPT), info["config_path"]],
        cwd=str(TRAINER_DIR),
        env=env,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    )
    CURRENT_RUN = {**info, "log_path": str(log_path), "pid": str(PROCESS.pid)}
    return status_payload()


def stop_training() -> dict[str, Any]:
    global PROCESS
    if PROCESS is not None and PROCESS.poll() is None:
        os.killpg(PROCESS.pid, signal.SIGTERM)
    return status_payload()


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <title>LTX Trainer UI</title>
  <style>
    :root { color-scheme: light; --bg:#f6f7f9; --panel:#fff; --ink:#18202a; --muted:#5d6875; --line:#d8dde5; --accent:#0f766e; --danger:#b42318; }
    * { box-sizing:border-box; }
    body { margin:0; font-family: Inter, system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:var(--bg); color:var(--ink); }
    header { padding:18px 24px; border-bottom:1px solid var(--line); background:#fff; display:flex; align-items:center; justify-content:space-between; gap:16px; }
    h1 { margin:0; font-size:22px; letter-spacing:0; }
    main { max-width:1280px; margin:0 auto; padding:20px; display:grid; grid-template-columns: minmax(360px, 520px) 1fr; gap:18px; }
    section, .panel { background:var(--panel); border:1px solid var(--line); border-radius:8px; padding:16px; }
    h2 { margin:0 0 14px; font-size:16px; }
    label { display:block; font-size:13px; color:var(--muted); margin:12px 0 6px; }
    input, select, textarea { width:100%; border:1px solid var(--line); border-radius:6px; padding:9px 10px; font:inherit; background:#fff; color:var(--ink); }
    textarea { min-height:92px; resize:vertical; }
    .row { display:grid; grid-template-columns:1fr 1fr; gap:10px; }
    .triple { display:grid; grid-template-columns:1fr 1fr 1fr; gap:10px; }
    .actions { display:flex; gap:10px; flex-wrap:wrap; margin-top:16px; }
    button { border:1px solid transparent; border-radius:6px; padding:9px 12px; font:inherit; cursor:pointer; background:var(--accent); color:#fff; }
    button.secondary { background:#fff; color:var(--ink); border-color:var(--line); }
    button.danger { background:var(--danger); }
    pre { margin:0; background:#101820; color:#d8f3dc; border-radius:8px; padding:14px; min-height:520px; max-height:70vh; overflow:auto; white-space:pre-wrap; font-size:12px; line-height:1.45; }
    .status { display:grid; gap:8px; font-size:13px; color:var(--muted); }
    .pill { display:inline-block; border:1px solid var(--line); border-radius:999px; padding:4px 8px; background:#fff; color:var(--muted); }
    @media (max-width: 900px) { main { grid-template-columns:1fr; } .row, .triple { grid-template-columns:1fr; } }
  </style>
</head>
<body>
  <header>
    <h1>LTX Trainer 本地训练面板 / Local Training Panel</h1>
    <span class="pill" id="running">状态 / Status</span>
  </header>
  <main>
    <section>
      <h2>训练配置 / Training Config</h2>
      <form id="form">
        <label>训练模式 / Mode</label>
        <select name="mode">
          <option value="t2v_low_vram">T2V LoRA 低显存 / Low VRAM</option>
          <option value="t2v">T2V LoRA 标准 / Standard</option>
          <option value="i2v">I2V LoRA</option>
          <option value="v2v_ic_lora">V2V IC-LoRA</option>
          <option value="a2v">A2V LoRA</option>
          <option value="v2a">V2A LoRA</option>
          <option value="av2av_ic_lora">AV2AV IC-LoRA</option>
          <option value="video_extend">视频扩展 / Video Extend</option>
          <option value="video_inpainting">视频修复 / Video Inpainting</option>
          <option value="video_outpainting">视频外扩 / Video Outpainting</option>
          <option value="t2a">T2A LoRA</option>
          <option value="a2a_ic_lora">A2A IC-LoRA</option>
        </select>

        <label>运行名称 / Run Name</label>
        <input name="run_name" placeholder="my-ltx-lora">

        <label>基础模型 .safetensors / Base Model Path</label>
        <input name="model_path" value="./models/LTX-2.3/ltx-2.3-22b-dev.safetensors">

        <label>Gemma 文本编码器目录 / Gemma Text Encoder Path</label>
        <input name="text_encoder_path" value="./models/gemma-3-12b-it-qat-q4_0-unquantized">

        <label>预处理数据目录 / Preprocessed Data Root</label>
        <input name="preprocessed_data_root" value="./data/precomputed">

        <div class="row">
          <div><label>训练步数 / Steps</label><input name="steps" type="number" value="2000"></div>
          <div><label>学习率 / Learning Rate</label><input name="learning_rate" value="0.0001"></div>
        </div>
        <div class="triple">
          <div><label>Batch</label><input name="batch_size" type="number" value="1"></div>
          <div><label>梯度累积 / Grad Accum</label><input name="gradient_accumulation_steps" type="number" value="1"></div>
          <div><label>LoRA Rank</label><input name="rank" type="number" value="16"></div>
        </div>
        <div class="row">
          <div><label>量化 / Quantization</label><select name="quantization"><option value="int8-quanto">INT8 Quanto</option><option value="">None</option><option value="int4-quanto">INT4 Quanto</option><option value="fp8-quanto">FP8 Quanto</option></select></div>
          <div><label>精度 / Precision</label><select name="mixed_precision_mode"><option value="bf16">bf16</option><option value="fp16">fp16</option><option value="no">fp32</option></select></div>
        </div>
        <div class="triple">
          <div><label>宽 / Width</label><input name="video_width" type="number" value="576"></div>
          <div><label>高 / Height</label><input name="video_height" type="number" value="576"></div>
          <div><label>帧 / Frames</label><input name="video_frames" type="number" value="49"></div>
        </div>
        <label>验证提示词 / Validation Prompt</label>
        <textarea name="validation_prompt">A cinematic close-up video with consistent character identity, natural motion, clean lighting, and synchronized ambient audio.</textarea>
        <div class="actions">
          <button type="button" onclick="generateConfig()">生成配置 / Generate</button>
          <button type="button" onclick="startTrain()">开始训练 / Start</button>
          <button type="button" class="danger" onclick="stopTrain()">停止 / Stop</button>
          <button type="button" class="secondary" onclick="refresh()">刷新 / Refresh</button>
        </div>
      </form>
    </section>
    <div class="panel">
      <h2>状态与日志 / Status & Logs</h2>
      <div class="status">
        <div id="gpu"></div>
        <div id="run"></div>
      </div>
      <pre id="log">等待操作 / Waiting...</pre>
    </div>
  </main>
<script>
function values() {
  const form = new FormData(document.getElementById('form'));
  return Object.fromEntries(form.entries());
}
async function api(path, body) {
  const res = await fetch(path, {method:'POST', headers:{'content-type':'application/json'}, body: JSON.stringify(body || {})});
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || res.statusText);
  return data;
}
async function generateConfig() { try { const r = await api('/api/config', values()); await refresh(); alert('配置已生成 / Config generated: ' + r.config_path); } catch(e) { alert(e.message); } }
async function startTrain() { try { await api('/api/start', values()); await refresh(); } catch(e) { alert(e.message); } }
async function stopTrain() { try { await api('/api/stop', {}); await refresh(); } catch(e) { alert(e.message); } }
async function refresh() {
  const s = await (await fetch('/api/status')).json();
  document.getElementById('running').textContent = s.running ? '训练中 / Running' : '空闲 / Idle';
  document.getElementById('gpu').textContent = 'GPU: ' + s.gpu;
  document.getElementById('run').textContent = s.current_run && s.current_run.run_name ? ('Run: ' + s.current_run.run_name + ' | PID: ' + (s.current_run.pid || '-')) : 'Run: -';
  if (s.current_run && s.current_run.log_path) {
    const log = await (await fetch('/api/log?path=' + encodeURIComponent(s.current_run.log_path))).text();
    document.getElementById('log').textContent = log || '日志为空 / Empty log';
  }
}
setInterval(refresh, 4000);
refresh();
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        if parsed.path == "/":
            _send(self, HTTPStatus.OK, HTML.encode("utf-8"), "text/html")
        elif parsed.path == "/api/status":
            _send(self, HTTPStatus.OK, status_payload())
        elif parsed.path == "/api/log":
            qs = parse_qs(parsed.query)
            path = Path(qs.get("path", [""])[0])
            try:
                resolved = path.resolve()
                if not str(resolved).startswith(str(ROOT)):
                    raise ValueError("log path outside repository")
                text = resolved.read_text(encoding="utf-8", errors="replace")[-30000:] if resolved.exists() else ""
                _send(self, HTTPStatus.OK, text.encode("utf-8"), "text/plain")
            except Exception as e:
                _send(self, HTTPStatus.BAD_REQUEST, {"error": str(e)})
        else:
            _send(self, HTTPStatus.NOT_FOUND, {"error": "not found"})

    def do_POST(self) -> None:
        try:
            payload = _read_json(self)
            if self.path == "/api/config":
                _send(self, HTTPStatus.OK, create_config(payload))
            elif self.path == "/api/start":
                _send(self, HTTPStatus.OK, start_training(payload))
            elif self.path == "/api/stop":
                _send(self, HTTPStatus.OK, stop_training())
            else:
                _send(self, HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as e:
            _send(self, HTTPStatus.BAD_REQUEST, {"error": str(e)})


def main() -> None:
    host = os.environ.get("LTX_UI_HOST", "0.0.0.0")
    port = int(os.environ.get("LTX_UI_PORT", "7860"))
    print(f"LTX Trainer UI: http://{host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    main()
