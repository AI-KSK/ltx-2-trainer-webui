from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .caption_editor import clean_rows, replace_caption
from .caption_engine import CaptionerService, caption_command, gemini_available, serve_captioner_command, test_vllm
from .caption_presets import PRESETS, get_preset
from .config_engine import TARGET_MODULE_PRESETS, generate_config
from .config_validator import validate_config_file
from .dataset_builder import read_dataset, scan_dataset, snapshot_dataset, write_dataset
from .dataset_validator import validate_dataset, validate_precomputed, validate_resolution_buckets
from .gpu_guard import GpuGuard
from .job_manager import JobManager
from .mode_registry import build_registry
from .output_manager import create_run_bundle, list_outputs
from .preprocess_engine import compute_reference_command, decode_latents_command, process_dataset_command, split_scenes_command
from .state import AppState, PYTHON


STATE = AppState()
GPU = GpuGuard()
JOBS = JobManager(gpu_guard=GPU)
CAPTIONER = CaptionerService(gpu_guard=GPU)
REGISTRY = build_registry(STATE.trainer_dir)
DATASET_ROWS: list[dict[str, Any]] = []
DATASET_BASE: Path | None = None


def _json(handler: BaseHTTPRequestHandler, status: int, payload: Any) -> None:
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("content-type", "application/json; charset=utf-8")
    handler.send_header("content-length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _text(handler: BaseHTTPRequestHandler, status: int, payload: str, ctype: str = "text/plain") -> None:
    data = payload.encode("utf-8")
    handler.send_response(status)
    handler.send_header("content-type", f"{ctype}; charset=utf-8")
    handler.send_header("content-length", str(len(data)))
    handler.end_headers()
    handler.wfile.write(data)


def _read_body(handler: BaseHTTPRequestHandler) -> dict[str, Any]:
    n = int(handler.headers.get("content-length", "0"))
    raw = handler.rfile.read(n) if n else b"{}"
    return json.loads(raw.decode("utf-8") or "{}")


def environment_status() -> dict[str, Any]:
    def version(argv: list[str]) -> str:
        candidates = [argv]
        if argv and argv[0] == "uv":
            candidates.append(["/usr/local/miniconda3/envs/py312/bin/uv", *argv[1:]])
            candidates.append([str(STATE.root / ".venv" / "bin" / "uv"), *argv[1:]])
        for candidate in candidates:
            if not candidate[0] or (candidate[0].startswith("/") and not Path(candidate[0]).exists()):
                continue
            try:
                p = subprocess.run(candidate, text=True, capture_output=True)
                if p.returncode == 0 and (p.stdout or p.stderr):
                    return (p.stdout or p.stderr).strip().splitlines()[0]
            except FileNotFoundError:
                continue
        return "missing"

    def version_old(argv: list[str]) -> str:
        try:
            p = subprocess.run(argv, text=True, capture_output=True)
            return (p.stdout or p.stderr).strip().splitlines()[0] if p.returncode == 0 and (p.stdout or p.stderr) else "missing"
        except FileNotFoundError:
            return "missing"

    scripts = ["caption_videos.py", "serve_captioner.py", "process_dataset.py", "train.py", "split_scenes.py", "compute_reference.py", "decode_latents.py"]
    return {
        "python": sys.version.split()[0],
        "uv": version(["uv", "--version"]),
        "torch": subprocess.run([str(PYTHON), "-c", "import torch; print(torch.__version__)"], text=True, capture_output=True).stdout.strip(),
        "cuda_gpu": GPU.query(),
        "ffmpeg": version_old(["ffmpeg", "-version"]),
        "ffprobe": version_old(["ffprobe", "-version"]),
        "model_exists": STATE.model_path.exists() and STATE.model_path.suffix == ".safetensors",
        "model_path": str(STATE.model_path),
        "text_encoder_exists": STATE.text_encoder_path.is_dir(),
        "text_encoder_path": str(STATE.text_encoder_path),
        "configs_count": len(list((STATE.trainer_dir / "configs").glob("*.yaml"))),
        "scripts": {s: (STATE.trainer_dir / "scripts" / s).exists() for s in scripts},
        "captioner": "Local Qwen server running" if CAPTIONER.running() else ("Gemini available" if gemini_available() else "Manual only"),
        "low_vram_note": "32GB 默认启用 low VRAM、INT8 Quanto、bf16、batch_size=1、gradient checkpointing。",
    }


def create_config_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    mode = REGISTRY[payload.get("mode") or STATE.mode_id]
    out = generate_config(STATE.trainer_dir, STATE.root, STATE.webui_data / "generated_configs", mode, payload)
    return out


def train_from_payload(payload: dict[str, Any]) -> dict[str, Any]:
    mode = REGISTRY[payload.get("mode") or STATE.mode_id]
    gpu_info = GPU.query()
    if mode.mode_id == "full_finetune_t2v_experimental":
        if not payload.get("full_ack"):
            return {"ok": False, "error": "full fine-tuning is locked until the high-VRAM acknowledgement is checked"}
        if gpu_info.get("low_vram"):
            return {"ok": False, "error": "32GB GPU can generate full fine-tune configs only; training is blocked by default"}
    config_info = create_config_from_payload(payload)
    if not config_info["validation"]["ok"]:
        return {"ok": False, "error": "config validation failed", "details": config_info["validation"]}
    if payload.get("require_dataset_confirmed", True) and not STATE.captions_confirmed:
        return {"ok": False, "error": "captions must be confirmed before training"}
    if STATE.current_dataset and STATE.current_dataset.exists():
        rows = read_dataset(STATE.current_dataset)
        dataset_check = validate_dataset(rows, mode, STATE.current_dataset.parent)
        if not dataset_check["ok"]:
            return {"ok": False, "error": "dataset validation failed", "details": dataset_check}
    missing_validation = _missing_validation_inputs(mode, payload)
    if missing_validation:
        return {"ok": False, "error": "validation condition missing file", "details": missing_validation}
    pre_root = Path(config_info["config"]["data"]["preprocessed_data_root"])
    cache = validate_precomputed(pre_root, mode)
    if not cache["ok"]:
        return {"ok": False, "error": "precomputed cache missing", "details": cache}
    snapshot_dir = _snapshot_run(config_info, mode.mode_id, payload)
    argv = [str(PYTHON), "scripts/train.py", config_info["path"]]
    if payload.get("accelerate") and int(payload.get("num_processes") or 1) > 1:
        argv = [str(PYTHON), "-m", "accelerate.commands.launch", "--num_processes", str(payload["num_processes"]), "scripts/train.py", config_info["path"]]
    job = JOBS.run_command("train", config_info["run_name"], argv, "TRAINING", gpu=True, payload={"config": config_info["path"], "mode": mode.mode_id, "snapshot": str(snapshot_dir)})
    return {"ok": True, "config": config_info, "job": job}


def _snapshot_run(config_info: dict[str, Any], mode_id: str, payload: dict[str, Any]) -> Path:
    snapshot_dir = STATE.webui_data / "run_snapshots" / config_info["run_name"]
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(config_info["path"], snapshot_dir / Path(config_info["path"]).name)
    dataset_value = payload.get("dataset_path")
    dataset_path = STATE.current_dataset or (Path(dataset_value) if dataset_value else None)
    if dataset_path and dataset_path.is_file():
        shutil.copy2(dataset_path, snapshot_dir / dataset_path.name)
    metadata = {
        "run_name": config_info["run_name"],
        "mode": mode_id,
        "created_at": time.time(),
        "output_dir": config_info["config"].get("output_dir"),
        "config_snapshot": str(snapshot_dir / Path(config_info["path"]).name),
        "dataset_snapshot": str(snapshot_dir / dataset_path.name) if dataset_path and dataset_path.is_file() else "",
        "trigger_word": payload.get("lora_trigger", ""),
    }
    (snapshot_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8")
    return snapshot_dir


def _missing_validation_inputs(mode, payload: dict[str, Any]) -> list[str]:
    if payload.get("disable_validation_condition_checks"):
        return []
    missing: list[str] = []
    schema = set(mode.validation_schema)
    if "first_frame" in schema and not payload.get("first_frame_path"):
        missing.append("first_frame_path")
    if "prefix" in schema and not (payload.get("prefix_video") or payload.get("prefix_audio")):
        missing.append("prefix_video or prefix_audio")
    if "suffix" in schema and not (payload.get("suffix_video") or payload.get("suffix_audio")):
        missing.append("suffix_video or suffix_audio")
    if "spatial_crop" in schema and not payload.get("spatial_crop_video"):
        missing.append("spatial_crop_video")
    if "mask" in schema and not ((payload.get("mask_video") and payload.get("video_mask_path")) or (payload.get("mask_audio") and payload.get("audio_mask_path"))):
        missing.append("mask media and mask file")
    if "reference" in schema and not (payload.get("reference_video") or payload.get("reference_audio")):
        missing.append("reference_video or reference_audio")
    if "audio_to_video" in schema and not payload.get("validation_audio"):
        missing.append("validation_audio")
    if "video_to_audio" in schema and not payload.get("validation_video"):
        missing.append("validation_video")
    return missing


HTML = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>LTX-2 Trainer 调度器</title>
<style>
body{margin:0;font-family:system-ui,-apple-system,Segoe UI,sans-serif;background:#f6f7f9;color:#17202a}header{display:flex;justify-content:space-between;padding:14px 18px;background:#fff;border-bottom:1px solid #d8dde5}h1{font-size:20px;margin:0}.tabs{display:flex;gap:4px;padding:10px 14px;background:#eef1f5;overflow:auto}.tabs button{background:#fff;color:#17202a;border:1px solid #d8dde5;border-radius:6px;padding:8px 10px}.tabs button.active{background:#0f766e;color:#fff}.tab{display:none;max-width:1400px;margin:0 auto;padding:16px}.tab.active{display:block}.grid{display:grid;grid-template-columns:420px 1fr;gap:14px}.panel{background:#fff;border:1px solid #d8dde5;border-radius:8px;padding:14px}label{display:block;margin-top:10px;color:#5d6875;font-size:13px}input,select,textarea{width:100%;box-sizing:border-box;border:1px solid #d8dde5;border-radius:6px;padding:8px;font:inherit}textarea{min-height:86px}button{border:0;border-radius:6px;background:#0f766e;color:#fff;padding:8px 10px;margin:4px 4px 4px 0;cursor:pointer}.secondary{background:#fff;color:#17202a;border:1px solid #d8dde5}.danger{background:#b42318}pre{background:#101820;color:#d8f3dc;border-radius:8px;padding:12px;min-height:220px;max-height:58vh;overflow:auto;font-size:12px;white-space:pre-wrap}.row{display:grid;grid-template-columns:1fr 1fr;gap:8px}.triple{display:grid;grid-template-columns:1fr 1fr 1fr;gap:8px}table{width:100%;border-collapse:collapse;font-size:12px}td,th{border-bottom:1px solid #e5e8ee;text-align:left;padding:6px;vertical-align:top}.badge{display:inline-block;border:1px solid #d8dde5;background:#fff;border-radius:999px;padding:3px 8px;color:#5d6875;font-size:12px}@media(max-width:900px){.grid,.row,.triple{grid-template-columns:1fr}}
</style>
</head>
<body>
<header><h1>LTX-2 Trainer 全功能训练调度器</h1><span class="badge" id="topStatus">loading</span></header>
<div class="tabs" id="tabs"></div>
<main>
<section class="tab active" id="env"><div class="grid"><div class="panel"><h3>环境 / Environment</h3><button onclick="loadEnv()">刷新检测</button><button class="secondary" onclick="loadModes()">刷新模式</button></div><div class="panel"><pre id="envOut"></pre></div></div></section>
<section class="tab" id="dataset"><div class="grid"><div class="panel"><h3>数据集 / Dataset</h3><label>原始数据目录</label><input id="rawDir" value="/workspace/proxy/LTX-2/datasets"><button onclick="scanDataset()">扫描目录</button><label>导入 dataset 文件</label><input id="datasetPath" value="/workspace/proxy/LTX-2/data/dataset.json"><button onclick="importDataset()">导入</button><button onclick="exportDataset()">导出 JSON</button><button onclick="validateDataset()">校验</button><button onclick="confirmCaptions()">Confirm Captions</button><label>批量替换 caption</label><input id="findText" placeholder="find"><input id="replaceText" placeholder="replace"><button onclick="replaceCaption()">替换</button><button onclick="cleanCaptions()">清理 thinking/markdown</button></div><div class="panel"><div id="datasetTable"></div><pre id="datasetOut"></pre></div></div></section>
<section class="tab" id="caption"><div class="grid"><div class="panel"><h3>打标 / Caption</h3><label>Backend</label><select id="captionBackend"><option>qwen_omni_local</option><option>qwen_omni_remote_vllm</option><option>gemini_flash</option><option>manual_import</option></select><label>Preset</label><select id="captionPreset"></select><label>vLLM URL</label><input id="vllmUrl" value="http://127.0.0.1:8001/v1"><label>Gemini workers</label><input id="geminiWorkers" type="number" value="3"><label>自定义 instruction</label><textarea id="captionInstruction"></textarea><button onclick="captionerPrintCmd()">预览 Qwen 命令</button><button onclick="captionerStart()">启动本地 captioner</button><button class="danger" onclick="captionerStop()">停止 captioner</button><button onclick="testVllm()">测试 vLLM</button><button onclick="runCaption()">开始打标</button></div><div class="panel"><pre id="captionOut"></pre></div></div></section>
<section class="tab" id="mode"><div class="grid"><div class="panel"><h3>模式预设 / Training Mode</h3><label>Mode</label><select id="modeSelect" onchange="showMode()"></select><label><input type="checkbox" id="fullAck"> I understand full fine-tuning needs multi-GPU high VRAM</label></div><div class="panel"><pre id="modeOut"></pre></div></div></section>
<section class="tab" id="preprocess"><div class="grid"><div class="panel"><h3>预处理 / Preprocess</h3><label>dataset path</label><input id="prepDataset" value="/workspace/proxy/LTX-2/data/dataset.json"><label>resolution buckets</label><input id="resolutionBuckets" value="576x576x49"><label>precomputed output</label><input id="precomputedRoot" value="/workspace/proxy/LTX-2/data/precomputed"><label>LoRA Trigger</label><input id="loraTrigger"><label><input type="checkbox" id="overwritePrep"> overwrite</label><label><input type="checkbox" id="decodePrep"> decode verify</label><label><input type="checkbox" id="skipAudio"> skip audio</label><button onclick="validateBuckets()">校验 bucket</button><button onclick="runProcessDataset()">启动 process_dataset</button><button onclick="runDecode()">decode_latents verification</button></div><div class="panel"><pre id="preprocessOut"></pre></div></div></section>
<section class="tab" id="train"><div class="grid"><div class="panel"><h3>训练 / Train</h3><label>run name</label><input id="runName" value="ltx-run"><label>model path</label><input id="modelPath" value="/workspace/proxy/LTX-2/models/LTX-2.3/ltx-2.3-22b-dev.safetensors"><label>Gemma path</label><input id="textEncoderPath" value="/workspace/proxy/LTX-2/models/gemma-3-12b-it-qat-q4_0-unquantized"><label>training mode</label><select id="trainingMode"><option>lora</option><option>full</option></select><div class="triple"><div><label>steps</label><input id="steps" value="2000"></div><div><label>lr</label><input id="lr" value="0.0001"></div><div><label>batch</label><input id="batch" value="1"></div></div><div class="triple"><div><label>rank</label><input id="rank" value="16"></div><div><label>alpha</label><input id="alpha" value="16"></div><div><label>dropout</label><input id="dropout" value="0.0"></div></div><div class="row"><div><label>quantization</label><select id="quantization"><option value="int8-quanto">int8-quanto</option><option value="">none</option><option>int4-quanto</option><option>int2-quanto</option><option>fp8-quanto</option><option>fp8uz-quanto</option></select></div><div><label>precision</label><select id="precision"><option>bf16</option><option>fp16</option><option>no</option></select></div></div><label>target modules preset</label><select id="targetPreset"></select><label>Validation Prompt</label><textarea id="valPrompt">A clean validation video with coherent motion and consistent lighting.</textarea><label>first_frame image/video</label><input id="firstFramePath"><label>prefix video / audio</label><input id="prefixVideo" placeholder="prefix video"><input id="prefixAudio" placeholder="prefix audio"><label>suffix video / audio</label><input id="suffixVideo" placeholder="suffix video"><input id="suffixAudio" placeholder="suffix audio"><label>reference video / audio</label><input id="referenceVideo" placeholder="reference video"><input id="referenceAudio" placeholder="reference audio"><label>mask video/audio + mask file</label><input id="maskVideo" placeholder="masked source video"><input id="maskAudio" placeholder="masked source audio"><input id="videoMaskPath" placeholder="video mask"><input id="audioMaskPath" placeholder="audio mask"><label>spatial crop video + y1,x1,y2,x2</label><input id="spatialCropVideo"><input id="spatialRegion" value="0,0,288,576"><label>A2V / V2A validation condition</label><input id="validationAudio" placeholder="validation audio"><input id="validationVideo" placeholder="validation video"><button onclick="generateConfig()">生成配置</button><button onclick="startTrain()">开始训练</button><button class="danger" onclick="stopCurrentJob()">停止当前任务</button></div><div class="panel"><pre id="trainOut"></pre></div></div></section>
<section class="tab" id="outputs"><div class="grid"><div class="panel"><h3>结果 / Outputs</h3><button onclick="loadJobs()">刷新 jobs</button><button onclick="loadOutputs()">刷新 outputs</button><label>job id</label><input id="jobId"><button onclick="tailJob()">查看日志</button></div><div class="panel"><pre id="outputsOut"></pre></div></div></section>
</main>
<script>
const tabDefs=[['env','环境'],['dataset','数据集'],['caption','打标'],['mode','模式预设'],['preprocess','预处理'],['train','训练'],['outputs','结果']];
let currentJob=null;let modes={};let datasetRows=[];
function initTabs(){document.getElementById('tabs').innerHTML=tabDefs.map((t,i)=>`<button class="${i?'':'active'}" onclick="tab('${t[0]}',this)">${t[1]}</button>`).join('')}
function tab(id,b){document.querySelectorAll('.tab').forEach(x=>x.classList.remove('active'));document.getElementById(id).classList.add('active');document.querySelectorAll('.tabs button').forEach(x=>x.classList.remove('active'));b.classList.add('active')}
async function api(path,body){let r=await fetch(path,{method:'POST',headers:{'content-type':'application/json'},body:JSON.stringify(body||{})});let d=await r.json();if(!r.ok)throw new Error(d.error||r.statusText);return d}
async function get(path){return await (await fetch(path)).json()}
function out(id,x){document.getElementById(id).textContent=typeof x==='string'?x:JSON.stringify(x,null,2)}
async function loadEnv(){out('envOut',await get('/api/environment'));let s=await get('/api/status');document.getElementById('topStatus').textContent=s.gpu}
async function loadModes(){modes=await get('/api/modes');for(const id of ['modeSelect'])document.getElementById(id).innerHTML=Object.values(modes).map(m=>`<option value="${m.mode_id}">${m.display_name}</option>`).join('');document.getElementById('captionPreset').innerHTML=Object.keys(await get('/api/caption-presets')).map(k=>`<option>${k}</option>`).join('');document.getElementById('targetPreset').innerHTML=Object.keys(await get('/api/target-presets')).map(k=>`<option>${k}</option>`).join('');showMode()}
function selectedMode(){return document.getElementById('modeSelect').value||'t2v_lora_low_vram'}
function showMode(){let m=modes[selectedMode()];out('modeOut',m||{})}
function renderDataset(){let rows=datasetRows.slice(0,80);let cols=['sample_id','video','audio','caption','reference_video','reference_audio','video_mask','audio_mask','width','height','fps','frames','duration','has_audio','validation_status'];document.getElementById('datasetTable').innerHTML='<table><thead><tr>'+cols.map(c=>`<th>${c}</th>`).join('')+'</tr></thead><tbody>'+rows.map((r,i)=>'<tr>'+cols.map(c=>`<td contenteditable onblur="datasetRows[${i}]['${c}']=this.textContent">${r[c]??''}</td>`).join('')+'</tr>').join('')+'</tbody></table>'}
async function scanDataset(){let d=await api('/api/dataset/scan',{raw_dir:rawDir.value});datasetRows=d.rows;renderDataset();out('datasetOut',d)}
async function importDataset(){let d=await api('/api/dataset/import',{path:datasetPath.value});datasetRows=d.rows;renderDataset();out('datasetOut',d)}
async function exportDataset(){let d=await api('/api/dataset/export',{path:datasetPath.value,rows:datasetRows});out('datasetOut',d)}
async function validateDataset(){out('datasetOut',await api('/api/dataset/validate',{rows:datasetRows,mode:selectedMode(),base_dir:rawDir.value}))}
async function confirmCaptions(){out('datasetOut',await api('/api/dataset/confirm',{rows:datasetRows,path:datasetPath.value}))}
async function replaceCaption(){let d=await api('/api/dataset/replace',{rows:datasetRows,find:findText.value,replace:replaceText.value});datasetRows=d.rows;renderDataset();out('datasetOut',d)}
async function cleanCaptions(){let d=await api('/api/dataset/clean',{rows:datasetRows});datasetRows=d.rows;renderDataset();out('datasetOut',d)}
async function captionerPrintCmd(){out('captionOut',await api('/api/captioner/print-cmd',{quantization:'fp8'}))}
async function captionerStart(){out('captionOut',await api('/api/captioner/start',{quantization:'fp8',hf_home:'/workspace/proxy/LTX-2/cache/huggingface'}))}
async function captionerStop(){out('captionOut',await api('/api/captioner/stop',{}))}
async function testVllm(){out('captionOut',await api('/api/caption/test-vllm',{url:vllmUrl.value}))}
async function runCaption(){let d=await api('/api/caption/run',{input_path:rawDir.value,output_path:datasetPath.value,backend:captionBackend.value,preset_id:captionPreset.value,vllm_url:vllmUrl.value,num_workers:geminiWorkers.value});currentJob=d.job.job_id;jobId.value=currentJob;out('captionOut',d)}
function trainPayload(){return {mode:selectedMode(),run_name:runName.value,model_path:modelPath.value,text_encoder_path:textEncoderPath.value,preprocessed_data_root:precomputedRoot.value,training_mode:trainingMode.value,steps:steps.value,learning_rate:lr.value,batch_size:batch.value,rank:rank.value,alpha:alpha.value,dropout:dropout.value,quantization:quantization.value,mixed_precision_mode:precision.value,target_modules_preset:targetPreset.value,validation_prompt:valPrompt.value,video_width:576,video_height:576,video_frames:49,require_dataset_confirmed:true,full_ack:fullAck.checked,first_frame_path:firstFramePath.value,prefix_video:prefixVideo.value,prefix_audio:prefixAudio.value,suffix_video:suffixVideo.value,suffix_audio:suffixAudio.value,reference_video:referenceVideo.value,reference_audio:referenceAudio.value,mask_video:maskVideo.value,mask_audio:maskAudio.value,video_mask_path:videoMaskPath.value,audio_mask_path:audioMaskPath.value,spatial_crop_video:spatialCropVideo.value,spatial_region:spatialRegion.value,validation_audio:validationAudio.value,validation_video:validationVideo.value}}
async function generateConfig(){out('trainOut',await api('/api/config',trainPayload()))}
async function startTrain(){let d=await api('/api/start',trainPayload());currentJob=d.job?.job_id;jobId.value=currentJob||'';out('trainOut',d)}
async function stopCurrentJob(){let id=jobId.value||currentJob;out('trainOut',await api('/api/job/stop',{job_id:id}))}
async function validateBuckets(){out('preprocessOut',await api('/api/preprocess/validate-buckets',{resolution_buckets:resolutionBuckets.value}))}
async function runProcessDataset(){let d=await api('/api/preprocess/process-dataset',{dataset_path:prepDataset.value,resolution_buckets:resolutionBuckets.value,model_path:modelPath.value,text_encoder_path:textEncoderPath.value,output_dir:precomputedRoot.value,lora_trigger:loraTrigger.value,overwrite:overwritePrep.checked,decode:decodePrep.checked,skip_audio:skipAudio.checked});currentJob=d.job_id;jobId.value=currentJob;out('preprocessOut',d)}
async function runDecode(){let d=await api('/api/preprocess/decode',{latents_dir:precomputedRoot.value+'/latents',output_dir:'/workspace/proxy/LTX-2/packages/ltx-trainer/webui_data/decoded_samples',model_path:modelPath.value});currentJob=d.job_id;jobId.value=currentJob;out('preprocessOut',d)}
async function loadJobs(){out('outputsOut',await get('/api/jobs'))}
async function loadOutputs(){out('outputsOut',await get('/api/outputs'))}
async function tailJob(){let id=jobId.value||currentJob;let r=await fetch('/api/job/tail?job_id='+encodeURIComponent(id));document.getElementById('outputsOut').textContent=await r.text()}
setInterval(async()=>{if(currentJob){let r=await fetch('/api/job/tail?job_id='+encodeURIComponent(currentJob));let t=await r.text(); if(t) {let active=document.querySelector('.tab.active').id; let id=active==='train'?'trainOut':active==='preprocess'?'preprocessOut':active==='caption'?'captionOut':'outputsOut'; document.getElementById(id).textContent=t;}}},4000)
initTabs();loadModes();loadEnv();
</script>
</body></html>"""


class Handler(BaseHTTPRequestHandler):
    def do_GET(self) -> None:
        parsed = urlparse(self.path)
        try:
            if parsed.path == "/":
                _text(self, HTTPStatus.OK, HTML, "text/html")
            elif parsed.path == "/api/environment":
                _json(self, HTTPStatus.OK, environment_status())
            elif parsed.path == "/api/status":
                g = GPU.query()
                _json(self, HTTPStatus.OK, {"running": any(c.process and c.process.poll() is None for c in JOBS.commands.values()), "current_run": {}, "gpu": f"{g.get('name')} {g.get('used_mb')}/{g.get('total_mb')} MiB"})
            elif parsed.path == "/api/modes":
                _json(self, HTTPStatus.OK, {k: v.to_dict() for k, v in REGISTRY.items()})
            elif parsed.path == "/api/caption-presets":
                _json(self, HTTPStatus.OK, PRESETS)
            elif parsed.path == "/api/target-presets":
                _json(self, HTTPStatus.OK, TARGET_MODULE_PRESETS)
            elif parsed.path == "/api/jobs":
                _json(self, HTTPStatus.OK, JOBS.list_jobs())
            elif parsed.path == "/api/outputs":
                _json(self, HTTPStatus.OK, list_outputs(STATE.root / "outputs", STATE.webui_data / "run_snapshots"))
            elif parsed.path == "/api/job/tail":
                job_id = parse_qs(parsed.query).get("job_id", [""])[0]
                _text(self, HTTPStatus.OK, JOBS.tail(job_id))
            else:
                _json(self, HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as e:
            _json(self, HTTPStatus.BAD_REQUEST, {"error": str(e)})

    def do_POST(self) -> None:
        global DATASET_ROWS, DATASET_BASE
        try:
            p = _read_body(self)
            path = urlparse(self.path).path
            if path == "/api/config":
                _json(self, HTTPStatus.OK, create_config_from_payload(p))
            elif path == "/api/start":
                _json(self, HTTPStatus.OK, train_from_payload(p))
            elif path == "/api/stop":
                job_id = p.get("job_id") or next(iter(JOBS.commands), "")
                _json(self, HTTPStatus.OK, JOBS.stop(job_id))
            elif path == "/api/job/stop":
                _json(self, HTTPStatus.OK, JOBS.stop(p["job_id"]))
            elif path == "/api/dataset/scan":
                DATASET_BASE = Path(p["raw_dir"]).resolve()
                DATASET_ROWS = scan_dataset(DATASET_BASE)
                out = snapshot_dataset(DATASET_ROWS, STATE.webui_data / "generated_datasets", "scan")
                _json(self, HTTPStatus.OK, {"rows": DATASET_ROWS, "snapshot": str(out)})
            elif path == "/api/dataset/import":
                DATASET_BASE = Path(p["path"]).resolve().parent
                DATASET_ROWS = read_dataset(Path(p["path"]))
                _json(self, HTTPStatus.OK, {"rows": DATASET_ROWS, "count": len(DATASET_ROWS)})
            elif path == "/api/dataset/export":
                DATASET_ROWS = p.get("rows", DATASET_ROWS)
                target = Path(p["path"])
                write_dataset(DATASET_ROWS, target)
                _json(self, HTTPStatus.OK, {"ok": True, "path": str(target), "count": len(DATASET_ROWS)})
            elif path == "/api/dataset/validate":
                mode = REGISTRY[p.get("mode") or STATE.mode_id]
                rows = p.get("rows", DATASET_ROWS)
                base = Path(p.get("base_dir") or DATASET_BASE or ".")
                _json(self, HTTPStatus.OK, validate_dataset(rows, mode, base))
            elif path == "/api/dataset/confirm":
                DATASET_ROWS = p.get("rows", DATASET_ROWS)
                target = Path(p.get("path") or STATE.webui_data / "generated_datasets" / "confirmed.json")
                write_dataset(DATASET_ROWS, target)
                STATE.current_dataset = target
                STATE.captions_confirmed = True
                snap = snapshot_dataset(DATASET_ROWS, STATE.webui_data / "generated_datasets", "confirmed")
                _json(self, HTTPStatus.OK, {"ok": True, "dataset": str(target), "snapshot": str(snap), "status": "CAPTION_REVIEW_CONFIRMED"})
            elif path == "/api/dataset/replace":
                rows = p.get("rows", DATASET_ROWS)
                count = replace_caption(rows, p.get("find", ""), p.get("replace", ""))
                DATASET_ROWS = rows
                _json(self, HTTPStatus.OK, {"rows": rows, "changed": count})
            elif path == "/api/dataset/clean":
                rows = clean_rows(p.get("rows", DATASET_ROWS))
                DATASET_ROWS = rows
                _json(self, HTTPStatus.OK, {"rows": rows})
            elif path == "/api/captioner/print-cmd":
                _json(self, HTTPStatus.OK, {"argv": serve_captioner_command(print_cmd=True, quantization=p.get("quantization", "fp8"))})
            elif path == "/api/captioner/start":
                CAPTIONER.start(STATE.webui_data / "logs" / "captioner.log", quantization=p.get("quantization", "fp8"), hf_home=p.get("hf_home"), host=p.get("host", "127.0.0.1"), port=int(p.get("port", 8001)))
                _json(self, HTTPStatus.OK, {"running": CAPTIONER.running()})
            elif path == "/api/captioner/stop":
                CAPTIONER.stop()
                _json(self, HTTPStatus.OK, {"running": CAPTIONER.running()})
            elif path == "/api/caption/test-vllm":
                _json(self, HTTPStatus.OK, test_vllm(p.get("url", "http://127.0.0.1:8001/v1")))
            elif path == "/api/caption/run":
                mode = REGISTRY[p.get("mode") or STATE.mode_id]
                argv = caption_command(Path(p["input_path"]), Path(p["output_path"]), backend=p.get("backend", "qwen_omni_local"), preset_id=p.get("preset_id") or mode.caption_preset_id, vllm_url=p.get("vllm_url", "http://127.0.0.1:8001/v1"), num_workers=int(p.get("num_workers") or 3), override=bool(p.get("override")))
                job = JOBS.run_command("caption", "caption", argv, "CAPTIONING", gpu=p.get("backend") == "qwen_omni_local", payload=p)
                _json(self, HTTPStatus.OK, {"job": job})
            elif path == "/api/preprocess/validate-buckets":
                _json(self, HTTPStatus.OK, {"errors": validate_resolution_buckets(p.get("resolution_buckets", ""))})
            elif path == "/api/preprocess/process-dataset":
                argv = process_dataset_command(Path(p["dataset_path"]), resolution_buckets=p["resolution_buckets"], model_path=Path(p["model_path"]), text_encoder_path=Path(p["text_encoder_path"]), output_dir=Path(p.get("output_dir")) if p.get("output_dir") else None, lora_trigger=p.get("lora_trigger"), overwrite=bool(p.get("overwrite")), decode=bool(p.get("decode")), skip_audio=bool(p.get("skip_audio")), audio_durations=p.get("audio_durations"), reference_downscale_factor=int(p.get("reference_downscale_factor") or 1), reference_temporal_scale_factor=int(p.get("reference_temporal_scale_factor") or 1), accelerate=bool(p.get("accelerate")), num_processes=int(p.get("num_processes") or 1))
                job = JOBS.run_command("preprocess", "preprocess", argv, "PREPROCESSING", gpu=True, payload=p)
                _json(self, HTTPStatus.OK, job)
            elif path == "/api/preprocess/decode":
                argv = decode_latents_command(Path(p["latents_dir"]), Path(p["output_dir"]), Path(p["model_path"]), with_audio=bool(p.get("with_audio")))
                job = JOBS.run_command("decode", "decode", argv, "DECODING_VERIFY", gpu=True, payload=p)
                _json(self, HTTPStatus.OK, job)
            elif path == "/api/preprocess/split":
                argv = split_scenes_command(Path(p["input_video"]), Path(p["output_dir"]), p.get("detector", "content"), p.get("threshold"), p.get("filter_shorter_than", "5s"), p.get("max_scenes"))
                job = JOBS.run_command("split", "split", argv, "SPLITTING_SCENES", gpu=False, payload=p)
                _json(self, HTTPStatus.OK, job)
            elif path == "/api/preprocess/reference":
                argv = compute_reference_command(Path(p["input_path"]), Path(p["dataset_path"]), override=bool(p.get("override")))
                job = JOBS.run_command("reference", "reference", argv, "REFERENCE_COMPUTING", gpu=True, payload=p)
                _json(self, HTTPStatus.OK, job)
            elif path == "/api/output/bundle":
                run_name = p["run_name"]
                files = [Path(x) for x in p.get("files", []) if x]
                if not files:
                    snap = STATE.webui_data / "run_snapshots" / run_name
                    files = [x for x in snap.glob("*") if x.is_file()] if snap.is_dir() else []
                bundle = create_run_bundle(run_name, STATE.webui_data / "run_snapshots" / "bundles", files)
                _json(self, HTTPStatus.OK, {"ok": True, "bundle": str(bundle), "files": [str(f) for f in files]})
            elif path == "/api/config/validate":
                _json(self, HTTPStatus.OK, validate_config_file(Path(p["path"])))
            else:
                _json(self, HTTPStatus.NOT_FOUND, {"error": "not found"})
        except Exception as e:
            _json(self, HTTPStatus.BAD_REQUEST, {"error": str(e)})


def run_server(host: str = "0.0.0.0", port: int = 7860) -> None:
    for d in [STATE.webui_data / "generated_configs", STATE.webui_data / "generated_datasets", STATE.webui_data / "logs", STATE.webui_data / "previews", STATE.webui_data / "decoded_samples", STATE.webui_data / "run_snapshots"]:
        d.mkdir(parents=True, exist_ok=True)
    print(f"LTX-2 Trainer WebUI: http://{host}:{port}", flush=True)
    ThreadingHTTPServer((host, port), Handler).serve_forever()
