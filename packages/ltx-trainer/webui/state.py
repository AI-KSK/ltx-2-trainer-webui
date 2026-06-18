from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TRAINER_DIR = ROOT / "packages" / "ltx-trainer"
WEBUI_DATA = TRAINER_DIR / "webui_data"
PYTHON = ROOT / ".venv" / "bin" / "python"


@dataclass
class AppState:
    root: Path = ROOT
    trainer_dir: Path = TRAINER_DIR
    webui_data: Path = WEBUI_DATA
    model_path: Path = ROOT / "models" / "LTX-2.3" / "ltx-2.3-22b-dev.safetensors"
    text_encoder_path: Path = ROOT / "models" / "gemma-3-12b-it-qat-q4_0-unquantized"
    current_dataset: Path | None = None
    captions_confirmed: bool = False
    mode_id: str = "t2v_lora_low_vram"
    notes: list[str] = field(default_factory=list)

