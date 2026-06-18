from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from pydantic import ValidationError

from ltx_trainer.config import LtxTrainerConfig


def validate_config_dict(config: dict[str, Any]) -> dict[str, Any]:
    try:
        LtxTrainerConfig(**config)
        return {"ok": True, "errors": []}
    except ValidationError as e:
        errors = []
        for err in e.errors():
            errors.append({"field": ".".join(str(x) for x in err.get("loc", [])), "message": err.get("msg", "")})
        return {"ok": False, "errors": errors}
    except Exception as e:
        return {"ok": False, "errors": [{"field": "config", "message": str(e)}]}


def validate_config_file(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        data = yaml.safe_load(f)
    return validate_config_dict(data)

