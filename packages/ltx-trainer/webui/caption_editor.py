from __future__ import annotations

import re
from typing import Any


THINK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)


def clean_caption(text: str) -> str:
    text = THINK_RE.sub("", text)
    text = text.replace("```", "").replace("tags:", "")
    return " ".join(text.split()).strip()


def clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    for row in rows:
        if "caption" in row:
            row["caption"] = clean_caption(str(row["caption"]))
    return rows


def replace_caption(rows: list[dict[str, Any]], find: str, repl: str) -> int:
    count = 0
    for row in rows:
        cap = str(row.get("caption", ""))
        if find in cap:
            row["caption"] = cap.replace(find, repl)
            count += 1
    return count

