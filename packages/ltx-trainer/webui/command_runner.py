from __future__ import annotations

import os
import signal
import subprocess
import threading
import time
from pathlib import Path
from typing import Callable


class RunningCommand:
    def __init__(self, argv: list[str], cwd: Path, env: dict[str, str], log_path: Path, on_exit: Callable[[int], None]):
        self.argv = argv
        self.cwd = cwd
        self.env = env
        self.log_path = log_path
        self.on_exit = on_exit
        self.process: subprocess.Popen[str] | None = None
        self.started_at = time.time()

    def start(self) -> None:
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        log = self.log_path.open("a", encoding="utf-8", buffering=1)
        log.write("$ " + " ".join(self.argv) + "\n")
        self.process = subprocess.Popen(
            self.argv,
            cwd=str(self.cwd),
            env=self.env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            start_new_session=True,
        )

        def pump() -> None:
            code = -1
            try:
                assert self.process is not None
                assert self.process.stdout is not None
                for line in self.process.stdout:
                    log.write(line)
                code = self.process.wait()
                log.write(f"\n[exit {code}]\n")
            finally:
                log.close()
                self.on_exit(code)

        threading.Thread(target=pump, daemon=True).start()

    def stop(self, timeout: float = 15.0) -> None:
        if self.process is None or self.process.poll() is not None:
            return
        os.killpg(self.process.pid, signal.SIGTERM)
        try:
            self.process.wait(timeout=timeout)
        except subprocess.TimeoutExpired:
            os.killpg(self.process.pid, signal.SIGKILL)

