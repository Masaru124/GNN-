"""Run a JSON matrix of round-2 runs sequentially (one GPU job at a time).

Usage: python scripts/round2/run_matrix.py scratch/r2/matrices/item2.json

The matrix file is {"runs": [{"name", "cmd", "cwd", "cap_seconds", "env"?}], "env"?, "out_dir"?}.
Per-run status is appended to <out_dir>/status.json after every run, so an interrupted
session can be resumed (a run with exit_code 0 is skipped).
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path


def main() -> None:
    matrix_path = Path(sys.argv[1])
    matrix = json.loads(matrix_path.read_text(encoding="utf-8"))
    out_dir = Path(matrix.get("out_dir", "scratch/r2"))
    logs = out_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    status_path = out_dir / "status.json"
    status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.exists() else {}

    for run in matrix["runs"]:
        name = run["name"]
        if status.get(name, {}).get("exit_code") == 0:
            print(f"[matrix] skip {name} (already exit 0)", flush=True)
            continue
        log_path = logs / f"{name}.log"
        env = {**os.environ, **matrix.get("env", {}), **run.get("env", {})}
        cap = int(run.get("cap_seconds", 6 * 3600))
        print(f"[matrix] {name} start {time.strftime('%Y-%m-%d %H:%M:%S')} cap={cap}s", flush=True)
        t0 = time.time()
        with log_path.open("w", encoding="utf-8") as log_fh:
            try:
                proc = subprocess.run(
                    run["cmd"],
                    cwd=run.get("cwd"),
                    env=env,
                    stdout=log_fh,
                    stderr=subprocess.STDOUT,
                    timeout=cap,
                )
                code = proc.returncode
            except subprocess.TimeoutExpired:
                code = -9
        status[name] = {
            "exit_code": code,
            "seconds": round(time.time() - t0, 1),
            "log": str(log_path),
            "cmd": run["cmd"],
            "finished": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        status_path.write_text(json.dumps(status, indent=2), encoding="utf-8")
        print(f"[matrix] {name} exit={code} seconds={status[name]['seconds']}", flush=True)


if __name__ == "__main__":
    main()
