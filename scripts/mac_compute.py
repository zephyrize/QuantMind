"""Single local CPU worker, supervised by launchd. No sockets or DB credentials."""

from __future__ import annotations

import fcntl
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import traceback
from datetime import date
from pathlib import Path

import psutil
from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from backend.shared import mac_compute as mac  # noqa: E402

STATE = ROOT / ".qm-mac"
QUEUE = STATE / "queue"
DATA = ROOT / "data/quantdb"
TEMPLATE = ROOT / "backend/services/engine/inference/templates/inference_parquet.py"
SETTINGS = dotenv_values(ROOT / ".env", interpolate=False)
GIB = 1024**3
THREADS = max(1, min(os.cpu_count() or 1, int(SETTINGS.get("TRAIN_NTHREADS", 6))))
LIMIT = int(SETTINGS.get("QM_WORKER_MEMORY_GIB", 12)) * GIB
RESERVE = int(SETTINGS.get("QM_WORKER_RESERVE_GIB", 3)) * GIB


def environment(work):
    return {
        "PATH": f"{Path(sys.executable).parent}:/usr/bin:/bin:/opt/homebrew/bin",
        # Torch, scikit-learn and LightGBM must share a single OpenMP runtime.
        "DYLD_LIBRARY_PATH": "/opt/homebrew/opt/libomp/lib",
        "PYTHONFAULTHANDLER": "1",
        "PYTHONPATH": str(ROOT),
        "PYTHONUNBUFFERED": "1",
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONNOUSERSITE": "1",
        "HOME": str(work),
        "TMPDIR": str(work),
        "LANG": "en_US.UTF-8",
        "QM_QUANTDB_DATA_DIR": str(DATA),
        "QUANTDB_DATA_DIR": str(DATA),
        "QM_TRAIN_WORKSPACE": str(work),
        "MODEL_DIR": str(work),
        "TRAIN_NTHREADS": str(THREADS),
        "TRAIN_IC_WORKERS": "1",
        "OMP_NUM_THREADS": str(THREADS),
        "OPENBLAS_NUM_THREADS": "1",
        "VECLIB_MAXIMUM_THREADS": "1",
        "MKL_NUM_THREADS": "1",
        "QM_WORKER_DUCKDB_THREADS": SETTINGS.get("QM_WORKER_DUCKDB_THREADS", "3"),
        "QM_WORKER_DUCKDB_MEMORY_GIB": SETTINGS.get("QM_WORKER_DUCKDB_MEMORY_GIB", "2"),
    }


def heartbeat(busy=False):
    mac.write_json(
        QUEUE / "heartbeat.json",
        {
            "time": time.time(),
            "busy": busy,
            "threads": THREADS,
            "rss_limit_gib": LIMIT // GIB,
            "reserve_gib": RESERVE // GIB,
        },
    )


def prepare(job, work, req):
    # Never run a script from the queue or a model directory. Pin all file paths.
    if job.name.startswith("infer_"):
        meta = req["metadata"]
        if not mac.supports_inference(meta):
            raise ValueError(mac.NATIVE_HINT)
        meta["quantdb_dir"] = str(DATA)
        mac.write_json(work / "metadata.json", meta)
        shutil.copyfile(job / "model.lgb", work / "model.lgb")
        return [
            TEMPLATE,
            "--date",
            date.fromisoformat(req["date"]).isoformat(),
            "--model-dir",
            work,
            "--data-dir",
            DATA,
            "--output",
            work / "signals.json",
        ]
    cfg = req["config"]
    mac.validate_train(cfg["data"], cfg["model"], cfg["context"]["market"])
    cfg["data"].update(quantdb_dir=str(DATA), local_dir=str(DATA), source_mode="LOCAL")
    cfg.update(
        callback={},
        output={"result_path": str(work / "result.json")},
        cache={"dir": str(work)},
        run_id=job.name,
    )
    (work / "templates").mkdir()
    shutil.copyfile(TEMPLATE, work / "templates/inference_parquet.py")
    config = work / "config.yaml"
    mac.write_json(config, cfg)
    return [ROOT / "docker/training/train.py", "--config", config]


def execute(job, work):
    req = json.loads((job / "request.json").read_text())
    deadline = min(time.time() + 86400, float(req["deadline"]))
    if (job / "cancel").exists() or time.time() >= deadline:
        raise RuntimeError("任务已取消或排队超时")
    args = prepare(job, work, req)
    peak = 0
    with (job / "worker.log").open("xb") as log:
        proc = subprocess.Popen(
            [sys.executable, *args],
            cwd=work,
            env=environment(work),
            stdout=log,
            stderr=subprocess.STDOUT,
        )
        try:
            child = psutil.Process(proc.pid)
            while proc.poll() is None:
                heartbeat(True)
                if (job / "cancel").exists() or time.time() >= deadline:
                    raise RuntimeError("Mac 计算已取消或超时")
                try:
                    peak = max(peak, child.memory_info().rss)
                except psutil.NoSuchProcess:
                    break
                if peak > LIMIT or psutil.virtual_memory().available < RESERVE:
                    raise RuntimeError(
                        f"Mac 内存保护触发，峰值 {peak / GIB:.2f} GiB，请缩短窗口或减少因子"
                    )
                time.sleep(0.5)
            if proc.wait():
                raise RuntimeError(f"Mac 子进程退出码 {proc.returncode}")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    files = ("signals.json",) if job.name.startswith("infer_") else mac.FILES
    for name in files + ("shap_summary.csv",):
        src = work / name
        if name == "shap_summary.csv" and not src.exists():
            continue
        if not src.stat().st_size:
            raise RuntimeError(f"空产物 {name}")
        src.replace(job / name)
    return {"peak_mib": round(peak / 2**20)}


def main():
    if sys.platform != "darwin" or SETTINGS.get("QM_COMPUTE_MODE") != "hybrid":
        raise SystemExit("需要 macOS 和 QM_COMPUTE_MODE=hybrid")
    if not (DATA / "6_ml_datasets").is_dir():
        raise SystemExit("缺少 data/quantdb/6_ml_datasets")
    os.umask(0o077)
    QUEUE.mkdir(parents=True, exist_ok=True)
    lock = (STATE / "worker.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    try:
        while True:
            heartbeat()
            for job in sorted(QUEUE.iterdir()):
                if not re.fullmatch(
                    r"train_\d{14}_[a-f0-9]{8}|infer_[a-f0-9]{32}", job.name
                ):
                    continue
                if job.is_symlink() or not (job / "request.json").is_file():
                    continue
                done = job / "done.json"
                if done.exists():
                    if (
                        job / "cancel"
                    ).exists() or time.time() - done.stat().st_mtime > 86400:
                        shutil.rmtree(job, ignore_errors=True)
                    continue
                try:
                    with tempfile.TemporaryDirectory(dir=STATE) as temp:
                        result = execute(job, Path(temp))
                except Exception as exc:
                    traceback.print_exc()
                    result = {"error": str(exc)}
                mac.write_json(done, result)
            time.sleep(1)
    finally:
        (QUEUE / "heartbeat.json").unlink(missing_ok=True)


if __name__ == "__main__":
    main()
