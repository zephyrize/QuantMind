"""Run only the managed LightGBM template. Signals still enter the normal parser."""

import json
import shutil
import subprocess
import time
import uuid

from backend.shared import mac_compute as mac


def execute(model_dir, meta, date, out_file, timeout):
    mac.require_worker()
    job = mac.QUEUE / ("infer_" + uuid.uuid4().hex)
    job.mkdir()
    deadline = time.time() + timeout
    try:
        weight = model_dir / "model.lgb"
        if not weight.is_file() or weight.is_symlink():
            raise ValueError("缺少有效的 LightGBM 模型文件")
        shutil.copyfile(weight, job / "model.lgb")
        mac.write_json(
            job / "request.json", {"date": date, "metadata": meta, "deadline": deadline}
        )
        done = job / "done.json"
        while not done.is_file():
            if time.time() >= deadline:
                raise subprocess.TimeoutExpired("local-native", timeout)
            mac.require_worker()
            time.sleep(0.25)
        outcome = json.loads(done.read_text())
        log = job / "worker.log"
        stderr = log.read_bytes() if log.exists() else b""
        if outcome.get("error"):
            raise RuntimeError(
                f"{outcome['error']} {stderr[-1000:].decode(errors='replace')}"
            )
        shutil.copyfile(job / "signals.json", out_file)
        return subprocess.CompletedProcess("local-native", 0, b"", stderr)
    finally:
        if (job / "done.json").exists() or not (job / "request.json").exists():
            shutil.rmtree(job, ignore_errors=True)
        else:
            (job / "cancel").touch()


def compare_day(model_id, trade_date):
    """Operator CLI. Run one pinned date in a disposable copy of a managed model."""
    import csv
    import math
    import os
    import re
    from datetime import date
    from pathlib import Path

    from .script_runner import InferenceScriptRunner

    mac.require_worker()
    if not re.fullmatch(r"mdl_cn_[a-zA-Z0-9_-]+", model_id):
        raise ValueError("请使用模型管理中的 A 股模型 ID")
    trade_date = date.fromisoformat(trade_date).isoformat()
    root = Path("/app/models/users")
    matches = list(root.glob(f"*/*/{model_id}"))
    if len(matches) != 1:
        raise ValueError("未找到唯一的本机用户模型，请核对模型 ID")
    dest = Path("/compare/model")
    dest.mkdir()
    for name in ("metadata.json", "model.lgb"):
        src = matches[0] / name
        if src.is_symlink() or not src.resolve().is_relative_to(root):
            raise ValueError("模型文件必须位于本机用户模型目录内")
        shutil.copyfile(src, dest / name)
    meta = json.loads((dest / "metadata.json").read_text())
    if not mac.supports_inference(meta):
        raise ValueError(mac.NATIVE_HINT)
    shutil.copyfile(
        Path(__file__).parent / "templates/inference_parquet.py", dest / "inference.py"
    )
    runner = InferenceScriptRunner(
        primary_model_dir=str(dest), primary_script_name="inference.py"
    )
    if not runner._is_managed_parquet_template(dest / "inference.py"):
        raise RuntimeError("无法确认受管模板")
    results = []
    for node in ("local-native", "local-docker"):
        os.environ["QM_INFER_LOCAL_TARGET"] = node
        start = time.monotonic()
        result = runner.execute(trade_date, persist=False)
        if not result.success:
            raise RuntimeError(f"{node}: {result.error}")
        scores = {s["symbol"]: float(s["score"]) for s in result.signals}
        if (
            not scores
            or len(scores) != len(result.signals)
            or not all(map(math.isfinite, scores.values()))
        ):
            raise ValueError(f"{node} 返回空结果、重复股票或无效分数")
        results.append(scores)
        print(
            f"{node}  {len(scores)} 只股票  {time.monotonic() - start:.2f} 秒",
            flush=True,
        )
    native, docker = results
    differences = []
    with Path("/compare/scores.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["symbol", "local-native", "local-docker", "abs_diff"])
        for symbol in sorted(native.keys() | docker.keys()):
            delta = None
            if symbol in native and symbol in docker:
                delta = abs(native[symbol] - docker[symbol])
                differences.append(delta)
            writer.writerow([symbol, native.get(symbol), docker.get(symbol), delta])
    print(
        f"股票集合差异 {len(native.keys() ^ docker.keys())} 只，最大绝对分差 {max(differences, default='无共同股票')}"
    )


if __name__ == "__main__":
    import sys

    compare_day(*sys.argv[1:])
