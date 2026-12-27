"""Submit native jobs without exposing internal callback credentials to macOS."""

from __future__ import annotations

import asyncio
import json
import logging
import shutil
import time
from pathlib import Path

import yaml
from sqlalchemy import select

from backend.shared import mac_compute as mac
from backend.shared.database_manager_v2 import get_session

from .local_docker_orchestrator import LocalDockerOrchestrator
from .orchestrator_base import REGISTRY

logger = logging.getLogger(__name__)
TEMPLATE = Path(__file__).parents[1] / "inference/templates/inference_parquet.py"


def _collect(job: Path, cfg: dict, peak: int) -> dict:
    result = json.loads((job / "result.json").read_text())
    meta = json.loads((job / "metadata.json").read_text())
    if (
        result.get("status") != "completed"
        or result.get("run_id") != job.name
        or meta.get("run_id") != job.name
        or not mac.supports_inference(meta)
        or meta.get("factor_catalog_version") != cfg["data"]["factor_catalog_version"]
        or meta.get("factor_schema_hash") != cfg["data"]["factor_schema_hash"]
    ):
        raise ValueError("Mac 返回的训练结果、模型或因子版本不匹配")
    output = Path("/data/training_jobs") / job.name
    output.mkdir(exist_ok=True, parents=True)
    names = list(mac.FILES)
    if (job / "shap_summary.csv").is_file():
        names.append("shap_summary.csv")
    for name in names:
        src = job / name
        if not src.is_file() or src.is_symlink() or not src.stat().st_size:
            raise ValueError(f"Mac 缺少有效产物 {name}")
        if not name.endswith(".json"):
            shutil.copyfile(src, output / name)
    for data in (meta, result["metadata"]):
        data.update(
            quantdb_dir="/data/quantdb",
            execution_node="local-native",
            execution_device="cpu",
            peak_rss_mib=peak,
        )
    cfg["data"].update(local_dir="/data/quantdb", quantdb_dir="/data/quantdb")
    cfg["output"]["result_path"] = str(output / "result.json")
    (output / "config.yaml").write_text(yaml.safe_dump(cfg, allow_unicode=True))
    shutil.copyfile(TEMPLATE, output / "inference.py")
    result["artifacts"] = [
        {"name": n, "local": str(output / n)}
        for n in names + ["config.yaml", "inference.py"]
    ]
    mac.write_json(output / "metadata.json", meta)
    mac.write_json(output / "result.json", result)
    return result


class NativeOrchestrator(LocalDockerOrchestrator):
    def __init__(self):
        super().__init__(use_docker=False)

    def validate(self, payload: dict):
        mac.validate_train(
            payload,
            {
                "type": payload["model_type"],
                "types": payload.get("model_types"),
                "params": payload.get("lgb_params"),
                "prediction_mode": payload.get("prediction_mode", "point"),
                "ensemble": payload.get("ensemble", "none"),
            },
            payload["context"]["market"],
        )
        mac.require_worker()

    async def launch_training_job(self, run_id: str, payload: dict | None = None):
        from backend.services.api.routers.admin.admin_training_utils import (
            complete_training_run,
        )
        from backend.services.api.routers.admin.db import TrainingJobRecord

        job = mac.QUEUE / run_id
        async with get_session() as session:
            row = await session.get(TrainingJobRecord, run_id, with_for_update=True)
            if not row or row.status not in ("pending", "running"):
                return
            payload = row.request_payload
            recovering = row.status == "running"
            row.status = "running"
            await session.commit()

        try:
            if not (job / "request.json").is_file():
                if recovering:
                    raise RuntimeError("Mac 原生任务记录丢失，已停止以避免重复训练")
                self.validate(payload)
                config = await asyncio.to_thread(
                    self._build_config_yaml, run_id, dict(payload)
                )
                config["callback"] = {}
                deadline = time.time() + 60 * (payload.get("max_time_minutes") or 120)
                job.mkdir(exist_ok=True)
                mac.write_json(
                    job / "request.json", {"config": config, "deadline": deadline}
                )
            result = await self._watch(job, payload)
        except Exception as exc:
            logger.exception("[%s] native training failed", run_id)
            if job.is_dir():
                (job / "cancel").touch()
            result = {"status": "failed", "error": str(exc), "logs": f"[Mac] {exc}"}
        await complete_training_run(run_id, result, self.internal_secret)
        if (job / "done.json").is_file():
            await asyncio.to_thread(shutil.rmtree, job, True)

    async def _watch(self, job, payload):
        request = json.loads((job / "request.json").read_text())
        progress, offset = 5, 0
        while True:
            done = job / "done.json"
            finished = done.is_file()
            log = job / "worker.log"
            if log.is_file():
                with log.open("rb") as stream:
                    stream.seek(offset)
                    for raw in stream:
                        if not raw.endswith(b"\n") and not finished:
                            break
                        offset += len(raw)
                        line = raw.decode(errors="replace").strip()
                        progress = self._infer_progress_from_log_line(line, progress)
                        self.log_stream.append_log(
                            run_id=job.name,
                            tenant_id=payload["tenant_id"],
                            user_id=payload["user_id"],
                            line=line,
                            status="running",
                            progress=progress,
                        )
            if finished:
                outcome = json.loads(done.read_text())
                if outcome.get("error"):
                    raise RuntimeError(outcome["error"])
                return await asyncio.to_thread(
                    _collect, job, request["config"], outcome["peak_mib"]
                )
            if time.time() > request["deadline"]:
                raise TimeoutError("Mac 训练超时")
            mac.require_worker()
            await asyncio.sleep(1)


async def recover_native_runs():
    """Reattach only to native runs. Never relaunch a running child."""
    from backend.services.api.routers.admin.db import TrainingJobRecord

    if not mac.QUEUE.is_dir():
        return
    async with get_session(read_only=True) as session:
        rows = await session.execute(
            select(TrainingJobRecord.id, TrainingJobRecord.request_payload).where(
                TrainingJobRecord.status.in_(("pending", "running"))
            )
        )
        for run_id, payload in rows:
            if (payload or {}).get("node_id") == "local-native":
                REGISTRY.register(
                    NativeOrchestrator().launch_training_job(run_id), run_id=run_id
                )
