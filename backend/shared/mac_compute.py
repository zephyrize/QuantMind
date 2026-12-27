"""Local-only protocol. Only the queue is mounted into the API and Celery."""

from __future__ import annotations

import json
import os
import time
import uuid
from pathlib import Path

QUEUE = Path("/run/qm-mac")
LOCAL_NODES = {"local", "local-native", "local-docker", "local-mps"}
NATIVE_HINT = "Mac 原生节点仅支持 A 股 QuantDB 单模型 LightGBM 点预测，其他配置请选择本地 Docker。"
FILES = ("model.lgb", "pred.pkl", "pred.parquet", "metadata.json", "result.json")
PARAMS = frozenset(
    """
    objective metric boosting boosting_type num_leaves learning_rate max_depth
    min_data_in_leaf path_smooth bagging_freq lambda_l1 lambda_l2 feature_fraction
    bagging_fraction min_gain_to_split max_bin min_sum_hessian_in_leaf seed
    verbosity force_col_wise force_row_wise deterministic extra_trees
""".split()
)


def enabled() -> bool:
    return os.getenv("QM_COMPUTE_MODE") == "hybrid"


def resolve_node(node: str | None) -> str:
    node = str(node or "local").strip() or "local"
    if node == "local" and enabled():
        node = os.getenv("QM_TRAIN_LOCAL_TARGET", "local-docker")
        if node not in ("local-docker", "local-native"):
            raise ValueError(
                "QM_TRAIN_LOCAL_TARGET 仅允许 local-docker 或 local-native"
            )
    return node


def write_json(path: Path, value: dict) -> None:
    tmp = path.with_name(uuid.uuid4().hex + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)


def validate_train(data: dict, model: dict, market: str) -> None:
    if (
        market != "CN"
        or not data.get("factor_source")
        or not data.get("factor_catalog_version")
        or not data.get("features")
        or model.get("type") != "lightgbm"
        or (model.get("types") or ["lightgbm"]) != ["lightgbm"]
        or model.get("prediction_mode", "point") != "point"
        or model.get("ensemble", "none") != "none"
    ):
        raise ValueError(NATIVE_HINT)
    for k, v in (model.get("params") or {}).items():
        if (
            k not in PARAMS
            or not isinstance(v, (str, int, float))
            or (isinstance(v, str) and not all(c.isalnum() or c in "_.-," for c in v))
        ):
            raise ValueError(f"Mac 节点不支持 LightGBM 参数 {k}，请使用本地 Docker")


def supports_inference(meta: dict) -> bool:
    return (
        meta.get("data_source") == "quantdb_factors"
        and (meta.get("context") or {}).get("market", "CN") == "CN"
        and meta.get("model_type") == "lightgbm"
        and meta.get("model_file") == "model.lgb"
        and not meta.get("is_ensemble")
        and not meta.get("quantile_models")
        and meta.get("prediction_mode", "point") == "point"
        and bool(meta.get("factor_source"))
    )


def status(node: str = "local-native") -> dict:
    try:
        info = json.loads((QUEUE / "heartbeat.json").read_text())
        online = enabled() and abs(time.time() - info["time"]) < 20
    except (OSError, ValueError, KeyError, TypeError):
        info, online = {}, False
    mps = node == "local-mps"
    available = online and not mps
    busy = available and bool(info.get("busy"))
    message = (
        "Apple GPU · 第一阶段暂未开放"
        if mps
        else f"macOS CPU · {info.get('threads')} 线程 · A 股 QuantDB LightGBM 点预测"
        if online
        else "Mac 原生进程离线，请在本机运行 bash scripts/mac-compute.sh start"
    )
    return {
        "id": node,
        "type": "local",
        "name": "本地 Apple GPU" if mps else "本地 macOS CPU",
        "description": message,
        "status_desc": message,
        "online": online,
        "available": available,
        "readiness": ("busy" if busy else "ready") if available else "offline",
        "readiness_label": "未开放"
        if mps
        else "排队"
        if busy
        else "就绪"
        if online
        else "离线",
        "error": None if available else message,
        "gpu_summary": message,
        "status": info,
    }


def require_worker() -> None:
    info = status()
    if not info["available"]:
        raise RuntimeError(info["error"])
