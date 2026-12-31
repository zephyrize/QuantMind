#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
script="$PWD/scripts/mac-compute.sh"
label="cn.quantmind.mac-compute"
state="$PWD/.qm-mac"
case "${1:-status}" in
  install)
    source scripts/activate-quant.sh
    python -m pip install --only-binary=:all: -r deploy/requirements-mac.txt
    ;;
  start)
    if launchctl list "$label" >/dev/null 2>&1; then
      echo "Worker 已注册，可用 status 检查或 restart 重启"
      exit 0
    fi
    source scripts/activate-quant.sh
    mkdir -p "$state/queue"
    export DYLD_LIBRARY_PATH=/opt/homebrew/opt/libomp/lib
    if [[ ! -f "$DYLD_LIBRARY_PATH/libomp.dylib" ]]; then
      echo "缺少 libomp，请先执行 brew install libomp" >&2
      exit 1
    fi
    PYTHONPATH="$PWD" python -B -c '
import torch, lightgbm, sklearn, psutil, dotenv
from threadpoolctl import threadpool_info
if len([x for x in threadpool_info() if x["internal_api"]=="openmp"]) != 1:
    raise SystemExit("OpenMP 运行库冲突，请检查 Conda quant 环境")
'
    # launchd does not inherit this shell's activated PATH.
    launchctl submit -l "$label" -o "$state/worker.log" -e "$state/worker.log" -- "$CONDA_PREFIX/bin/python" -B -s "$PWD/scripts/mac_compute.py"
    ;;
  stop) launchctl remove "$label" ;;
  restart)
    if launchctl list "$label" >/dev/null 2>&1; then
      launchctl remove "$label"
      sleep 1
    fi
    bash "$script" start
    ;;
  compare)
    if [[ $# != 3 || ! "$2" =~ ^mdl_cn_[a-zA-Z0-9_-]+$ || ! "$3" =~ ^[0-9]{4}-[0-9]{2}-[0-9]{2}$ ]]; then
      echo "用法：bash scripts/mac-compute.sh compare 模型ID YYYY-MM-DD" >&2
      exit 2
    fi
    mkdir -p gpt-tests
    out=$(mktemp -d "$PWD/gpt-tests/$(date +%Y%m%d-%H%M%S)-compare.XXXXXX")
    mkdir -p "$out/tmp" "$out/logs"
    echo "本次比对目录：$out"
    cat > "$out/README.md" <<EOF
模型 $2，交易日 $3。只比对这一天，不持久化推理信号。
容器 /compare、/tmp、/app/logs 分别挂载至本目录、tmp 和 logs。
Mac 进程固定通过 .qm-mac/queue（容器 /run/qm-mac）及 .qm-mac/tmp* 临时交接权重与结果，完成后自动清理。
若异常中断，请停机后仅检查本次请求的 infer_ 目录。Docker 日志由 Docker Desktop 轮转。
EOF
    TMPDIR="$out/tmp" docker compose -f docker-compose.yml -f deploy/compose.local-source.yml \
      run --rm --no-deps -T -e PYTHONDONTWRITEBYTECODE=1 -e TMPDIR=/tmp \
      -v "$out:/compare" -v "$out/tmp:/tmp" -v "$out/logs:/app/logs" \
      -v "$PWD/models:/app/models:ro" quantmind \
      python -m backend.services.engine.inference.native_inference "$2" "$3" | tee "$out/summary.txt"
    ;;
  status)
    launchctl list "$label"
    cat "$state/queue/heartbeat.json"
    echo
    ;;
  *) echo "usage: bash scripts/mac-compute.sh install|start|stop|restart|status|compare MODEL_ID YYYY-MM-DD"; exit 2 ;;
esac
