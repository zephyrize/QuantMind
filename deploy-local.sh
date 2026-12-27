#!/usr/bin/env bash
set -euo pipefail

PROJECT_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
cd "$PROJECT_DIR"

compose=(docker compose -f docker-compose.yml -f deploy/compose.local-source.yml)
quantdb_dir="$PROJECT_DIR/data/quantdb"
qlib_dir="$PROJECT_DIR/data/qlib/cn_data"
lock_dir="$PROJECT_DIR/data/.deploy-local.lock"
staging_dir=''
lock_acquired=false

log() { printf '[deploy-local] %s\n' "$*"; }
die() { log "错误：$*" >&2; exit 1; }

cleanup() {
    if [[ -n "$staging_dir" ]]; then rm -rf -- "$staging_dir"; fi
    if $lock_acquired; then rmdir -- "$lock_dir"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

require_host() {
    [[ $(uname -s) == Darwin ]] || die '请在 macOS 上运行此脚本。'
    local tool endpoint os architecture memory cpus
    for tool in docker python3; do
        command -v "$tool" >/dev/null || die "缺少 ${tool}，请先安装。"
    done
    endpoint=$(docker context inspect --format '{{.Endpoints.docker.Host}}')
    if [[ -z ${DOCKER_CONTEXT:-} && -n ${DOCKER_HOST:-} ]]; then endpoint=$DOCKER_HOST; fi
    [[ "$endpoint" == unix://* ]] || die '请切换到本机 Docker Desktop context。'
    read -r os architecture memory cpus < <(docker info --format '{{.OSType}} {{.Architecture}} {{.MemTotal}} {{.NCPU}}') \
        || die '无法连接 Docker。请先启动 Docker Desktop 并检查当前 context。'
    [[ "$os" == linux ]] || die 'Docker 必须运行 Linux 容器。'
    case "$architecture" in
        aarch64|arm64) architecture=arm64 ;;
        x86_64|amd64) architecture=amd64 ;;
        *) die "不支持 Docker 架构 ${architecture}。" ;;
    esac
    # 让 Compose 自行读取已有 .env 中的架构设置。
    export QUANTMIND_LOCAL_NATIVE_ARCH="$architecture"
    docker buildx version >/dev/null || die 'Docker Buildx 不可用。'
    python3 deploy/local-deploy-checks.py version "$(docker compose version --short)"
    log "Docker VM：${architecture}，${cpus} 核，$((memory / 1024 / 1024)) MiB 内存。"
    df -h "$PROJECT_DIR"
}

check_source() {
    local path
    for path in docker-compose.yml deploy/compose.local-source.yml docker/Dockerfile.oss \
        docker/Dockerfile.data-gateway docker/Dockerfile.qwenpaw backend/main_oss.py \
        backend/shared/db_init.sql requirements.txt requirements/production.txt requirements/ai.txt \
        rd-agent/pyproject.toml deploy/sync-qwenpaw-skills.sh; do
        [[ -r "$path" && -f "$path" ]] || die "本地构建上下文缺少 ${path}。"
    done
    if [[ -e .env || -L .env ]]; then
        [[ -r .env && -f .env ]] || die '.env 必须是可读文件。'
    fi
}

create_env() {
    if [[ ! -e .env && ! -L .env ]]; then
        command -v openssl >/dev/null || die '首次生成 .env 需要 openssl。'
        (
            umask 077
            set -o noclobber
            db_password=$(openssl rand -hex 24)
            secret_key=$(openssl rand -hex 32)
            jwt_secret_key=$(openssl rand -hex 32)
            internal_call_secret=$(openssl rand -hex 32)
            printf 'DB_PASSWORD=%s\nSECRET_KEY=%s\nJWT_SECRET_KEY=%s\nINTERNAL_CALL_SECRET=%s\n' \
                "$db_password" "$secret_key" "$jwt_secret_key" "$internal_call_secret" > .env
        )
        log '已生成 .env 和本地密钥。'
    else
        log '复用已有 .env。'
    fi
}

select_quantdb() {
    local preferred_source="${QUANTMIND_QUANTDB_SOURCE:-$HOME/.cache/modelscope/datasets/qusong0627--LightGBM_Alpha300/snapshots/master}"
    if [[ ( -L "$quantdb_dir" || -e "$quantdb_dir" ) && ! -d "$quantdb_dir" ]]; then
        die "$quantdb_dir 不是可访问的目录，请检查现有路径或软链接。"
    fi
    if [[ -L "$quantdb_dir" || -d "$quantdb_dir" && -n $(find "$quantdb_dir" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        quantdb_source=$(cd -- "$quantdb_dir" && pwd -P)
    else
        [[ -d "$preferred_source" ]] || die "找不到本地 ModelScope 数据：${preferred_source}。可用 QUANTMIND_QUANTDB_SOURCE 指定。"
        quantdb_source=$(cd -- "$preferred_source" && pwd -P)
    fi
    quantdb_sample=$(python3 deploy/local-deploy-checks.py quantdb "$quantdb_source")
}

install_quantdb() {
    if [[ -L "$quantdb_dir" || "$quantdb_source" == "$quantdb_dir" ]]; then
        log "复用 QuantDB：$quantdb_dir → $quantdb_source"
        return
    fi
    if [[ -d "$quantdb_dir" ]]; then
        rmdir -- "$quantdb_dir" || die "QuantDB 目录已有数据：$quantdb_dir"
    fi
    python3 -c 'import os, sys; os.symlink(sys.argv[1], sys.argv[2], target_is_directory=True)' \
        "$quantdb_source" "$quantdb_dir"
    log "已链接 QuantDB：$quantdb_dir → $quantdb_source"
}

publish_data() {
    # 同一文件系统内原子发布，仅当目标不存在或为空目录时成功。
    python3 -c 'import os, sys; os.rename(sys.argv[1], sys.argv[2])' "$staging_dir" "$1"
    staging_dir=''
}

qlib_ready() {
    [[ -s "$1/calendars/day.txt" && -s "$1/instruments/all.txt" && -d "$1/features" ]] &&
        [[ -n $(find -L "$1/features" -type f -name '*.day.bin' -size +4c -print -quit) ]]
}

select_qlib() {
    local candidate
    qlib_source=''
    if qlib_ready "$qlib_dir"; then qlib_source="$qlib_dir"; return; fi
    if [[ -L "$qlib_dir" || -e "$qlib_dir" && ! -d "$qlib_dir" ]] ||
        [[ -d "$qlib_dir" && -n $(find "$qlib_dir" -mindepth 1 -maxdepth 1 -print -quit) ]]; then
        die "已有 Qlib 目录缺少完整的日历、标的或特征，请移走该目录后重试：$qlib_dir"
    fi
    for candidate in "$quantdb_source/.qlib_cache/cn_data" "$PROJECT_DIR/db/qlib_data"; do
        if qlib_ready "$candidate"; then qlib_source="$candidate"; return; fi
    done
}

prepare_qlib() {
    if [[ -n "$qlib_source" ]]; then
        log "复用 Qlib 缓存：$qlib_source"
        return
    fi
    log '从本地 QuantDB 生成 A 股 Qlib 缓存，首次处理全量历史数据可能较久。'
    mkdir -p "$PROJECT_DIR/data/qlib"
    staging_dir=$(mktemp -d "$PROJECT_DIR/data/qlib/.cn-data-local.XXXXXXXX")
    "${compose[@]}" run --rm --no-deps --pull never -T --entrypoint python quantmind - \
        "/data/qlib/${staging_dir##*/}" <<'PY'
import logging
import sys

from backend.services.engine.qlib_data_builder import QlibDataBuilder

logging.basicConfig(level=logging.INFO)
builder = QlibDataBuilder.for_market("CN", data_dir="/data/quantdb", qlib_dir=sys.argv[1])
result = builder.build_all(incremental=False)
if any(result.get(key, 0) <= 0 for key in ("calendar", "instruments", "features")):
    sys.exit(f"Qlib 缓存构建未产生有效数据：{result}")
PY
    qlib_ready "$staging_dir" || die 'Qlib 产物检查失败。'
    publish_data "$qlib_dir"
}

check_images() {
    local image actual
    for image in quantmind-oss quantmind-data-gateway quantmind-qwenpaw; do
        image="$image:local-$target_arch"
        actual=$(docker image inspect --format '{{.Os}}/{{.Architecture}}' "$image")
        [[ "$actual" == "linux/$target_arch" ]] || die "$image 架构为 ${actual}。"
    done
    "${compose[@]}" run --rm --no-deps --pull never -T --entrypoint python quantmind - "$quantdb_sample" <<'PY'
import sys

import duckdb
import qlib
import torch
from qlib.data._libs import expanding, rolling

assert torch.version.cuda is None, "期望 CPU 版 PyTorch"
with duckdb.connect() as connection:
    row = connection.execute(
        "SELECT symbol, time, close FROM read_parquet(?) LIMIT 1",
        ["/data/quantdb/" + sys.argv[1]],
    ).fetchone()
if row is None:
    sys.exit("容器内的前复权行情样本为空")
print(f"Qlib {qlib.__version__}、PyTorch {torch.__version__} 和 QuantDB 挂载检查通过")
PY
}

psql_local() {
    "${compose[@]}" exec -T db sh -ec '
        export PGPASSWORD="$POSTGRES_PASSWORD" PGCONNECT_TIMEOUT=5
        exec psql -X -h 127.0.0.1 -U "$POSTGRES_USER" -d "$POSTGRES_DB" -v ON_ERROR_STOP=1 "$@"
    ' sh "$@"
}

missing_business_tables() {
    psql_local -Atc "
        SELECT string_agg(name, ', ' ORDER BY name)
        FROM unnest(ARRAY['users', 'strategies', 'orders', 'quotes', 'resource_lease_pools',
                          'rd_agent_factors', 'rd_agent_factor_revisions', 'qm_inference_jobs',
                          'qm_research_pipeline_runs']) AS required(name)
        WHERE to_regclass('public.' || name) IS NULL
    "
}

prepare_database_schema() {
    local missing running service
    local restart_services=()
    missing=$(missing_business_tables)
    [[ -n "$missing" ]] || return 0
    log "补齐 PostgreSQL 业务表：$missing"
    running=$("${compose[@]}" ps --services --status running)

    # db_init.sql 中的因子归档和修订触发器依赖已有的 rd_agent_factors。
    if [[ $(psql_local -Atc "SELECT to_regclass('public.rd_agent_factors') IS NOT NULL") == f ]]; then
        "${compose[@]}" run --rm --no-deps --pull never -T --entrypoint python quantmind - <<'PY'
import asyncio

from backend.services.engine.qlib_app.services.rd_agent_persistence import RDAgentFactorPersistence
from backend.shared.database_manager_v2 import close_database


async def main():
    try:
        await RDAgentFactorPersistence().ensure_tables()
    finally:
        await close_database()


asyncio.run(main())
PY
    fi
    psql_local --quiet --single-transaction \
        -c "SET LOCAL lock_timeout = '15s'; SET LOCAL client_min_messages = warning" \
        -f - < backend/shared/db_init.sql || die 'PostgreSQL 初始化 SQL 执行失败，事务已回滚。'
    missing=$(missing_business_tables)
    [[ -z "$missing" ]] || die "PostgreSQL 仍缺少业务表：$missing"

    for service in quantmind celery-worker celery-beat; do
        if grep -Fxq "$service" <<< "$running"; then restart_services+=("$service"); fi
    done
    if (( ${#restart_services[@]} > 0 )); then
        "${compose[@]}" restart "${restart_services[@]}"
    fi
}

start_services() {
    local wait_timeout="$1" db_result
    local up=(-d --no-build --pull never --wait --wait-timeout "$wait_timeout")
    "${compose[@]}" up "${up[@]}" db redis
    psql_local -Atc 'SELECT 1' >/dev/null || die 'PostgreSQL 认证失败，请检查 .env 与已有数据卷的数据库凭据。'
    prepare_database_schema
    if ! "${compose[@]}" up "${up[@]}"; then
        "${compose[@]}" ps -a
        die '服务启动或健康检查失败，请查看对应服务的 Compose 日志。'
    fi
    python3 deploy/local-deploy-checks.py health "$wait_timeout"
    db_result=$(missing_business_tables)
    [[ -z "$db_result" ]] || die "PostgreSQL 业务表初始化检查失败，缺少：$db_result"
    db_result=$(psql_local -Atc 'SELECT EXISTS (SELECT 1 FROM public.users WHERE is_admin AND is_active AND is_deleted IS NOT TRUE)')
    [[ "$db_result" == t ]] || die 'PostgreSQL 中没有可用的管理员账号。'
    "${compose[@]}" exec -T quantmind python - <<'PY'
from pathlib import Path

from backend.shared.qlib_paths import is_qlib_provider_ready, resolve_qlib_provider_uri

provider = Path(resolve_qlib_provider_uri("CN"))
if not is_qlib_provider_ready(provider) or not any((provider / "features").glob("*/*.day.bin")):
    raise SystemExit(f"容器内无法读取有效的 Qlib 缓存：{provider}")
print(f"Qlib 缓存：{provider}")
PY
    "${compose[@]}" exec -T qwenpaw /app/venv/bin/python -c 'import reportlab'
    "${compose[@]}" exec -T qwenpaw docker version --format '{{.Server.Version}}'
    if [[ ${QUANTMIND_SKIP_SKILLS:-false} != true ]]; then
        QUANTMIND_PROJECT_DIR="$PROJECT_DIR" bash deploy/sync-qwenpaw-skills.sh --strict
        "${compose[@]}" up "${up[@]}" qwenpaw
    fi
    "${compose[@]}" ps
}

main() {
    [[ $# -le 1 ]] || die '用法：bash deploy-local.sh [--check|--resume]'
    case "${1:-}" in
        ''|--check|--resume) ;;
        -h|--help) echo '用法：bash deploy-local.sh [--check|--resume]'; return ;;
        *) die '用法：bash deploy-local.sh [--check|--resume]' ;;
    esac
    local wait_timeout="${QUANTMIND_LOCAL_WAIT_TIMEOUT:-300}"
    [[ "$wait_timeout" =~ ^[1-9][0-9]*$ ]] || die 'QUANTMIND_LOCAL_WAIT_TIMEOUT 必须是正整数秒数。'
    log '1/6 检查 macOS、Docker Desktop 和当前工作树'
    require_host
    check_source
    if [[ ${1:-} != --check ]]; then
        mkdir -p data
        mkdir "$lock_dir" || die "部署锁已存在：$lock_dir"
        lock_acquired=true
        create_env
    fi
    target_arch=$("${compose[@]}" config --format json | python3 deploy/local-deploy-checks.py compose "$PROJECT_DIR")
    log "2/6 检查本地 QuantDB 和 Qlib 数据（目标 linux/${target_arch}）"
    select_quantdb
    select_qlib
    if [[ ${1:-} == --check ]]; then
        log "预检通过。QuantDB：${quantdb_source}。Qlib：${qlib_source:-首次部署时本地生成}。"
        return
    fi
    mkdir -p db models logs user_pools_local
    install_quantdb
    if [[ ${1:-} == --resume ]]; then
        log '3–4/6 复用已构建的本地镜像，继续初始化与启动验收'
    else
        log '3/6 拉取公开上游镜像'
        "${compose[@]}" pull db redis huntly rsshub
        log '4/6 从当前工作树构建核心、数据网关和 QwenPaw 扩展'
        "${compose[@]}" build --pull quantmind data-gateway qwenpaw
    fi
    check_images
    log '5/6 准备 Qlib 回测缓存'
    prepare_qlib
    log '6/6 启动服务、核验数据库与 API、同步 QuantBot 技能'
    if [[ "$(uname -s)" == Darwin ]] && grep -Eq '^QM_COMPUTE_MODE=hybrid[[:space:]]*$' .env; then
        [[ -x .venv-mac/bin/python ]] || die '请先运行 bash scripts/mac-compute.sh install 安装 Mac 依赖。'
        bash scripts/mac-compute.sh start
    fi
    start_services "$wait_timeout"
    log '部署完成。API 文档：http://127.0.0.1:8000/docs'
}

main "$@"
