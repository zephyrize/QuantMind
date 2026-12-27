"""Local deployment checks that use only the macOS Python standard library."""

import json
import os
import re
import socket
import subprocess
import sys
import time
from pathlib import Path
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


BUILD_FILES = {
    "quantmind": "docker/Dockerfile.oss",
    "data-gateway": "docker/Dockerfile.data-gateway",
    "qwenpaw": "docker/Dockerfile.qwenpaw",
}
DATA_GROUPS = (
    "1_kline_data", "2_base_sector", "3_financial_data", "4_bond_etf",
    "5_technical_derived", "6_ml_datasets",
)
REQUIRED_TABLES = (
    "1_kline_data/daily_unadjusted", "1_kline_data/daily_forward",
    "1_kline_data/daily_backward", "1_kline_data/index_daily",
    "2_base_sector/instrument_detail", "2_base_sector/trading_calendar",
    "3_financial_data/dividend_factors", "6_ml_datasets/features_daily",
)
QLIB_KLINE_TABLES = {
    "1_kline_data/daily_unadjusted", "1_kline_data/daily_forward", "1_kline_data/daily_backward",
}


def check_version(version):
    match = re.match(r"v?(\d+)\.(\d+)\.(\d+)", version)
    if not match or tuple(map(int, match.groups())) < (2, 24, 4):
        raise ValueError("本地 Compose 覆盖文件需要 Docker Compose 2.24.4 或更新版本。")


def check_compose(project_dir):
    config = json.load(sys.stdin)
    services = config["services"]
    root = Path(project_dir)
    platform = services["quantmind"]["platform"]
    if platform not in ("linux/arm64", "linux/amd64"):
        raise ValueError(f"不支持的目标平台：{platform}。")
    for name, dockerfile in BUILD_FILES.items():
        service = services[name]
        context = Path(service["build"]["context"]).resolve()
        if (context != root or service["build"]["dockerfile"] != dockerfile
                or service["platform"] != platform):
            raise ValueError(f"{name} 的构建上下文、Dockerfile 或平台与当前本地部署配置不符。")

    env = services["quantmind"]["environment"]
    if any(str(env.get(key, "")).lower().startswith(("changeme", "change_me")) for key in (
        "SECRET_KEY", "JWT_SECRET_KEY", "DB_PASSWORD", "INTERNAL_CALL_SECRET",
    )):
        print("[deploy-local] 提示：Compose 使用了示例密钥，请检查 .env。", file=sys.stderr)
    check_ports(root, config["name"], services)
    print(platform.split("/", 1)[1])


def check_ports(root, project_name, services):
    names = set(subprocess.check_output(
        ["docker", "ps", "-a", "--format", "{{.Names}}"], text=True,
    ).splitlines())
    used_ports = {}
    for service_name, service in services.items():
        container_name = service.get("container_name")
        owned_ports = {}
        if container_name in names:
            container = json.loads(subprocess.check_output(
                ["docker", "container", "inspect", container_name], text=True,
            ))[0]
            labels = container["Config"].get("Labels") or {}
            if (labels.get("com.docker.compose.project") != project_name
                    or labels.get("com.docker.compose.service") != service_name
                    or Path(labels.get("com.docker.compose.project.working_dir", "")).resolve() != root):
                raise ValueError(f"容器名 {container_name} 已被另一套部署使用。")
            if container["State"]["Running"]:
                owned_ports = container["NetworkSettings"].get("Ports") or {}

        for port in service.get("ports", ()):
            if port.get("protocol", "tcp") != "tcp" or not port.get("published"):
                continue
            host = port.get("host_ip", "0.0.0.0")
            number = str(port["published"])
            key = host, number
            if key in used_ports:
                raise ValueError(f"{service_name} 和 {used_ports[key]} 同时使用 {host}:{number}。")
            used_ports[key] = service_name
            bindings = owned_ports.get(f"{port['target']}/tcp") or ()
            if any(binding["HostPort"] == number and binding["HostIp"] in (host, "0.0.0.0")
                   for binding in bindings):
                continue
            with socket.socket(socket.AF_INET6 if ":" in host else socket.AF_INET) as listener:
                try:
                    listener.bind((host, int(number)))
                except OSError as error:
                    raise ValueError(f"{service_name} 无法使用本机端口 {host}:{number}：{error}") from error


def check_quantdb(directory):
    root = Path(directory)
    table_names = set()
    total = 0
    sample = None
    for group in DATA_GROUPS:
        files_in_group = 0
        for table in sorted((root / group).iterdir()):
            if not table.is_dir() or table.name.startswith("."):
                continue
            files = sorted(Path(folder) / name for folder, _, names in os.walk(table)
                           for name in names if name.endswith(".parquet"))
            if not files:
                continue
            for path in files:
                with path.open("rb") as parcel:
                    if parcel.read(4) != b"PAR1":
                        raise ValueError(f"发现无效的 Parquet 文件头：{path}")
                    parcel.seek(-4, os.SEEK_END)
                    if parcel.read(4) != b"PAR1" or parcel.tell() <= 8:
                        raise ValueError(f"发现无效的 Parquet 文件尾：{path}")
            table_name = table.relative_to(root).as_posix()
            table_names.add(table_name)
            if table_name in QLIB_KLINE_TABLES:
                partitions = sorted(path / "data.parquet" for path in table.iterdir()
                                    if path.is_dir() and re.fullmatch(r"dt=\d{8}", path.name))
                if not partitions or any(not path.is_file() for path in partitions):
                    raise ValueError(f"{table_name} 缺少 Qlib 所需的 dt=YYYYMMDD/data.parquet 分区。")
                if table_name.endswith("/daily_forward"):
                    sample = partitions[-1].relative_to(root)
            files_in_group += len(files)
        if not files_in_group:
            raise ValueError(f"{root / group} 缺少 Parquet 文件。")
        total += files_in_group
    missing = set(REQUIRED_TABLES) - table_names
    if missing:
        raise ValueError("QuantDB 缺少必要数据表：" + ", ".join(sorted(missing)))
    print(f"[deploy-local] QuantDB 校验：{total:,} 个 Parquet 的文件头尾通过，覆盖 {len(table_names)} 张表。",
          file=sys.stderr)
    print(sample)


def check_health(timeout):
    opener = build_opener(ProxyHandler({}))
    pending = dict(enumerate(("api", "engine", "trade", "stream"), start=8000))
    failures = {}
    deadline = time.monotonic() + int(timeout)
    while pending and time.monotonic() < deadline:
        for port, name in list(pending.items()):
            try:
                with opener.open(f"http://127.0.0.1:{port}/health", timeout=3) as response:
                    result = json.load(response)
                if result.get("status") != "healthy":
                    failures[port] = result.get("status", "缺少 status")
                    continue
            except (OSError, URLError, ValueError) as error:
                failures[port] = str(error)
                continue
            print(f"[deploy-local] {name} ({port}) 健康。", flush=True)
            del pending[port]
        if pending:
            time.sleep(2)
    if pending:
        detail = ", ".join(f"{name} ({port}): {failures.get(port, '未就绪')}" for port, name in pending.items())
        raise ValueError(f"QuantMind HTTP 健康检查超时：{detail}")


if __name__ == "__main__":
    commands = {"version": check_version, "compose": check_compose, "quantdb": check_quantdb, "health": check_health}
    try:
        commands[sys.argv[1]](sys.argv[2])
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"[deploy-local] 错误：{error}")
