# 在 macOS 上从本地源码部署 QuantMind

在仓库根目录使用 Docker Desktop、Buildx、Compose 2.24.4 或更新版本以及 Conda 的 `quant` 环境（Python 3.12）。从当前工作树构建核心后端、数据网关和 QuantBot 的 QwenPaw 扩展。PostgreSQL、Redis、Huntly 和 RSSHub 从各自的 Docker Hub 仓库拉取。构建依赖来自 Docker Hub、Debian、PyPI、PyTorch、Microsoft Qlib 的 GitHub 发布和 Docker 官方下载站。

## 构建并启动

先预检 Docker、架构、Compose 配置、端口、数据集和 Qlib 缓存，再构建部署。`--check` 只检查本机环境和数据。首次部署生成 `.env`，重跑时复用已有 `.env` 和数据卷。

```bash
conda activate quant
bash deploy-local.sh --check
bash deploy-local.sh
```

脚本会在当前子进程激活 `quant` 运行宿主机检查。默认使用 Docker 训练。若要启用原生计算，先按 [Mac 计算说明](../docs-local/mac-compute.md) 安装依赖。

每次运行都会执行三个应用镜像的本地构建，BuildKit 可以复用缓存层。Apple Silicon 上核心后端与 Celery 共用 `quantmind-oss:local-arm64`，网关与 QwenPaw 扩展分别打上 `quantmind-data-gateway:local-arm64` 和 `quantmind-qwenpaw:local-arm64`。本地服务端口绑定到 `127.0.0.1`。Docker Desktop 的代理和镜像加速使用已有设置。

如果镜像已构建，后续初始化或启动失败，可运行 `bash deploy-local.sh --resume`，使用现有镜像继续。

脚本检查镜像架构、容器能否读取行情 Parquet，以及 Qlib 和 CPU PyTorch 能否导入。发现缺失的业务表时，先确保 RD-Agent 因子表存在，再通过 PostgreSQL 容器中的 `psql` 在单一事务中运行仓库初始化 SQL。之后检查业务表、管理员账号、Compose 服务健康以及四个核心 HTTP 服务，再同步 QuantBot 技能。`QUANTMIND_LOCAL_WAIT_TIMEOUT` 可调整等待健康的时间，默认每阶段 300 秒。`QUANTMIND_SKIP_SKILLS=true` 可跳过技能同步。

```bash
docker compose -f docker-compose.yml -f deploy/compose.local-source.yml ps
docker compose -f docker-compose.yml -f deploy/compose.local-source.yml logs --tail 100 quantmind
```

在仓库根目录启动本地 Web 前端，打开 `http://127.0.0.1:3000`。要使用 Electron 桌面端，可在安装依赖后运行 `npm run dev`。

```bash
npm install
VITE_API_URL=http://127.0.0.1:8000 npm run dev:react -w QuantMind -- --host 127.0.0.1
```

## 本地数据

默认使用 `~/.cache/modelscope/datasets/qusong0627--LightGBM_Alpha300/snapshots/master`。首次部署可用 `QUANTMIND_QUANTDB_SOURCE` 指定其他快照。脚本检查六类数据、必要表和每个 Parquet 的文件头尾，再将 `data/quantdb` 软链接到现有数据。Compose 把该路径直接挂载到核心后端、Celery 和 QwenPaw 的 `/data/quantdb`，独立训练容器也能从宿主机软链接挂载数据。重跑会复用已有目录或有效链接。手动触发 QuantDB 更新时，写入会落到链接指向的数据目录。

A 股 Qlib 缓存就绪时直接复用，首次部署由现有构建器用本地 Parquet 生成 `data/qlib/cn_data`。脚本先在临时目录生成，验收后原子落地。ModelScope 快照提供原始行情与因子，预训练模型和训练特征快照仍需按功能准备，项目本地路径分别为 `models/` 和 `db/feature_snapshots/`。

AI-IDE 回测子容器通过 `/data/qlib` 读取已生成的 Qlib 缓存，同时以只读方式挂载 `/data/quantdb`。自定义脚本可直接读取同一份 ModelScope 快照中的原始 Parquet。

## ARM64 与 AMD64

Docker Desktop 在 Linux 虚拟机中运行容器。Apple Silicon 使用原生 `linux/arm64`，CPU 版 PyTorch 使用 Linux ARM64 wheel。Qlib `0.9.7` 的 ARM 构建使用微软公开发布源码编译扩展，AMD64 继续使用 PyPI wheel。容器内的 PyTorch 使用 CPU，macOS 的 Metal/MPS 不用于这套 Linux 容器。

需要验证 AMD64 兼容性时，运行 `QUANTMIND_LOCAL_ARCH=amd64 bash deploy-local.sh`。Apple Silicon 的 Docker Desktop 会以仿真方式运行这些 AMD64 构建服务。
