# QuantMind 计算节点部署与 .env 配置手册

配套 [训练服务解耦与多机推理设计](training-inference-design.md)。**第一阶段实际可用开关请看 [Mac CPU 操作手册](mac-compute.md)。下文为完整架构的规划配置，不能直接作为当前环境配置。** 文中 IP、域名、内存和路径均为示例。此设计不要求用户提供 RTX 机器的账号密码。

## 1. 配置如何生效

一台机器一份角色配置。Mac 仓库根 `.env` 控制业务路由、Hub、端口和迁移。每台 Worker 单独使用安装目录下的 `.env`，包括本机 Mac Worker。不得将根 `.env` 分发给局域网电脑。证书与私钥只配置路径。已有 AutoDL 节点配置继续保留，不要求新节点修改 YAML。

**读取次序**　启动环境 > 本角色指定的 `.env` > 内置保守缺省值。按角色校验类型、枚举、绝对路径、允许列表和依赖。非法组合在启动时拒绝对应新功能并报出变量名，不能回落到另一台未授权机器。业务请求可以收窄运行范围，不能扩大运维授权。调度决策在提交时固化，撤销权限对在途任务立即生效。

**部署接线**　Compose 根 `.env` 只提供插值来源。拟用单独的 Compute Compose 覆盖给各服务显式传入白名单，并给本地部署脚本增加按模式加载覆盖的分支。不要把整个 `.env` 挂进 Worker。修改 Compose 环境后须重建受影响的容器实例，单纯 restart 不会刷新其环境；原生进程重载本角色配置。参考 [Docker Compose 环境变量](https://docs.docker.com/compose/how-tos/environment-variables/set-environment-variables/)。

| 角色 | 读取范围 | 挂载和权限 |
|---|---|---|
| `quantmind` 的 API / Engine | 全局模式、训练及推理路由、节点授权、数据策略、兼容开关 | 现有本机数据和模型卷，业务最终提交权 |
| 现有 `celery-worker` | 与 Engine 一致的推理路由、超时及补全参数 | 同一暂存区和模型卷。`celery-beat` 继续原调度，保持一个业务 Worker |
| 新 `compute-hub` | 网络、节点允许列表、租约、传输限额、受限 PG 连接、日志接口 | 只读授权输入快照，读写独立暂存区。无整仓库、模型库写权限及 Docker Socket |
| Mac Worker | 独立节点 `.env`、本机 CPU/MPS 和缓存策略 | 专用用户、只读冻结快照、私有工作区 |
| RTX Worker | 独立节点 `.env`、CUDA 设备、缓存和连接地址 | 只访问 Hub 和本机工作区，不读取 Mac 根配置 |

实施时建议将回环与私网映射到 Hub 容器的两个独立监听端口。例如 `127.0.0.1:18443 → hub:8443` 和 `192.168.10.20:18443 → hub:8444`。外部使用同一端口号，各监听器只接受相应节点类型的证书。未开启 LAN 时只生成第一条映射，不能用两个相同的回环映射。Mac 防火墙仅放行获准电脑，配合证书认证。Docker 内部服务通过本机 PG 和卷交接，不需要从容器内访问宿主机的 localhost。

### 1.1 已有变量和需要补齐的地方

| 已有变量 | 当前行为与拟调整 |
|---|---|
| `TRAINING_IMAGE`、`TRAINING_DOCKER_NETWORK`、`HOST_PROJECT_PATH`、`QUANTMIND_API_BASE_URL` | 保持原 Docker 路径。当前 [本地部署覆盖](../deploy/compose.local-source.yml) 指定 ARM64 镜像和项目目录。若希望由 `.env` 覆盖，需要在该覆盖文件也保留插值优先级 |
| `TRAINING_PAUSE_OTHERS`、`TRAINING_PROTECTED_NAME_PREFIXES` | [Compose](../docker-compose.yml#L144) 当前硬编码。实施时改成可插值，旧模式未配时保留原部署策略，推荐显式设为 false，并把 `qwenpaw` 纳入保护。新 Worker 永不停止其他容器 |
| `TRAIN_NTHREADS`、`TRAIN_IC_WORKERS` | [本地训练编排器](../backend/services/engine/training/local_docker_orchestrator.py#L1026) 已传给子容器，主服务 Compose 需补显式传入。原生 Worker 从自己的环境读取 |
| `TRAINING_AUTODL_HOST`、`TRAINING_AUTODL_EXEC_MODE`、`TRAINING_AUTODL_PYTHON`、`TRAINING_AUTODL_QUANTDB_DIR`、`TRAINING_MASTER_HOST` | 仅旧 SSH 路径使用。已存在的 `config/training_nodes.yaml` 优先于单节点环境回退。保持 SSH 凭据仅在原授权处 |
| `INFERENCE_BACKFILL_MAX_DAYS_PER_RUN`、`INFERENCE_BACKFILL_MERGE_EVERY_DAYS`、`INFERENCE_BACKFILL_DB_MIN_SYMBOLS` | 默认分别 30、10、1000。原逻辑保留。小池不能通过调低全市场阈值冒充完整截面 |
| `AUTO_INFERENCE_ENABLED`、`AUTO_INFERENCE_POLL_HOUR`、`AUTO_INFERENCE_POLL_MINUTE` | 只控制原自动推理调度。新计算模式不额外启动定时器 |
| `QM_QUANTDB_DATA_DIR`、`QM_TRAIN_WORKSPACE`、`QUANTDB_DATA_DIR` | 按进程真实路径注入。原生训练还需覆盖行业数据读取的 `QUANTDB_DATA_DIR`，避免沿用容器 `/tmp/quantdb_data` |

## 2. 拟新增的中心配置

统一以 `legacy` 安装，按需开启。以下为建议起步值。容量单位为 MiB/GiB，超时为秒。空允许列表表示拒绝，空目标表示禁用对应分支。路由按从左到右尝试，具体任务仍须满足授权和能力。

| 变量 | 缺省 | 语义 |
|---|---|---|
| `QM_COMPUTE_MODE` | `legacy` | `legacy` 走原路径，`hybrid` 允许新旧共存，`drain` 停止新计算派发、收尾在途任务 |
| `QM_COMPUTE_BIND_IP` | `127.0.0.1` | Hub 首个宿主绑定地址固定为回环；启用 LAN 时此项指定第二个私网地址，禁止通配 |
| `QM_COMPUTE_PORT` | `18443` | Hub 专用 HTTPS 端口 |
| `QM_COMPUTE_LAN_ENABLED` | `false` | 开启额外私网监听。必须显式配置私网地址、证书和允许节点，默认不开放 |
| `QM_COMPUTE_NODES` | 空 | 获准节点 ID 列表，以逗号分隔。证书 SAN 中身份需与该 ID 精确绑定 |
| `QM_COMPUTE_LAN_NODES` | 空 | 上述节点的远程子集。未列为 LAN 的节点仅允许本机专用入口和对应证书，部署层分离监听，不能靠请求声明来源 |
| `QM_COMPUTE_LAN_OWNERS` | 空 | 被允许向 LAN 发送数据的 `tenant_id/user_id` 列表，逗号分隔。无通配默认授权 |
| `QM_COMPUTE_LAN_EXPORT` | `none` | `none` 禁止外发，`partitions` 允许任务所需整分区。远程推理还需开启权重传输 |
| `QM_COMPUTE_LAN_MODELS` | `false` | 允许 Mac 向已授权节点发推理权重。关闭时仍可回收远端训练产物 |
| `QM_COMPUTE_CA_FILE`、`QM_COMPUTE_CERT_FILE`、`QM_COMPUTE_KEY_FILE` | 空 | Hub 的 CA、服务端证书和私钥，在 Compose 只读挂载后映射为固定容器路径 |
| `QM_COMPUTE_DB_DSN_FILE` | 空 | Hub 专用受限 PG 角色的连接文件，仅 Hub 读取 |
| `QM_COMPUTE_ROOT` | `/data/compute` | 中心容器共享暂存路径。与 `/data/training_jobs` 同一文件系统 |
| `QM_TRAIN_LOCAL_TARGET` | `docker-local` | `local` 别名的实际目标。可指定 `auto` 或单个 Worker |
| `QM_TRAIN_CPU_ROUTE` | `docker-local` | 树模型等 CPU 优先序列。用显式 CUDA 目标及能力开关才能启用 GPU 树模型 |
| `QM_TRAIN_DL_ROUTE` | `docker-local` | 深度学习优先序列，不自动添加云端或 CPU 回退 |
| `QM_INFER_INTERACTIVE_ROUTE` | `local-script` | 单日交互请求路由 |
| `QM_INFER_BATCH_ROUTE` | `local-script` | 批量推理路由，可复用远端模型缓存 |
| `QM_INFER_BACKFILL_ROUTE` | `local-script` | 默认不改变自动与手动补全路径 |
| `QM_INFER_SHADOW_TARGET` | 空 | 仅对获准的持久化请求追加只读对照计算，不影响正式请求延迟和结果。不得与正式远程任务递归触发 |
| `QM_INFER_REMOTE_COMMIT` | `false` | 远端正式结果进入本机提交流程的开关。关闭时只能影子对比，本机原路径照常 |
| `QM_INFER_BUDGET_SEC` | `30` | 交互计算总预算上限，取调用方更小值。批量和补全沿用独立业务时限 |
| `QM_COMPUTE_LEASE_SEC`、`QM_COMPUTE_RENEW_SEC` | `90`、`15` | 租期至少为续租间隔的 3 倍。Hub 告知节点 |
| `QM_COMPUTE_TRAIN_ATTEMPTS`、`QM_COMPUTE_INFER_ATTEMPTS` | `1`、`2` | 含首次执行，值大于 1 仍需分类为可重试错误 |
| `QM_COMPUTE_CHUNK_MIB`、`QM_COMPUTE_TRANSFERS` | `16`、`2` | 单块大小和每节点传输并发 |
| `QM_COMPUTE_RESULT_MAX_GIB`、`QM_COMPUTE_STAGE_TTL_HOURS` | `8`、`24` | 每个任务累计输出限额、终态暂存保留时间。收件中和未对账任务不清理 |
| `QM_COMPUTE_RUNTIME_ALLOWLIST` | 空 | 启用的运行包版本 ID，正式部署绑定签名和不可变包摘要。未授权包不接任务 |

`worker:<id>@cpu`、`worker:<id>@mps`、`worker:<id>@cuda` 指派具体设备，`@cuda` 由节点映射到获准的可见卡。`local-script` 只用于推理，`docker-local` 只用于训练。`auto` 只作为训练别名入口，不能在具体路由中递归引用。`legacy` 保留显式旧节点，`drain` 下新的普通 `local` 请求按旧 Docker 路径处理，显式新节点请求返回 503。

### 2.1 场景 A · 只使用 Mac 原生 CPU

实施后的中心根 `.env` 增量示例。以下路径均为示例，先安装运行包及证书，再开启模式。Compose 对服务端证书使用宿主文件 → 容器文件的只读映射。

```dotenv
QM_COMPUTE_MODE=hybrid
QM_COMPUTE_LAN_ENABLED=false
QM_COMPUTE_BIND_IP=127.0.0.1
QM_COMPUTE_PORT=18443
QM_COMPUTE_NODES=mac-main
QM_COMPUTE_RUNTIME_ALLOWLIST=qm-ml-v1-macos-arm64
QM_COMPUTE_CA_FILE=/Users/example/.quantmind/pki/ca.crt
QM_COMPUTE_CERT_FILE=/Users/example/.quantmind/pki/hub.crt
QM_COMPUTE_KEY_FILE=/Users/example/.quantmind/pki/hub.key
QM_COMPUTE_DB_DSN_FILE=/Users/example/.quantmind/secrets/hub-dsn
QM_TRAIN_LOCAL_TARGET=auto
QM_TRAIN_CPU_ROUTE=worker:mac-main@cpu,docker-local
QM_TRAIN_DL_ROUTE=docker-local
QM_INFER_INTERACTIVE_ROUTE=local-script
QM_INFER_BATCH_ROUTE=local-script
QM_INFER_BACKFILL_ROUTE=local-script
QM_INFER_REMOTE_COMMIT=false
TRAINING_PAUSE_OTHERS=false
TRAINING_PROTECTED_NAME_PREFIXES=quantmind,qm-train-,qwenpaw,docker-redis-,docker-mysql-,docker-es01-,docker-minio-
```

仅允许在计算开始前，因新节点离线或能力不匹配，按顺序选择已准入的旧 Docker。旧 Docker 也要通过内存检查，不能把预算不足的原生任务无条件挪给更小的虚拟机。原生路径不要求增加 Docker 内存。

### 2.2 场景 B · 打开 Mac GPU

在场景 A 上覆盖下列变量。先让 Worker 开放已通过准入的 MPS 模型。

```dotenv
QM_TRAIN_DL_ROUTE=worker:mac-main@mps,docker-local
QM_INFER_SHADOW_TARGET=worker:mac-main@mps
```

影子输出只作对比。将 `QM_INFER_SHADOW_TARGET` 置空并通过完整提交验收后，才能设置 `QM_INFER_REMOTE_COMMIT=true` 和 `QM_INFER_BATCH_ROUTE=worker:mac-main@mps,local-script`。这里的远程提交开关约束所有新 Worker 返回值，包括本机原生节点。

### 2.3 场景 C · Mac 调用局域网 RTX 电脑

假设 Mac 的保留 IP 为 `192.168.10.20`，RTX 电脑为 `192.168.10.31`。以下为场景 A 的覆盖值，节点名称、owner、域名和地址均需替换。第一步只允许远程训练及影子推理。

```dotenv
QM_COMPUTE_LAN_ENABLED=true
QM_COMPUTE_BIND_IP=192.168.10.20
QM_COMPUTE_NODES=mac-main,rtx-01
QM_COMPUTE_LAN_NODES=rtx-01
QM_COMPUTE_LAN_OWNERS=tenant-example/user-example
QM_COMPUTE_LAN_EXPORT=partitions
QM_COMPUTE_LAN_MODELS=true
QM_COMPUTE_RUNTIME_ALLOWLIST=qm-ml-v1-macos-arm64,qm-ml-v1-linux-cu128
QM_TRAIN_CPU_ROUTE=worker:mac-main@cpu,docker-local
QM_TRAIN_DL_ROUTE=worker:rtx-01@cuda,worker:mac-main@mps,docker-local
QM_INFER_SHADOW_TARGET=worker:rtx-01@cuda
QM_INFER_REMOTE_COMMIT=false
```

第二步在远程推理结果与本机对齐、写库和异常恢复验收完成后覆盖如下。树模型若没有匹配的 CUDA 能力仍走本机。

```dotenv
QM_INFER_SHADOW_TARGET=
QM_INFER_REMOTE_COMMIT=true
QM_INFER_BATCH_ROUTE=worker:rtx-01@cuda,local-script
QM_INFER_INTERACTIVE_ROUTE=local-script
QM_INFER_BACKFILL_ROUTE=local-script
```

第三步独立开启历史补全路由 `QM_INFER_BACKFILL_ROUTE=worker:rtx-01@cuda,local-script`。不修改 Beat 周期。若只希望 RTX 训练，关闭 `QM_COMPUTE_LAN_MODELS` 并清空影子目标，所有推理路由保留 `local-script`。

第二台卡所在电脑用 `rtx-02` 和独立证书。加入两个节点列表及目标路由。需要负载均衡时同优先级目标用 `|` 分组，例如 `QM_TRAIN_DL_ROUTE=worker:rtx-01@cuda|worker:rtx-02@cuda,worker:mac-main@mps`。配置解析器仅按逗号和竖线解析，禁止作为 shell 命令执行。


## 3. 每个节点自己的 Worker .env

节点进程采用专属运行目录和低权限账户。启动时先验证证书、包摘要、数据访问、磁盘、设备和库版本，再向 Hub 注册。节点证书文件只由该节点用户读取。环境变量由白名单构造后传给计算子进程，租约令牌、Hub 私钥与客户端证书均留在常驻管理进程。

### 3.1 Mac Worker

```dotenv
QM_WORKER_ID=mac-main
QM_WORKER_HUB_URL=https://localhost:18443
QM_WORKER_CA_FILE=/Users/example/.quantmind/pki/ca.crt
QM_WORKER_CERT_FILE=/Users/example/.quantmind/pki/mac-main.crt
QM_WORKER_KEY_FILE=/Users/example/.quantmind/pki/mac-main.key
QM_WORKER_RUNTIME=qm-ml-v1-macos-arm64
QM_WORKER_PYTHON=/Users/example/.quantmind/venv/bin/python
QM_WORKER_ROOT=/Users/example/.quantmind/compute
QM_WORKER_INPUT_MODE=local_snapshot
QM_WORKER_SNAPSHOT_ROOT=/Users/example/workspace/QuantMind/data/compute/snapshots
QM_WORKER_DEVICES=cpu
QM_WORKER_TRAIN_MODELS=lightgbm,xgboost,catboost
QM_WORKER_INFER_MODELS=lightgbm,xgboost,catboost
QM_WORKER_MAX_JOBS=1
QM_WORKER_MEMORY_GIB=12
QM_WORKER_RESERVE_GIB=8
QM_WORKER_CACHE_GIB=20
QM_WORKER_DUCKDB_MEMORY_GIB=2
QM_WORKER_DUCKDB_THREADS=3
QM_WORKER_PRECISION=fp32
QM_WORKER_IC_BACKEND=serial
TRAIN_NTHREADS=6
TRAIN_IC_WORKERS=1
OMP_NUM_THREADS=6
OPENBLAS_NUM_THREADS=1
MKL_NUM_THREADS=1
VECLIB_MAXIMUM_THREADS=1
PYTORCH_ENABLE_MPS_FALLBACK=0
```

第二阶段覆盖 `QM_WORKER_DEVICES=cpu,mps`，在两个模型列表按阶段加入 `nativetft`，先验证推理，再验证训练，逐步加入 `gru` 等。实际能力为配置允许集合与设备实测集合的交集。若 `local_snapshot` 无法核对清单或访问宿主快照，不得偷偷读取当前最新数据。可配置 `pull` 经本机 HTTPS 取同一清单。

将 LaunchAgent 指向 Worker 的绝对可执行文件、固定工作目录和专属配置路径。登录启动，退出先排空，异常重启时用持久化的任务 ID 查询租约；只有仍获授权的同一 attempt 可以重传，禁止重复创建子进程。先把工作区和输入快照分开，避免新任务覆盖用户原始 ModelScope 数据。

### 3.2 RTX 5070 Ti Worker · Linux 或 WSL2

```dotenv
QM_WORKER_ID=rtx-01
QM_WORKER_HUB_URL=https://qm-mac.home.arpa:18443
QM_WORKER_CA_FILE=/etc/quantmind/pki/ca.crt
QM_WORKER_CERT_FILE=/etc/quantmind/pki/rtx-01.crt
QM_WORKER_KEY_FILE=/etc/quantmind/pki/rtx-01.key
QM_WORKER_RUNTIME=qm-ml-v1-linux-cu128
QM_WORKER_PYTHON=/opt/quantmind/venv/bin/python
QM_WORKER_ROOT=/var/lib/quantmind/worker
QM_WORKER_INPUT_MODE=pull
QM_WORKER_DEVICES=cuda:0
QM_WORKER_TRAIN_MODELS=nativetft,gru
QM_WORKER_INFER_MODELS=nativetft,gru
QM_WORKER_MAX_JOBS=1
QM_WORKER_MEMORY_GIB=12
QM_WORKER_RESERVE_GIB=6
QM_WORKER_GPU_RESERVE_MIB=2048
QM_WORKER_CACHE_GIB=40
QM_WORKER_DUCKDB_MEMORY_GIB=2
QM_WORKER_DUCKDB_THREADS=4
QM_WORKER_PRECISION=fp32
QM_WORKER_IC_BACKEND=serial
QM_WORKER_INFER_MICROBATCH=128
QM_WORKER_MODEL_CACHE_SLOTS=1
QM_WORKER_MODEL_IDLE_SEC=300
CUDA_VISIBLE_DEVICES=0
TRAIN_NTHREADS=4
TRAIN_IC_WORKERS=1
OPENBLAS_NUM_THREADS=1
```

上述内存与磁盘预算只是起步示例，需根据远端实际可用资源调低。训练 batch、学习率和随机种子仍从提交配置读取，`QM_WORKER_INFER_MICROBATCH` 仅影响推理。使用 Linux 系统服务或 WSL2 中受控的用户服务保持在线。节点可以随时排空并关机，未上传的任务不能标记完成。

### 3.3 Worker 配置语义

| 变量组 | 校验及行为 |
|---|---|
| `QM_WORKER_ID`、`HUB_URL`、`CA_FILE`、`CERT_FILE`、`KEY_FILE`、`RUNTIME`、`PYTHON`、`ROOT` | 本表短名均带 `QM_WORKER_` 前缀。必填。仅允许 HTTPS、合法节点 ID、受管绝对路径和已验签运行包 |
| `INPUT_MODE`、`SNAPSHOT_ROOT` | 缺省 `pull`。`local_snapshot` 仅本机使用且必须配置快照根目录 |
| `DEVICES`、`TRAIN_MODELS`、`INFER_MODELS` | 显式允许，未列出则不接单。能力按任务、模型、设备区分，CUDA 的编号以进程可见编号为准 |
| `MAX_JOBS`、`MEMORY_GIB`、`RESERVE_GIB`、`GPU_RESERVE_MIB` | 并发默认 1，内存预算与安全余量必须配置，独立 GPU 默认保留 2048 MiB。内存不足拒绝认领 |
| `CACHE_GIB`、`DUCKDB_MEMORY_GIB`、`DUCKDB_THREADS` | 默认 20、2、3。查询参数需要新增读取接线。缓存配额不含在途上传，另行检查工作区可用空间 |
| `PRECISION`、`IC_BACKEND` | 初始仅 `fp32` 和 `serial`。后续按实测增加 `amp`、`spawn_mmap`、`rust`。不支持的枚举拒绝启动，不能静默替换 |
| `INFER_MICROBATCH`、`MODEL_CACHE_SLOTS`、`MODEL_IDLE_SEC` | 默认 1、0、300。先用单进程基线，批处理和常驻服务验收后再用示例的 128 和 1；超时或显存不足释放模型 |

### 3.4 独立优化开关

首期默认全部关闭，后续在 Worker 角色 `.env` 单独开启。运行包未包含相应实现时禁止上报能力。影响结果的开关纳入实现版本和缓存键。

| 开关 | 目的 |
|---|---|
| `QM_WORKER_ARROW_BATCHES=false` | 分批读取、减少 DataFrame 峰值 |
| `QM_WORKER_REUSE_MATRIX=false` | 同配置共享预处理矩阵 |
| `QM_WORKER_SINGLE_PREDICT=false` | 统一全窗口预测后按索引拆分，减少重复计算 |
| `QM_WORKER_CUDA_TREES=false` | 允许已单独验证的 GPU 树模型，仍受节点模型列表与实际构建限制 |

## 4. 上线、观测与回退

### 4.1 分段启用

| 阶段 | 操作 | 继续的条件 |
|---|---|---|
| 0 旧链路基线 | 发布所需因子目录，核对训练镜像、资源和数据窗口。固定一份股票池、分段与配置 | 旧 Docker 产物可注册、可回测、可推理，AutoDL 旧入口保持原行为 |
| 1 Mac CPU | 新增计算表、Hub 回环入口、Mac Worker，先指定小范围任务再切 `local` 别名 | 无额外训练容器，主服务重启不重复调度，主机无持续换页，不停止 qwenpaw |
| 2 Mac MPS | 开放已验证模型和 FP32，逐步启用组批 | 日志、网络参数与输入张量均证明确实使用 MPS。保存后能在本机 CPU 加载 |
| 3 RTX 训练 | 准备 LAN DNS、单节点证书、私网防火墙、分区授权和 CUDA Worker | 增量传输可续传，断网迟到回传被拒绝，Mac 可离线查看、回测和加载权重 |
| 4 影子推理 | 对同一授权模型和数据日比较本地与 RTX 输出，正式结果仍由本机产生 | 代码集合、方向、日期、排序和数值达标，影子结果没有业务写入 |
| 5 正式远端推理 | 先批量，再按需补全，最后评估交互。每次只切一个路由 | 处理重复完成、取消、旧模型、合并失败和部分截面正确，端到端延迟满足预算 |
| 6 可选全面解耦 | 将旧 Docker 编排放入仅限本机、受控的执行代理，旧 SSH 放入只托管远端凭据的代理 | 旧路径完成回调、恢复和取消兼容后，再移除 API 为训练持有的 Socket 与 SSH 权限。先审计其他使用方 |

### 4.2 验收清单

仅描述验收方法，不向项目新增回归测试代码文件。用固定数据、相同特征顺序、相同切分和相同模型权重进行比较。不同设备各自重训的模型不要求逐项权重相等。

- **正确性**　训练样本、切分、标签、有效股票池和入选因子逐项核对。相同权重推理要求日期和有效股票集合一致，重复代码及非有限分数为零。FP32 起始门槛建议 `abs(diff) ≤ 1e-5 + 1e-4 × abs(reference)`，按模型和分数尺度校准。近似并列单独核查 Top-K 边界，差异触及实际选股时不自动放量。独立训练比较多次 IC、Rank ICIR 和质量门禁分布。
- **可靠性**　断开 LAN、Mac 睡眠、重启 Hub、重复 finish、取消后迟到上传、配置检查失败、磁盘满和 GPU OOM 各核验一次。期望每个训练 run 只有一个最终登记、未验证文件不入库、失效任务无写入权限。
- **推理一致性**　模拟分数提交后文件合并失败，任务必须失败或处于待修复状态。下一次只从已有分数重建文件，不能重复增加分数行。两天并发合并不能丢日期。单股、股票池和影子推理不覆盖全市场文件。
- **性能**　记录冷启动及热缓存的排队、传输字节、DuckDB、IC、拟合、全量预测、校验、注册及总耗时。记录峰值 RSS、统一内存压力、GPU 分配、缓存命中、推理 P50/P95 与任务失败率。至少比较同一负载的多轮数据，分开看小池、全市场和连续多日。实际收益未测量前不承诺倍率。
- **安全**　未知证书、已撤销节点、错误 owner、越权输入对象及未声明结果全部被拒绝。Mac 只开放获准的专用私网端口。检查节点运行日志和模型目录均无凭据。

### 4.3 快速诊断

| 现象 | 首先检查 |
|---|---|
| 训练页有数据却无法提交 | A 股映射是否已发布、字段发现缓存、实际覆盖和节点就绪状态 |
| 选 Mac 仍起 Docker | 页面传入 `local`、别名解析、Compose 容器实际生效值、是否因能力不符走了允许的回退 |
| RTX 在线但不接单 | auth owner、节点证书、运行包、缓存剩余空间、GPU 余量、模型及任务能力交集 |
| GPU 可见但推理仍在 CPU | Qlib 的 `GPU=-1`、模板版本、权重加载后实际设备、输入设备、是否仍在影子模式 |
| 上传完但模型没出现 | `staged` 与 `committing` 回执、模型摘要、重建的兼容文件、质量门禁和注册错误 |
| 同一日反复推理 | PG 覆盖、数据日与生效日映射、合并返回行数、完成标记及旧 attempt 是否失效 |

### 4.4 回退顺序

1. 先清空影子目标，将推理路由恢复 `local-script`，训练别名恢复 `docker-local`。`QM_COMPUTE_MODE=drain` 阻止新任务进入新路径。现有任务按创建时的路由继续收尾；紧急撤销则拒绝对应节点并使在途凭据失效。
2. 核对所有 `running/uploading/staged/committing` 的任务，完成或明确取消。已落库的推理仅修复文件和回执。不要删除缓存、工作区或模型来模拟回退。
3. 设置 `QM_INFER_REMOTE_COMMIT=false`、`QM_COMPUTE_LAN_ENABLED=false`、`QM_COMPUTE_MODE=legacy`，撤销 LAN 端口，停用 Worker 和 Hub。保持计算表和日志，保留已验收的模型。若新模型不能在旧推理模板加载，先恢复先前默认模型和策略绑定，再回退应用版本。
4. 回退不恢复停止无关容器的行为。独立确认 `TRAINING_PAUSE_OTHERS=false` 已由实施后的 Compose 传入。

