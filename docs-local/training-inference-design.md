# QuantMind 训练服务解耦与多机推理设计

**状态**　架构设计提案 v1。第一阶段已落地 [Mac CPU 训练与推理](mac-compute.md)，采用本机目录交接。下文的 HTTPS Hub、MPS、远端 Worker 仍为设计。依据当前 `dev-mac` 工作区（基线 `94e1d826`，含本地 ARM64 部署覆盖）。文中“拟新增”的组件、接口、表和环境变量均未上线。配置样例见 [部署与环境变量手册](training-inference-env.md)。

**建议决策**　Mac 保管数据、模型和业务状态。新增一个轻量的计算协调服务，Mac 原生进程和局域网 RTX 电脑主动向它领取任务。优先让 LightGBM 跑 Mac CPU，让大型时序模型在通过验证的 RTX 上训练，让低延迟推理留在本机。Mac GPU 先接入可以直接控制网络与张量的 NativeTFT，逐个验证 Qlib 模型。已有 Docker 和 AutoDL 保留原入口，按配置分批迁移。

## 1. 边界与运行场景

| 使用场景 | 建议执行位置 | Mac 最终持有的结果 |
|---|---|---|
| 本机 A 股 LightGBM 训练 | macOS 原生 CPU，原始数据只读挂载或本机快照 | 模型、全窗口预测、评估、元数据 |
| 本机深度学习 | CPU 准备数据，MPS 训练与批量预测，CPU 评估 | 与其他设备相同的可移植权重及产物 |
| 局域网 RTX 5070 Ti 训练 | 远端 Linux 或 Windows WSL2 上的 CUDA Worker | 下载校验后由 Mac 注册，可离线使用 |
| RTX 批量预测、历史补全 | 中心派发带历史窗口的逐日计算，节点复用模型缓存 | 每日分数、原推理记录与本机历史文件 |
| 单股或交互推理 | 默认现有本机执行，显式允许后才远程 | 原 API 响应，遵守 `persist` 和股票池范围 |
| 已有 Docker / AutoDL | 默认继续旧编排器，保留 `ssh_docker` 和 `native_python` | 原回调与注册路径 |

首期只扩展 **A 股 QuantDB 直读、受管模型模板、单模型**。多市场、旧快照、分位模型、Stacking、自定义推理代码均保留可用的旧路径。新节点显式指定而能力不符时返回明确错误。一个训练任务只在一个节点上执行。多台电脑可同时执行不同任务，暂不拆分同一模型做跨机梯度同步。行情、回测、交易、策略存储、自动推理调度周期均不随本设计改变。

### 1.1 已核实的接入点

| 现状及源码 | 对改造的约束 |
|---|---|
| [训练页面](../electron/src/pages/ModelTrainingPage.tsx#L565) 经 [客户端](../electron/src/services/modelTrainingService.ts#L623) 调 `POST /api/v1/models/run-training`，取 `runId` 后轮询 | 保留请求、响应、日志和取消接口。页面会主动传 `local`，仅改后端缺省值无法切换 |
| [统一提交](../backend/services/api/routers/admin/admin_training_utils.py#L820) 先校验、写 `admin_training_jobs`，再 [REGISTRY.register](../backend/services/engine/training/orchestrator_base.py) 创建进程内任务 | 新分支在原数据库事务中持久化计算请求。保留管理员、MCP、滚动重训、单模型接口共用的校验 |
| [节点工厂](../backend/services/engine/training/orchestrator_base.py#L26) 只识别 `autodl*`，其他值落本地 Docker。[窗口探针](../backend/services/engine/training/window_probe.py#L197) 把非 `local` 视作 SSH | 新节点在两处判断前统一解析，不能只加一个工厂分支 |
| [本地 Docker](../backend/services/engine/training/local_docker_orchestrator.py#L692) 每任务一个容器。[远程 SSH](../backend/services/engine/training/remote_ssh_orchestrator.py#L373) 可跑 Python 或 Docker，有自己的数据同步、拉回和重连逻辑 | 首期原样保留两条分支，新 Worker 共用独立任务协议。迁移前 API 仍需旧权限 |
| [训练入口](../docker/training/train.py#L955) 消费 [TrainingConfig](../backend/shared/training/schemas.py#L146)。[模型注册](../backend/shared/model_registry.py#L1472) 从 `/data/training_jobs/{run_id}` 等固定位置复制产物 | 复用配置和注册器，新增外层执行描述。新字段不可随意塞进会忽略未知字段的训练 schema |
| [单日推理](../backend/services/api/routers/model_training.py#L2023) 与 [批量编排](../backend/services/engine/inference/batch_orchestrator.py#L480) 经路由调用 [InferenceScriptRunner](../backend/services/engine/inference/script_runner.py#L1045)。[缺口补全](../backend/services/engine/inference/gap_backfill.py#L547) 也能直接调用 runner | 在 runner 中替换计算子进程。只改页面或 `router_service` 会漏掉自动补全 |
| [已有推理任务](../backend/services/engine/inference/jobs.py) 有 owner、幂等键和取消语义。单日同步调用也存在 | 复用已有业务任务 ID，按需增加计算子任务。不能要求所有入口先改成异步 API |

### 1.2 本机检查基线

当前 Mac 为 Apple Silicon，12 核、32 GiB。Docker 虚拟机为 Linux ARM64，8 核、约 7.75 GiB，当前镜像 `quantmind-oss:local-arm64` 的 PyTorch 是 CPU 构建。项目读取器能识别 `l1_factors` 的 2648 个分区文件、120 个字段，覆盖 2016-01-04 至 2026-11-27。检查时数据库没有已发布的 A 股因子目录，正式提交前需完成管理后台「训练服务 → 数据发布 → 字段发现 → 新建草稿 → 发布此草稿」。这个步骤在 Mac 上完成一次即可。

现有 [Compose](../docker-compose.yml#L144) 写死 `TRAINING_PAUSE_OTHERS=true` 且覆盖 Python 默认保护名单，实际未覆盖 `qwenpaw`。现有 [内存上限计算](../backend/services/engine/training/local_docker_orchestrator.py#L59) 最低给出 20 GiB，[DuckDB 查询](../backend/services/engine/data_platform/quantdb_factor_reader.py#L609) 固定 8GB、4 线程。这些数值都不能当作这台 Mac 的可用内存。新执行器不允许停止无关容器。旧路径的配置处理见配套手册。

## 2. 拓扑与职责

```mermaid
flowchart TB
  UI["Electron / Web / MCP"] --> API["Mac 上的 QuantMind API"]
  API --> DB[("本机 PostgreSQL 业务任务和计算请求")]
  ORIG["现有 Engine / 唯一 Celery Worker"] --> DB
  API --> LEG["保留本地 Docker 与 AutoDL SSH"]
  HUB["新增 compute-hub · Mac 上的独立 Compose 服务"] --> DB
  HUB --> STORE["本机输入快照及结果暂存区"]
  HUB --> LOG["现有 Redis 日志流"]
  MAC["macOS 原生 Worker · CPU / MPS"] -->|"主动领取与回传"| HUB
  LAN["局域网 Worker · RTX CUDA"] -->|"主动连接 mTLS"| HUB
  API --> FINAL["本机注册器及推理提交逻辑"]
  ORIG --> FINAL
  FINAL --> STORE
  FINAL --> DB
```

**本机业务服务**负责鉴权、选择模型、交易日、数据源、股票池、固定配置、质量门禁、模型注册和信号发布。计算节点没有数据库、Redis 或交易权限。训练成功也不能直接切换生产模型。

**compute-hub** 独立进程，提供窄接口、领取租约、节点状态、传输和暂存。首期使用已有 PostgreSQL 的事务和 `FOR UPDATE SKIP LOCKED`，避免再引入一个必须保持一致的消息队列。Redis 只承载现有日志和可选唤醒信号，丢失通知仍能轮询恢复。不再启动 Celery Worker，不消费 `qlib_backtest_srv`。Hub 不挂 Docker Socket、不持有 AutoDL 私钥、无模型注册目录写权限。

**计算 Worker** 常驻负责心跳和缓存，训练按任务启动隔离子进程，推理先用独立进程再按需增加常驻模型池。Worker 只执行随版本发布、白名单内的训练入口和推理模板，任务不能携带 shell、用户 Python、下载地址或任意文件路径。

**本机准备器**与结果收件器共用本机受信任进程。按任务记录构建输入快照，在 `/data/compute/snapshots` 暂存经授权的只读对象；Hub 的可写挂载只覆盖 incoming、分块回执和日志暂存子目录。计算节点不接触原模型库。

**本机结果处理**分两条。训练由 API 内部短周期收件器认领已暂存结果，复用原业务完成函数。推理由原调用方等待计算结果并继续原流程。收件器只处理短事务和注册，可恢复，不维持数小时训练协程。后续可将收件器放到独立中心进程，接口不变。

### 2.1 网络方向

- Mac 原生 Worker 访问 `https://localhost:18443`。局域网电脑访问示例 `https://qm-mac.home.arpa:18443`，域名在内网解析为 Mac 保留地址。两者连接同一 Hub，证书 SAN 覆盖实际访问名。
- Mac 只发布 Hub 专用端口到回环地址及显式指定的 LAN 地址。保留现有业务端口的回环绑定。局域网电脑只需主动出站 HTTPS，无需开放 SSH、Docker API、共享磁盘、5432 或 6379。
- Hub 在 Mac Docker 内通过共享卷读取允许的数据目录，写 `/data/compute`。API、Engine、Celery 只需要看到本机共享暂存区。Mac 原生 Worker 可直接读取同一份冻结数据，不能把容器路径当成宿主机路径。
- 旧 AutoDL 仍按原 SSH 连接方向运行。新 RTX 节点无需 `TRAINING_MASTER_HOST`，也没有理由拿到业务回调密钥。

## 3. 最小改动的接入方案

### 3.1 路由规则

1. `QM_COMPUTE_MODE=legacy` 时保持原有入口和运行方式。新增节点前缀在关闭时直接提示未启用，禁止静默落到本地 Docker。
2. `hybrid` 下，显式 `autodl-*` 仍走旧 SSH，`docker-local` 明确走旧本机 Docker。已有 `local` 是可配置的兼容别名，默认仍指向 Docker。设置 `QM_TRAIN_LOCAL_TARGET=auto` 后，老前端无需改请求即可调度新节点。配置切换必须记录“请求节点”和“实际节点”，在原日志首行展示。
3. 可选的明确节点使用 `worker:mac-main`、`worker:rtx-01`。区分逻辑节点与设备，例如 `worker:mac-main@cpu`、`worker:mac-main@mps`。先校验节点访问范围，再看作业类型、模型、市场、模板版本、实际设备和资源。未知节点拒绝。显式指定不切换设备或机器。
4. `auto` 先按本机允许列表过滤，再按模型偏好排序。树模型优先 Mac CPU。深度学习训练建议 RTX → 已验证的 MPS → 明确允许的 CPU。低延迟推理默认本机。只有开启 LAN 且允许对应数据、模型离开本机时才可发往 RTX。不得自动转发到云上。
5. 先按逻辑节点确定数据权威。所有新 Worker 均以 Mac 的数据窗口为准，先执行原 `local` 探针和切分，节点用同一份清单核验。旧 AutoDL 保留自身 SSH 窗口探针。两者不可在一次重试中混用。回退只发生在允许的路由内，旧 Docker 的回退仅在写任务记录前决定。已开始训练的任务不自动降级重训。
6. 首期不改前端。若开放节点选择，在现有节点列表合并健康节点并映射旧 `readiness` 字段，明确标注 `local` 实际目标。现有页面会自动改选就绪节点，需禁止其跨越本机/局域网/云端授权范围。不要让一个未通过准入的 LAN 节点被自动选中。

### 3.2 计划修改边界

| 位置 | 最小接入动作 |
|---|---|
| 新增独立 `compute-hub`、`compute-worker` 和小型 `compute-contracts` 包 | 将租约、传输、设备探测、缓存、进程管理集中于新模块，避免散入训练算法 |
| [admin_training_utils.py](../backend/services/api/routers/admin/admin_training_utils.py#L820) | 增加路由决策，在原训练记录事务内插入计算请求。只有旧分支继续 `REGISTRY.register`。取消按执行后端分流 |
| [local_docker_orchestrator.py](../backend/services/engine/training/local_docker_orchestrator.py#L507) | 抽出纯配置构建函数，输入为校验后的参数、已解析的池和数据描述。剥离 Docker 初始化、绝对路径与密钥。旧类包装并注入原挂载和回调 |
| [window_probe.py](../backend/services/engine/training/window_probe.py)、[节点状态](../backend/services/engine/training/node_manager.py)、[训练路由](../backend/services/api/routers/model_training.py#L682) | 窗口预览和提交共用路由解析器。首期用 `local` 别名即可，节点 UI 后置 |
| [API 生命周期](../backend/services/api/main.py#L127)、[旧任务恢复](../backend/services/engine/training/run_reconciler.py) | 开启新模式时挂接收件器，旧恢复器和清理器明确跳过新任务。已提交任务按持久化的后端恢复，禁止重复派发 |
| [完成回调](../backend/services/api/routers/admin/admin_training_utils.py#L1159) | 分离外部回调认证、共享业务完成、旧容器回收。新任务仅由本机收件器完成，旧回调不能越过租约或使已取消任务复活 |
| [script_runner.py](../backend/services/engine/inference/script_runner.py#L1066) | 抽出 `execute_compute(request)`，根据配置选择现有子进程或新计算节点，统一返回原信号 JSON 和退出语义 |
| [router_service.py](../backend/services/engine/inference/router_service.py#L585)、[gap_backfill.py](../backend/services/engine/inference/gap_backfill.py#L474) | 统一全市场提交状态、合并锁和失败传播，保留批量合并。启用远程持久化前完成 |
| 训练脚本、[推理模板](../backend/services/engine/inference/templates/inference_parquet.py#L137)、[并行 IC](../docker/training/parallel_utils.py#L235) | 设备适配、按平台选择并行方式、路径解析。保留训练参数和算法口径 |
| Compose 与部署覆盖 | 新增可选 Hub 服务、独立卷和环境变量白名单。关闭新功能不要求安装原生 Worker |

首期保留原仓库训练源码作为唯一实现。运行包按版本收录 `train.py`、`preprocessing.py`、`parallel_utils.py`、`data/`、`model_trainers/`、`diagnostics/`、推理模板和依赖的 backend 模块。维持现有导入路径，验证 `QuantDBFactorReader`、`StockCodeUtil`、schema 和行业数据依赖可在无业务凭据环境导入。当前 [Dockerfile.trainer](../docker/Dockerfile.trainer) 复制列表遗漏 `parallel_utils.py`，独立打包要补齐；`pyqlib` 的探测模块名是 `qlib`。节点安装锁定版本的运行包，任务启动时不执行 pip，也不从 Mac 同步整份仓库。


## 4. 任务协议、可靠性与隔离

### 4.1 数据模型与状态机

拟增加独立表，使用增量迁移，不改变已有业务表必填列。所有时刻为带时区 UTC，JSON 带 `Z`，交易日是市场日历中的日期。

| 表 | 核心字段及唯一约束 |
|---|---|
| `qm_compute_nodes` | `node_id` 主键、证书身份、允许运行的任务与租户、平台、协议/包版本、能力、资源、最后心跳、是否排空。权限由中心配置，不能由节点自报扩大 |
| `qm_compute_tasks` | `task_id` 主键、`kind`、租户、用户、业务 ID、子任务键、执行后端、路由策略快照、输入清单摘要、状态、优先级、截止时间、当前 attempt、取消标记。唯一键 `(tenant,user,kind,business_id,part_key)` |
| `qm_compute_attempts` | `(task_id,attempt)` 唯一，记录 `node_id`、随机租约凭证摘要、到期时间、实际设备、资源预留、进度序号、错误与结果摘要。保存每次重试记录 |
| `qm_compute_receipts` | `(task_id,phase)` 唯一，持有获胜 attempt、清单摘要、提交阶段、模型 ID 或推理 run_id。用于断点恢复和幂等提交 |

中心创建训练记录和计算任务在同一事务完成。任务先处于 `preparing`，由中心准备器生成不可变输入清单，成功后变为 `queued`。磁盘 I/O 不放在数据库长事务里。准备中断由超时扫描重入。对外继续显示原 `runId`，内部 `task_id` 不能替代业务 ID。相同参数有意重复训练仍创建新 run。中心准备器可为各调用进程提供统一的快照生成函数。推理请求在线程内等待，不能让持有的数据库连接贯穿等待期。

```text
preparing → queued → leased → running → uploading → staged → committing → succeeded
                       │          │          │                    └→ retry_commit / failed
                       └──────────┴──────────┴→ expired → queued / failed
提交开始前可取消 → cancelling → cancelled
```

- 训练状态映射依次为 `pending`、`provisioning`、`running`、`waiting_callback`、`completed/failed/cancelled`。`staged` 只代表文件验证完成。候选模型沿用原质量门禁，训练完成与生产激活分开表示。
- 节点长轮询领任务，Hub 在一个短事务中锁定节点资源和符合条件的任务，按优先级、排队时间选取，递增 attempt 并签发租约。Hub 使用数据库时间。例值为节点每 10 秒心跳、每 15 秒续租、租约 90 秒。传输过程中独立续租。任务总时限和租约分别计时，不能用心跳无限延长任务。
- 每次写日志、上传、完成均校验 `task_id + attempt + node_id + lease_token` 和当前状态。迟到结果返回 409，不覆盖新结果。日志按 `attempt + seq` 去重，转发到原训练日志流，过滤口令和绝对路径。
- 训练默认 1 次尝试。网络短断先续传同一 attempt，租约过期后停止本次计算并标记可人工重试。推理可在预算内再算一次，但先核对已有提交凭据。校验失败、数据不足、模型不匹配直接失败，不换节点掩盖错误。
- 取消和进入 `committing` 使用同一行条件更新，只有一个动作能成功。取消成功先吊销提交资格，Worker 在续租响应收到取消后结束子进程组，确认退出或等待租约过期后释放资源。提交已开始则返回“正在提交，无法取消”，不删除已写入的结果。
- Mac 休眠或 Hub 重启后，节点先尝试同一租约重新握手。超过租期必须隔离旧产物，禁止自行继续上传。已 `staged` 的任务由本机继续，不能因节点下线再跑训练。提交失败只重试提交。重启时先检查已有模型注册和信号事务，必要时进入人工核对，不能无条件重算。

### 4.2 拟新增的内部 HTTPS 接口

仅 Worker 侧访问，路径前缀 `/compute/v1`。传输层使用节点证书，任务级租约放在请求头，不出现在 URL、配置文件或可见日志里。

| 方法与路径 | 行为 |
|---|---|
| `POST /nodes/heartbeat` | 认证节点，报告设备、可用内存、缓存摘要、运行包和健康状态，返回允许的并发与排空指令 |
| `POST /tasks/claim` | 长轮询，200 返回描述和凭证，204 表示无任务，429 按退避等待 |
| `POST /tasks/{id}/renew` | 续租、报告实际设备和阶段，返回截止时间及取消指令 |
| `POST /tasks/{id}/events` | 按序号批量上报脱敏日志、耗时、资源峰值 |
| `GET /tasks/{id}/inputs/{blob_id}` | 只读当前清单授权的对象，支持 HTTP Range、ETag 和本地缓存 |
| `PUT /tasks/{id}/outputs/{file_id}/parts/{n}` | 按序号分块写入，校验长度和摘要，同块同内容重传幂等，冲突返回 409 |
| `GET /tasks/{id}/outputs` | 查询当前 attempt 已收到的块，用于断线续传 |
| `POST /tasks/{id}/finish` | 提交结果清单，中心核验后原子转 `staged`。同一成功提交凭证和相同摘要可重取回执，不同摘要拒绝 |
| `POST /tasks/{id}/fail` | 结构化错误、阶段、可重试原因、最后日志序号。Hub 决定是否重试 |

训练任务描述示意如下，摘要作了缩写。路径由节点在本次隔离工作区生成。

```json
{
  "protocol": 1,
  "task_id": "compute_001",
  "kind": "train",
  "business_id": "train_example_001",
  "attempt": 1,
  "node_id": "rtx-01",
  "device": "cuda:0",
  "runtime_id": "qm-ml-v1-linux-cu128",
  "config_ref": "cfg_001",
  "input_manifest": "sha256:…",
  "expected_outputs": ["model.pth", "metadata.json", "pred.parquet", "result.json"],
  "deadline_utc": "2026-12-27T06:00:00Z"
}
```

租户与用户从本机记录解析。Worker 只能使用中心签发的任务作用域，无权指定本机结果目录或变更 owner。版本不兼容在领取前拦截。`TrainingConfig` 只承载算法配置，硬件、传输、租约和资源全部进入外层描述。中心另存完整的请求快照，节点只拿脱敏后的配置。

### 4.3 信任边界

局域网只接入用户管理的可信设备。每台机器单独签发客户端证书，Hub 校验私有 CA、有效期、身份和允许列表，节点校验 Hub 证书及主机名。私钥仅保留在对应设备。离线撤销节点时同时吊销租约，轮换证书可暂时信任新旧 CA。mTLS 提供双向身份校验，不能保证节点算出的分数正确，仍需验收与抽样复核。参考 [OWASP 双向 TLS](https://cheatsheetseries.owasp.org/cheatsheets/Transport_Layer_Security_Cheat_Sheet.html#client-certificates-and-mutual-tls)。

Hub 使用受限数据库角色，只能操作计算表和必要的只读视图。节点永远拿不到根 `.env`、`INTERNAL_CALL_SECRET`、用户 JWT、交易账户、数据库、Redis 或云端密钥。拒绝绝对路径、`..`、符号链接、未声明文件、任意压缩包和过量上传。文件分块及整文件均校验 SHA-256。数据摘要用于发现损坏和版本差异，不能代替来源认证。中心在隔离进程中检查模型格式和大小，禁止自动执行外部脚本或反序列化来源不明的 pickle。

## 5. 数据如何抵达其他电脑

### 5.1 清单和缓存

Mac 是新执行器的唯一数据权威。输入清单包括市场、交易日序列、数据源、发布版本、字段顺序和映射、schema 摘要、覆盖日期、行情补给表、行业表、股票池成分及校验和、预处理版本、训练切分、标签参数和文件列表。每个文件记录逻辑数据集、分区、大小和内容摘要。以 [现有推理契约](../backend/shared/inference_contract.py) 的日截面摘要作可选一致性核对。

1. 先按实际读取代码确定分区集合。训练需含 [loading.py](../docker/training/data/loading.py#L195) 的前后缓冲、标签所需 T+1 至 T+1+H 行情、节假日和覆盖边界。按实际交易序列检查有效样本，禁止缺分区时擅自缩短窗口或换源。推理树模型取数据日所需分区，时序模型取截止该日的 `step_len` 个有效交易日及所需辅助表，不能取未来日期。
2. 本机可以通过只读快照或版本目录共享文件。数据更新时锁定版本，复制或克隆会被覆盖的文件，核验后再发任务。硬链接仅适用于写入方始终原子替换的文件。若不能冻结，检测到更改就报 `INPUT_CHANGED`。
3. RTX 节点根据清单检查本地 SSD 内容缓存，只拉缺失或已变更的分区。按原 QuantDB 目录结构在独立工作区组装只读视图。按日期打包小文件时保留逐文件摘要和大小限制。数据缓存按授权域隔离，模型按租户、用户、模型摘要和运行版本隔离。超出配额先清理无引用的旧缓存。
4. **首期传原始分区**，能最大限度复用读取器，但分区可能含未选股票和字段。仅授权整分区可离开 Mac 时启用。仅获准传选中字段时拒绝该路由，后续新增中心裁剪模式，显式校验裁剪前后截面、排序和因子映射。不得借股票池裁剪改变全市场标准化结果。
5. 建议默认传输块 16 MiB、并发 2，缓存对象提交前写 `.part` 后原子改名。训练期间租约固定引用，禁止清理。网络断开只重传缺块。没有共享 SMB/NFS 依赖，也不直接将模型目录对外开放。

**传输成本示例**　若首次要复制 7 GiB，实测有效带宽假设为 100 MiB/s，仅传输就约 72 秒。若下次只有 20 MiB 增量，数据传输约 0.2 秒。还需计算校验、装载、排队及回传时间。调度使用 `排队 + 缺失字节 / 实测吞吐 + 预计计算 + 回传 + 本机提交` 的全流程时间。优先把重复训练分给缓存命中的节点。

### 5.2 训练回传与注册

```mermaid
sequenceDiagram
  participant A as Mac API
  participant H as Hub
  participant W as RTX 或 Mac Worker
  participant R as Mac 模型注册器
  A->>H: 经同一 PG 事务提交计算任务
  W->>H: 领取租约和输入清单
  W->>H: 拉取缺失数据
  W->>W: 生成本地 config.yaml 并执行 train.py
  W->>H: 续租、进度、分块上传
  W->>H: finish 和输出摘要
  H->>H: 核验并标记 staged
  A->>H: 本机收件器认领暂存结果
  A->>R: 校验任务归属、产物与质量门禁
  R-->>A: 返回 model_id 及 ready 或 candidate
  A-->>H: 记录提交回执
```

执行包生成 `config.yaml` 时把 `data.local_dir`、`data.quantdb_dir`、`output.result_path`、缓存路径改为节点工作区的真实路径，`callback.url` 与 `callback.secret` 均留空。训练脚本写本地 `result.json`，Worker 检查退出码、业务状态、必要文件后调用 Hub。`OutputCfg` 当前未声明 `workspace`，依靠绝对 `result_path` 的父目录定位，并同步设置 `QM_TRAIN_WORKSPACE`。统一模板随包提供，缺失时新路径直接拒绝。

| 产物 | 处理方式 |
|---|---|
| `model.lgb`、`model.xgb`、`model.cbm` | 按模型类型检查一个预期主文件。在本机隔离加载并用固定样本试预测 |
| `model.pth` | 保存迁移到 CPU 的纯张量 state_dict，附网络结构标识、参数和归一化信息。仅允许已知结构和受限权重读取，禁止通用对象加载 |
| `metadata.json`、`result.json`、`pred.parquet` | 核对 run、模型类型、字段顺序、时间、数据摘要、样本覆盖、非有限值、重复键、指标和预测方向。清理远端绝对路径，保留原业务结果字段 |
| `pred.pkl`、`inference.py`、`config.yaml` | 局域网不接收。Mac 从验证后的预测按现有 Qlib 索引与列格式重建 `pred.pkl`，用本机受管模板生成脚本，写脱敏配置。再执行原必需产物检查 |
| `model.pkl`、`meta_model.pkl`、自定义代码 | 新 LAN 路径默认禁用。旧可信本地路径继续支持。需要可验证的安全格式及等价评估后再开放 |
| `shap_summary.csv` 等 | 按配置校验格式与上限。可选解释失败需明确标记，不能伪造结果 |

中心落盘顺序为 `/data/compute/incoming/{task_id}/{attempt}` → 校验并组装 → 同文件系统临时目录原子发布到 `/data/training_jobs/{run_id}` → 调用现有 `register_model_from_training_run`。若已有同名工作区，先对比提交回执和摘要，冲突转人工核对。禁止将节点文件直接覆盖现有生产模型。

本机按原注册器构造确定性 `model_id`。崩溃在模型注册与写回执之间时，先按 owner、run、模型 ID 和产物摘要查证，匹配则补写回执，不重复激活；注册未完成则从已验收文件恢复。沿用候选模型门禁和原有默认模型选择。重建 `pred.pkl` 时的代码格式转换仅限 Qlib 桥接边界。参见 [训练产物实现](../docker/training/train.py#L1420) 和 [PyTorch 模型加载安全说明](https://docs.pytorch.org/docs/2.9/generated/torch.load.html)。


## 6. 推理如何调用 RTX 并返回本机

### 6.1 只替换计算步骤

```text
本机解析 owner / model_id / 日历 / 数据就绪
    → runner 准备原脚本输入
    → 本地子进程 或 compute-hub 派发
    → 返回原模板语义的信号 JSON
    → 本机验证、股票池和单股过滤、构造 ExecutionResult
    → 按调用范围落库、合并、发布
```

在 [runner](../backend/services/engine/inference/script_runner.py#L1066) 的 `subprocess.run` 周围建立执行接口。远程适配器将验证后的输出原子写入本机该次请求的临时文件，沿用 `_parse_signals` 后续路径。无需在远端安装 API、PostgreSQL、Redis、行情服务或交易软件。显式传递 `purpose=interactive|batch|backfill|shadow`，缺失时保守按交互处理。单日 API、批量执行器、Engine 任务和 Celery 缺口补全要分别验证是否进入此接口。其他直接调用 `model.predict` 的回测与策略内推理首期不接管。

请求绑定 `task_id`、业务 run、`model_id`、权重摘要、元数据摘要、模板版本、实际数据日 T、生效日 D、市场、数据清单、特征顺序、预处理、历史窗口、股票池校验和和超时预算。模型摘要排除持续变化的 `pred.parquet`、日志和回测文件。Worker 通过受限输入接口按需下载权重和脱敏元数据，缓存命中时仅传增量行情。缓存中的路径改写只作用于工作副本。

节点返回示意如下，日期由本机交易日历确定。

```json
{
  "task_id": "compute_002",
  "attempt": 1,
  "model_id": "model_example",
  "model_digest": "sha256:…",
  "input_manifest": "sha256:…",
  "data_trade_date": "2026-11-26",
  "prediction_trade_date": "2026-11-27",
  "device_used": "cuda:0",
  "score_direction_applied": true,
  "row_count": 2,
  "signals": [
    {"symbol": "600036.SH", "score": 0.1284},
    {"symbol": "000001.SZ", "score": -0.0321}
  ]
}
```

示例为两行节选规模，生产全市场验收需要完整覆盖。信号较大时使用与训练相同的对象传输协议，清单关联 `signals.json`。中心核验摘要、日期、模型、行数、可交易股票集合、唯一代码、有限值、覆盖率和分数方向，再提取数组。方向纠正只执行一次。训练、推理、回测共用预处理版本。升级支持分位模型时保留 `detail.quantile_prediction`，禁止降级成点预测。

**推理优化顺序**

1. 先按现有语义单日执行，使用任务级隔离进程。多日任务仍逐日记录独立状态，失败日可单独重试。
2. 将 [模板逐股票前向](../backend/services/engine/inference/templates/inference_parquet.py#L479) 改为按相同长度组批，按 symbol 索引还原顺序。保持原来的不足窗口处理、TCN 维度、行业编码和截面变换。只有数值对齐后才启用批处理。
3. 常驻推理进程按授权域、模型摘要、模板、设备、精度缓存已加载模型，设置容量和空闲释放。交易日数据按清单隔离，老任务固定老版本。优先使用 `eval()` 和 `inference_mode()`。单股仍需完整截面的模型不能只加载一行。
4. 多日可一次下载窗口并滑动复用，但每个数据日仅看到该日及以前的数据。多台 RTX 按独立模型或日期段分配，重复历史窗口只读，Mac 串行提交同一模型的历史文件。
5. 交互推理设置端到端预算，含排队、上传、计算、返回和本机提交，取请求剩余预算、业务超时和计算策略上限的最小值。等待不得阻塞 API 事件循环。超时先吊销旧 attempt，只有本机尚未提交且预算充足时才允许同模型本地回退。同步请求断开后没有存活 owner 的结果只暂存，不自动提交。

### 6.2 本机是唯一提交方

| 范围 | 本机动作 |
|---|---|
| 影子对比 | 只在隔离计算区短暂保存结果和差异统计，不登记正式训练结果，不触碰业务信号、完成标记或历史文件 |
| `persist=false` | 维持纯内存响应，首期默认本机处理，不进入持久计算队列。后续如需远程，使用短时内存通道，禁止将分数写到持久任务表 |
| 显式单股、股票池 | 本机二次过滤。空池或目标零命中新路径失败，不能扩大范围；按原 partial 语义写入，不覆盖全市场历史 |
| 受管全市场 | 通过本机数据质量门禁，先按原事务写信号，再按数据日 T 合并 `pred.parquet` 并验证。只在全部必要步骤成功后标完成 |
| 自动补全 | 保留 [backfill_guard](../backend/services/engine/inference/backfill_guard.py)、[gap_backfill](../backend/services/engine/inference/gap_backfill.py) 的双源判断、每轮上限和分批合并 |
| 旧模板、其他市场、兜底 | 原路径处理，禁止将兜底分数写进原用户模型的全市场历史 |

**必须先处理的提交风险**　[当前单日路由](../backend/services/engine/inference/router_service.py#L585) 对部分合并异常只记录警告，[runner](../backend/services/engine/inference/script_runner.py#L1248) 也可能提前写 Redis 标记。新持久化推理上线前，需把涉及历史合并的最终成功和完成标记移到合并确认之后，合并异常或应写入却返回零行时显式失败。已写入的信号不可重复发送。

- 基于现有 [写锁工具](../backend/shared/inference_write_lock.py) 对同 owner、同模型历史文件的读改写进行互斥，不按日期分别锁同一文件。所有可能并发的本机、远程和补全写入点共用锁键。先核对既有锁顺序，避免嵌套自锁。下载和模型计算期间不持锁。
- 本机在提交前重新校验任务所有权和取消状态，已有 `qm_inference_jobs` 的任务复用 `begin_commit` 的持久屏障。以业务 run、数据日、模型摘要和范围作为提交身份，固定重试的 run_id。将 `scores_committed` 凭据和信号写入置于同一事务，后续分别记录 `history_merged`、`published`。事件带稳定去重 ID，已发送但未记回执的事件由消费方去重。
- 表内分数按原生效日语义保存，文件用数据日 T，恢复时通过交易日历和现有 guard 对齐。判断缺口必须同时看文件与有效落库分数。PG 足量而文件缺失时只从库重建；仅文件存在时结合训练历史、保留期、来源及是否要求落库判定，不能盲目重推历史训练日期。部分结果不能冒充完整截面。两边都不足且属于实际推理缺口才派发。
- 发生中断后，已有信号的任务只重做历史合并或发布。即使跨重启也不能为相同已落库分数生成新的 run。现有 `engine_signal_scores` 和 `qm_research_candidate_snapshot` 保留期清理不得加入模型版本或特征版本过滤。
- 边界统一使用 `StockCodeUtil.normalize` 转后缀式，例如 `600036.SH`。Qlib 层按需调用 `to_qlib()`，业务协议禁止前缀或手写切片。交易日按市场日历，不能直接加一天。

## 7. Mac 原生 CPU 和 GPU

### 7.1 进程与资源

Mac 上安装独立的 arm64 Python 环境和固定版本的计算包，使用用户级 LaunchAgent 或前台进程启动。使用绝对路径加载专属 Worker 环境文件，无需依赖登录 shell。正式兼容矩阵按每个平台锁定 Python、NumPy、DuckDB、PyArrow、LightGBM、PyTorch 和 Qlib 版本，先检查本机 wheel、OpenMP 及原生库能否导入。先让 CPU 路径独立跑通。保留 Docker 的 Linux 镜像供旧功能使用。

以这台 32 GiB Mac 为例，起步给训练 6 个 CPU 线程、DuckDB 3 线程及 2 GiB 查询预算、同一时间 1 个大任务，Worker 软预算 12 GiB。保留至少 8 GiB 动态安全余量并观察压缩内存与换页。**MPS 和 CPU 共享物理内存**，不能把显存当成额外内存叠加。软预算由 Worker 检查，macOS 没有这里假设的容器硬隔离。按实际压力降低预取、批量或拒绝新任务。

| 阶段 | CPU | GPU |
|---|---|---|
| 读盘与对齐 | DuckDB 分区裁剪、列投影、股票池过滤、按需转 Float32 | 空闲，可释放旧权重 |
| 因子和标签 | 训练段筛选、缺失值、截面排名和时序索引 | 不强制搬运到 GPU |
| 树模型 | LightGBM 等原生多线程，限制 BLAS 嵌套并行 | Apple GPU 不参与默认树训练 |
| 深度模型 | 小型有界队列预取下一批，避免整表复制 | 当前批的前向、反向、优化器和批量预测 |
| 评估与回传 | 指标、Parquet、清单、压缩和回传 | 释放训练缓存，按需保留推理模型 |

动态准入参考 `行数 × 特征数 × 4 字节 × 实测副本系数 + 模型/梯度/优化器 + 查询和传输缓冲`。对统一内存去重计量，结合系统压力而非只看进程 RSS。先采样一份请求的分区统计。超预算时先减少批次或并发，不允许私自缩小股票池、因子数或日期。分阶段分配线程，避免 6 个进程各自启动 6 个 BLAS 线程。

当前 [并行 IC](../docker/training/parallel_utils.py#L235) 显式 `fork` 并依赖继承 DataFrame。Mac 首期配置 `TRAIN_IC_WORKERS=1`，不要仅替换成 `spawn` 就假定全局数据可见。优化时将连续矩阵写入只读 Arrow IPC 或 mmap，子进程传文件标识和日期区间，或以 Rust + Rayon 批量算 Rank IC。加速器初始化放入新进程内，避免初始化后 fork。参考 [PyTorch 多进程说明](https://docs.pytorch.org/docs/2.9/notes/multiprocessing.html)。

### 7.2 设备适配要覆盖训练和预测

| 改造处 | 要点 |
|---|---|
| [硬件探测](../docker/training/diagnostics/utils.py#L17) | 分离 `cpu`、`mps`、`cuda:n`。同时上报构建、设备可用性和实际前后向能力。不能将 `gpu_available=true` 等同于 CUDA |
| [NativeTFT](../docker/training/model_trainers/trainers_dl.py#L497) | 首个 MPS 候选，统一网络、输入、标签、掩码和临时张量的设备及 dtype。先 FP32，检查 GRU、注意力、梯度和权重重载 |
| [Qlib 模型](../docker/training/model_trainers/trainers_dl.py#L253) | `GPU=-1/0` 无法表达 MPS。按模型重用内部网络及损失接口，统一设备后初始化优化器，针对 batch 形状、内部 CUDA 引用逐模型开放能力，未通过则不上报 |
| [训练后预测](../docker/training/model_trainers/trainers_dl.py#L730) 和 [线上模板](../backend/services/engine/inference/templates/inference_parquet.py#L137) | 目前分别存在 CUDA/CPU 二选一和 `GPU=-1`。用 CPU 安全加载 state_dict，再移动网络与输入，首批记录真实设备，保存权重前移回 CPU |
| [树训练器](../docker/training/model_trainers/trainers_gbdt.py) | 继续调用原生库。Mac 走 CPU，限制 `TRAIN_NTHREADS`，核查 sklearn 中独立的 `n_jobs`。CUDA 树能力需分别验证 |

设备探测只表明运行时可见。注册前运行确定性小样本的前向、反向、优化器一步、保存重载及推理，分别发布 `train/model/device` 和 `infer/model/device` 能力。MPS 默认关闭隐式算子 CPU 回退；诊断时才允许 `PYTORCH_ENABLE_MPS_FALLBACK=1`，将混合设备记录在日志中。计时前后按设备同步，区分数据等待与 GPU 时间。参考 [Apple Metal 与 PyTorch](https://developer.apple.com/metal/pytorch/) 和 [MPS 环境变量](https://docs.pytorch.org/docs/2.9/mps_environment_variables.html)。

## 8. RTX 5070 Ti 与多台电脑

RTX 5070 Ti 属于计算能力 12.0 的 Blackwell 系列。按 [NVIDIA 设备列表](https://developer.nvidia.com/cuda/gpus) 和 [PyTorch Blackwell 支持说明](https://pytorch.org/blog/pytorch-2-7/) 选择支持该架构的 CUDA 构建，优先评估 `cu128` 或更新的已验证组合。普通桌面、笔记本和不同驱动环境均按实际可用显存和能力上报，不写死显存容量，不复用 Mac 的 CPU 镜像。

- **Linux**　优先原生 Worker 或容器化 Worker。容器路径使用 [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html) 只分配指定 GPU，运行中不挂宿主 Docker Socket。独立 Worker 镜像要覆盖现有 trainer 的一次性入口。
- **Windows**　推荐 WSL2 中的 Linux Worker 和其本地文件系统缓存，宿主安装支持 WSL 的 NVIDIA 驱动。避免在 WSL 内重复安装 Linux 显示驱动。参考 [NVIDIA WSL 指南](https://docs.nvidia.com/cuda/wsl-user-guide/index.html)。验证休眠恢复、开机拉起和 Mac 域名解析。
- **能力**　先验证 NativeTFT 或 GRU 的 CUDA 训练、持久化和批推。再独立开放 [XGBoost](https://xgboost.readthedocs.io/en/stable/gpu/index.html) 的 `tree_method=hist, device=cuda`、[CatBoost](https://catboost.ai/docs/en/features/training-on-gpu) 的 `task_type=GPU` 及 [LightGBM 专用 CUDA 构建](https://lightgbm.readthedocs.io/en/stable/Installation-Guide.html#build-cuda-version)。现有树模型依赖和参数不会随 PyTorch 自动启用 CUDA。分别测训练及推理，禁止统一宣称 GPU 加速。
- **共享桌面**　每张卡初始一个重任务，给前台图形应用预留显存。推理优先级高于新训练，已运行训练不强杀。若 GPU 忙，交互请求直接在本机执行，离线预测按预算排队。启动前核对显存余量，训练 OOM 不自动改模型超参，推理可缩小微批。
- **多机**　第二台电脑使用新节点 ID、独立凭证和缓存。调度器按可用资源、缓存命中、吞吐和队列年龄选择。每张卡维护独立槽位。多台节点同时返回同模型不同日期的结果时，本机只允许一个合并写者。

## 9. 计算优化的先后次序

先写阶段指标，再决定是否引入新语言。LightGBM 等已调用原生库，重写 API 调度不能缩短其核心拟合时间。优先比较以下改造。

1. DuckDB 显式限定分区和辅助行情关联范围，按列类型提早降精度，检查 `fetchdf()` 生成的大副本。复用已选股票池的 SQL 下推。用 Arrow 分批传输时验证截面和时序边界。
2. [当前树模型预测](../docker/training/train.py#L388) 分段预测后又跑全窗口。先用统一的分批预测结果按真实行索引计算各段指标，保留隔离样本边界。先核对开启截面预处理时训练和预测口径。多模型共享无泄漏的矩阵，缓存键包含训练窗口、字段顺序、填充值、池、数据摘要和变换版本。
3. 若逐日 IC 或截面预处理占总时间较高，再用 Polars 或 Rust + PyO3 实现局部内核。并列排名、每因子有效值掩码、最少样本数、方差定义、无效值和排序都要一致。保留 Python 实现作回退，按平台分发 arm64 与 x86_64 包。
4. 模型侧只对实际受益的设备和 batch 开放优化。不得改变 [T+1 执行的标签](../docker/training/data/loading.py#L600)、按日百分位排名、仅训练段拟合的因子筛选、[样本隔离](../docker/training/data/splits.py) 及分类口径。前端公式预览与现有实现的差异单独记录，迁移不顺带重定义标签。


## 10. 两条端到端调用示例

以下展示实施后的调用，沿用已有业务 API。电脑名称仅作示例，没有连接或探测任何局域网主机。

### 10.1 从 Mac 发起训练，RTX 计算，模型回到 Mac

1. 管理员按[场景 C](training-inference-env.md)配置中心，`rtx-01` 主动上线，报告已验证的 `train/nativetft/cuda`。本机用户选择已发布的 L1 因子、时间切分、股票池及 NativeTFT。调用方仍向 Mac 提交 `POST /api/v1/models/run-training`。以下只列已有完整请求中与路由有关的字段。

```json
{
  "node_id": "local",
  "model_type": "nativetft",
  "factor_source": "l1_factors",
  "factor_catalog_version": "published-version-example",
  "target_mode": "return",
  "target_horizon_days": 5,
  "context": {"market": "CN"}
}
```

2. Mac 将 `local` 解析为 `auto`，记录候选节点和许可范围。以本机数据探针为准，固定调整后的切分、训练参数和池。提交前检查集群资源快照。若确定走旧 Docker，事务只写原任务；若选择 Worker，事务同时写计算表，旧编排器不再接管这条 run。任务入队后可在同策略允许的 Worker 之间择优，不能再直接启动旧 Docker 重跑。
3. RTX 领取后拉取分区。Worker 用 CPU 准备切片，CUDA 拟合并预测，再传回权重、元数据、全窗口预测和结果清单。进度在原 `GET /api/v1/models/training-runs/{run_id}` 可见。实际执行日志包含 `requested=local resolved=rtx-01 device=cuda:0`。
4. Mac 重建 `pred.pkl` 的 `MultiIndex(datetime, instrument)` 和 `score` 列，补齐本机推理模板，按原规则注册到 `models/users/{tenant_id}/{user_id}/{model_id}`。终态以本机回执为准。确认可在 Mac 上重载后，RTX 电脑即可离线。新模型是否激活仍由原业务判定。

### 10.2 Mac 已有模型，仅将预测交给 RTX

已在本机登记的受管 GRU 或 NativeTFT 无需重训。启用局域网权重传输、批推路由、正式结果提交，保持 `QM_TRAIN_LOCAL_TARGET=docker-local` 即可单独使用 RTX 推理。用户仍请求 Mac 上的 [批量推理 API](../backend/services/api/routers/model_training.py#L2397)。

```http
POST /api/v1/models/inference/batch
Content-Type: application/json
```

```json
{
  "model_id": "registered-model-example",
  "mode": "range",
  "start_date": "2026-11-23",
  "end_date": "2026-11-27",
  "reuse_existing": true,
  "concurrency": 1,
  "top_k": 20,
  "side": "both"
}
```

1. Mac 鉴权并返回 HTTP 202 和 `batch_id`。按日历解析交易日，按原复用条件及覆盖约束跳过已完成日期。如果全都可复用，RTX 不会收到任务。
2. 第一个缺失日固定模型摘要和数据清单。假定窗口长度为 20，节点需读取截至该日的历史窗口，即使本次请求只有 5 个日期。中心准备器把经许可的权重和脱敏元数据放到只读输入区。Worker 仅拉取自己缓存里缺失的文件，后续日期复用旧窗口分区。
3. RTX 回传该日完整截面，`top_k=20` 只影响本机展示和聚合，不截断写库所需结果。Mac 逐日验证和提交，原页面通过 `GET /api/v1/models/inference/batch/{batch_id}` 查看进度。失败日保留具体原因和状态，不能把部分成功写成全部完成。
4. 例如第 3 日断网，先检查该日是否已经提交。尚未提交且预算允许时先让原租约失效，按 `local-script` 路由用同一模型和输入本地执行；若信号已经提交而历史合并中断，则只恢复该日的文件，禁止重复预测写库。

### 10.3 最小可交付范围

首个可用版本只实现 Mac CPU、一个受管 LightGBM 训练路径、Hub 回环接口、收件器、任务取消和原注册兼容。后续按相同协议单独增加 RTX、MPS 和远程推理。前端、业务 URL、交易逻辑、原模型目录和默认 SSH 连接方式均可持续使用。只有在新路径完成等价验证后，才考虑将旧编排器完全移出 API 进程。

