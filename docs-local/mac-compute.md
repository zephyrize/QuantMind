# Mac 本机训练与单日推理比对

第一阶段支持 Apple Silicon 上的 A 股 QuantDB 单模型 LightGBM 点预测。训练及推理共用一个串行原生进程。其他模型可手动选 Docker 或已配置的 AutoDL。暂未开放 Apple GPU 或局域网节点。

## 从页面训练

默认使用「本地 Docker CPU」。每次进入训练页时，本地节点跟随服务端配置，已选的远程节点会保留。需要改用 Mac 原生训练时按以下步骤操作。

1. 运行 `bash scripts/mac-compute.sh status`，确认有 PID 和更新中的心跳。重新登录后如未启动，执行 `bash scripts/mac-compute.sh start`。项目根目录的 `deploy-local.sh` 在 hybrid 模式会一并启动它。仅关闭终端不会终止进程。
2. 刷新训练页，选「本地 macOS CPU」「A 股」「L1」「LightGBM」「点预测」。第一次建议用 365 个自然日、默认因子和早停。先检查训练、验证、测试日期是否在数据范围内。已有草稿或手动选择可能会影响当前设置。
3. 开始训练。日志进入原训练详情。完成后在模型管理查看模型 ID，形如 `mdl_cn_train_…`。模型注册沿用原策略，包括既有的质量门槛和首个合格模型的默认设置。训练时不要切换 QuantDB 数据目录。
4. 如果数据显示未就绪，在因子目录中刷新 CN 数据源，为 `l1_factors` 创建草稿、填充映射并发布。已发布的本机目录无需重复操作。

| 训练节点 | 作用 |
| --- | --- |
| `local-native` | 本机 macOS CPU，原生 LightGBM |
| `local-docker` | 本地 Docker CPU，保留现有容器训练流程 |
| `local-mps` | 保留项，当前不可选 |
| `autodl-xxx` | 沿用已配置的远程 NVIDIA 节点，用户手动选择 |

## 只比对一个交易日

在项目根目录执行下列命令。把第二行的模型 ID 换成自己的正式用户模型 ID，日期选 QuantDB 已覆盖的交易日。无需修改 .env 或切换默认模型。

```bash
bash scripts/mac-compute.sh status
bash scripts/mac-compute.sh compare 你的模型ID 2026-11-25
```

命令通过临时 Compose 容器只读加载本机 `models/users/<租户>/<用户>/<模型ID>` 的 `model.lgb` 和 `metadata.json`，复制到独立目录，使用项目受管推理模板。先调用 Mac 原生进程，再使用同一容器的 CPU，输入是同一模型、同一交易日和同一份 QuantDB。日期为特征日 T，信号生效日按交易日历推算。比对期间不要更新数据。

- 终端显示两边的股票数量、耗时、股票集合差异数和最大绝对分差。耗时含数据读取和原生任务等待，不含临时容器启动。若原生进程在训练，先等它空闲再测速度。
- 每次生成独立的 `gpt-tests/<时间>-compare.*/`。查看 `summary.txt` 和 `scores.csv`，先看股票集合差异是否为 0，再按 `abs_diff` 降序查看偏差。分数缺失表示某一侧没有该股票。结果中包括权重副本，清理时可删除本次比对目录。
- 两次执行均使用 `persist=False`，不写信号表、Redis 完成标记和模型的 `pred.parquet`。不触发历史补全。
- **推理中心的个人模型选择全市场时，现有界面可能触发全部缺失交易日补全。** 仅核对两端结果时使用上面的命令。要写入业务结果时再从推理中心按需执行。

## 部署及参数

本机源码版使用 `docker-compose.yml` 和 `deploy/compose.local-source.yml`。首次安装需 arm64 Python 3.12、Homebrew libomp、Docker Desktop 以及可用的 `data/quantdb`。本机已经安装过时可跳过安装步骤。

```bash
conda activate quant
brew install libomp
bash scripts/mac-compute.sh install
```

安装和启动脚本会激活已有的 Conda `quant` 环境。launchd 和原生任务子进程使用该环境的 Python。下列根目录 `.env` 配置默认用 Docker 训练，符合条件的推理使用 Mac。未启用 hybrid 时保留原有部署行为。

```dotenv
QM_COMPUTE_MODE=hybrid
QM_TRAIN_LOCAL_TARGET=local-docker
QM_INFER_LOCAL_TARGET=local-native
QM_TRAIN_SUGGEST_DAYS=365
QM_WORKER_MEMORY_GIB=12
QM_WORKER_RESERVE_GIB=3
QM_WORKER_DUCKDB_MEMORY_GIB=2
QM_WORKER_DUCKDB_THREADS=3
TRAIN_NTHREADS=6
TRAIN_IC_WORKERS=1
TRAINING_PAUSE_OTHERS=false
TRAINING_DOCKER_MEMORY_GIB=7
```

- `QM_TRAIN_LOCAL_TARGET` 控制旧 `local` 别名和本机默认排序。显式选定的节点优先。原生节点离线或配置不兼容时需手动改选。本机配置不会自动切到远程。
- `QM_INFER_LOCAL_TARGET` 独立控制符合条件的受管推理，包括使用同一执行器的补全。其他模型和自定义脚本沿用原路径。要切回容器，设为 `local-docker`。指定原生而进程离线时会报错。
- `QM_TRAIN_SUGGEST_DAYS` 只影响表单建议时间，不截断提交日期。0 表示完整覆盖范围。长区间、高维因子会增加内存占用。
- Mac 子进程使用 6 个树模型线程、串行 IC 和单一 Homebrew OpenMP 运行库。DuckDB 预算只管查询。进程每约 0.5 秒检查常驻内存及系统可用内存。超过 12 GiB 或余量低于 3 GiB 会终止当前任务，属于采样保护。遇到内存保护先缩短日期范围、减少因子、关闭占用大的程序。
- Docker Desktop 的 16 GiB 是整台 Linux 虚拟机的预算。本机 Docker 训练容器另限 7 GiB，原生训练直接使用 Mac 内存。不要把两边预算相加当作可用物理内存。

等运行中的任务结束后应用配置。只修改 Mac 进程参数时只执行第一行。需要更新容器变量时执行第二行，单纯 restart 容器不会重读 .env。

```bash
bash scripts/mac-compute.sh restart
docker compose -f docker-compose.yml -f deploy/compose.local-source.yml up -d --no-build --no-deps quantmind celery-worker
```

回退到原部署时，先等原生任务结束，设 `QM_COMPUTE_MODE=legacy`、`QM_TRAIN_SUGGEST_DAYS=0`，更新容器，再执行 `bash scripts/mac-compute.sh stop`。

## 运行边界

- 原生程序由当前用户的 launchd 会话托管。只有 `.qm-mac/queue` 交接目录挂进 API 和 Celery 的 `/run/qm-mac`。该目录仅供本机受信任进程使用，不开放局域网监听。宿主机工作进程从根 .env 选择资源配置，子进程不接收业务密钥或回调凭据。
- API 负责身份、目录版本、股票池、日志、取消及模型注册。Mac 使用固定的仓库训练入口和推理模板，任务目录不提供可执行脚本。回收时校验 run ID、因子版本、schema 和必需文件，再由平台登记。
- API 重启后重新观察已提交的原生任务。取消、超时和异常退出会中止任务，进程中断后不从训练轮次续训。查看 `.qm-mac/worker.log`、训练详情和 `bash scripts/mac-compute.sh status`。队列处理完成后自动清理，正式模型和训练产物沿用原有目录。
