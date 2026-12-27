# 第二阶段设计 · local-mps 原生训练与推理

本文是实施方案，当前可用功能仍以 [第一阶段操作手册](mac-compute.md) 为准。适用环境为本机 Apple Silicon、32 GiB 统一内存、Docker Desktop 16 GiB、Mac Python 3.12 和 PyTorch 2.16.0。以下批量、资源及验收数值是建议起点，尚未进行 MPS 模型实测。

## 1. 建议决策

先交付 **NativeTFT 的 CPU 与 MPS 双路径、统一的时序批量推理、同权重单日比对**。第二批验证 Transformer、TCN，再按收益开放 GRU、LSTM、ALSTM。TabNet 单独评估。保持 LightGBM 使用 Mac CPU。局域网计算和全量历史推理不在本阶段范围内。

- 沿用当前 Mac 进程、独立子进程和本地任务目录。一个物理进程对外提供 `local-native` 和 `local-mps` 两个逻辑节点，两个节点共用并发额度。API、数据库、Redis、Celery 和模型注册继续由容器负责。
- 训练与推理独立选设备。单股或小批推理可能由 CPU 更快完成。只有同模型、同输入、同数值口径下实测有收益，才建议自动选 MPS。
- 保留 `local-docker` 和 `autodl-xxx`。Mac 节点离线、模型未开放或内存不足时，显式选择 MPS 的请求返回具体原因，不自动改投其他设备或远端。
- 初始范围限定 CN、QuantDB、单模型、收益回归、点预测。分类、分位、融合、超参搜索及 WFA 暂不接入 MPS。保留已支持功能的旧入口。

## 2. 按模型判断

仓库有 13 个模型选项。依据 [训练注册表](../docker/training/model_trainers/registry.py)、[实际训练器](../docker/training/model_trainers/trainers_dl.py)、[sklearn 训练器](../docker/training/model_trainers/trainers_gbdt.py) 和本机 Docker 内的 Qlib 0.9.7 源码，7 个属于现有 PyTorch 路线。下表是工程排序，不能当成跑分。

| 模型 | 训练与推理的 MPS 机会 | 改造重点 | 开放顺序 |
| --- | --- | --- | --- |
| NativeTFT | 批量投影、GRU、注意力及门控层。真实吞吐受 GRU 和窗口构造影响 | 项目掌握训练循环，无需先装 Qlib。统一三处网络定义，保留原权重键，验证注意力前后向 | 2A 首个闭环 |
| Transformer | 较大的批量、隐藏维度和注意力计算有较强并行潜力。当前默认序列仅 20 步，需实测 | 复用 Qlib 内层网络，检查位置编码 buffer、掩码、布局、优化器和注意力内存 | 2B 优先测吞吐 |
| TCN | 时间卷积可跨样本和时间维并行，适合与 Transformer 对照 | 输入转为连续的 [B,F,T]，核对卷积、膨胀、裁剪、权重归一化及单样本输出 | 2B 优先测吞吐 |
| GRU、LSTM | 批量大时可加速，时间递推限制并行度，短序列小模型收益不确定 | 分别验证多层、dropout、隐状态、反向和重载。保留 Qlib 训练口径 | 2C 分模型开放 |
| ALSTM | 循环层加注意力，多次小算子可能限制吞吐 | 核对基础 RNN 类型、门控权重、归约和输出维度 | 2C |
| TabNet | 大表格批量有机会，小批与多步决策开销较高 | 核对先验张量、虚拟批归一化、稀疏操作、解码器和微调头。先确定现有包装器实际训练和保存了哪些子模块 | 2D 视收益决定 |
| MLP | 现有实现使用 sklearn，不能切换 Torch 设备 | 如有需求另加 `torch_mlp`，独立权重和指标基线，保留旧 `model.pkl` | 暂缓 |
| LightGBM、XGBoost、CatBoost | 当前各自使用树模型库，PyTorch MPS 对这些训练调用不起作用 | 保留 LightGBM 原生 CPU。XGBoost、CatBoost 继续走原有 Docker 或 AutoDL 能力 | 不接 MPS |
| Linear、Random Forest | 现有 sklearn 实现无 Torch 设备入口 | 沿用既有执行路径 | 不接 MPS |

**容易误判的两处。** [train.py](../docker/training/train.py#L296) 的框架标签把 MLP 标成 pytorch，但分派和保存走 sklearn。能力表应以实际训练器及文件格式为准。NativeTFT 是仓库的轻量模型，前端通用参数有 `num_layers=2`，当前 GRU 实际按一层构建。初版固定为兼容的一层，在 UI 隐藏无效层数或注明生效值。若以后支持多层，必须升级架构版本。

Mac 的 [依赖清单](../deploy/requirements-mac.txt) 没有 pyqlib。Docker 中安装的 pyqlib 是 0.9.7，容器 Python 为 3.10。2A 不引入这项依赖。2B 先确认 Mac arm64/Python 3.12 与所需 Qlib 模块兼容，再单独锁定可选依赖；避免升级第一阶段环境中的 NumPy、PyTorch 和 OpenMP。若依赖无法共存，保留 2A 并隔离 Qlib 运行环境。暂不引入其他语言或把模型改为 MLX。

## 3. 先处理会影响结果和性能的代码

| 位置 | 当前行为 | 建议改造 |
| --- | --- | --- |
| [设备检测](../docker/training/diagnostics/utils.py#L17)、[训练和重载](../docker/training/model_trainers/trainers_dl.py#L497) | 只查 CUDA。NativeTFT 训练遇到 gpu_available 为真就选 cuda:0，训练后预测另查 CUDA | 拆分 cuda_available、mps_built、mps_available、requested_device、effective_device，统一解析并传给训练、验证、训练后预测及线上推理 |
| [时序样本](../docker/training/model_trainers/trainers_dl.py#L33) | 惰性建窗已节省内存，但逐样本复制、拼接标签、构造权重 | 保存每只股票连续数组与窗口末行索引；按一批索引一次收集 [B,T,F] 和 [B]，NativeTFT 直接使用，Qlib 兼容层才包装旧格式 |
| [训练数据处理](../docker/training/train.py#L330)、[DLAdapter](../docker/training/model_trainers/registry.py#L135) | 深度模型先生成一套树模型数组，又在 DL 分支处理多个数据帧 | 分派前只做切分。DL 单独计算所需填充值与统计量，同一交易日截面只处理一次，按索引取子集；保留现有预处理开关 |
| [训练循环](../docker/training/model_trainers/trainers_dl.py#L570) | 每批 loss.item()，验证逐批回传 NumPy，最佳权重深拷贝可能常驻设备 | 设备端累计分离计算图的损失，按日志周期读取。按块回传分数，在 CPU 依原口径算 IC 和早停。最佳权重保存为独立 CPU 副本 |
| [三处网络实现](../docker/training/model_trainers/trainers_dl.py#L519)、[训练后预测](../docker/training/model_trainers/trainers_dl.py#L908)、[推理模板](../backend/services/engine/inference/templates/inference_parquet.py#L145) | 同一网络重复定义，重载和设备选择可能不一致 | 项目内共享一个构造函数，保留原层名及旧权重形状，先 map 到 CPU、strict 加载，再移动到目标设备。独立旧模板保持兼容 |
| [在线时序推理](../backend/services/engine/inference/templates/inference_parquet.py#L479) | 每只股票一次前向、一次 CPU 回读。普通 nn.Module 不保证存在 .device 属性 | 同一批量函数支持 CPU、MPS。明确传入 device，以参数和 buffer 所在设备复核。按批返回分数和股票映射 |
| [原生交接](../backend/shared/mac_compute.py)、[Mac 子进程](../scripts/mac_compute.py)、[回收](../backend/services/engine/training/native_orchestrator.py)、[推理与比对](../backend/services/engine/inference/native_inference.py) | 校验、复制、比对及结果标记固定为 LightGBM、model.lgb、cpu | 按受管模型定义选择权重白名单，分开校验训练输入、训练产物和推理能力。回收结果使用子进程报告的实际设备 |
| [任务工厂](../backend/services/engine/training/orchestrator_base.py)、[任务管理](../backend/services/api/routers/admin/admin_training_utils.py)、[训练页面](../electron/src/pages/ModelTrainingPage.tsx) | 工厂拒绝 local-mps，取消、恢复和完成分支只匹配 local-native，页面硬禁用 | 统一 `is_mac_node` 处理两种本机节点。页面只根据后端返回的训练能力、运行状态及当前模型配置决定是否可提交 |

### 数据正确性优先

1. 沿用项目对齐规则。标签取窗口最后一个交易日对应的真实标签，不使用 Qlib 数据集里的常数权重。保留按交易日切分、执行滞后和预测期隔离，因子选择和全局均值、标准差只拟合训练段。按股票及交易日排序，禁止窗口跨股票。
2. 当前默认 `step_len=20`，训练和验证加载器默认 `drop_last=True`。以本机第一阶段一年窗口为例，验证段 2026-08-15 至 2026-10-03 有 32 个交易日分区。假设 T+5 和 1 天滞后，扣除 6 天后剩 26 天，连续有数据的股票最多提供 7 个验证窗口。20 步改为 30 步会使该验证段无法独立建窗。提交时先按交易日估算，数据载入后按股票实算，若为零应明确提示扩大验证区间或缩短步长。验证及推理保留末批，单样本输出规范成 [1]。训练保留原批量语义，禁止只有零个批次还进入训练。
3. 现有训练后预测对已排序行使用 `original_rows[indices] + T - 1`，依赖原行连续。统一以 `original_rows[indices + T - 1]` 映射窗口末行，再按股票、日期核对。短历史保留缺失并统计原因，不补成零分。标签区间与只用于提供历史的上下文区间分开，首版保留现有分段建窗语义。
4. 单日推理复用训练时的特征顺序、截面缩尾和标准化、行业列例外、训练段 feat_norm、缺失值/无穷值处理，以及 score_direction。统一验证训练后预测与线上建窗的停牌、缺日和截面股票集合口径。先用相同输入比较设备差异，再单独比较数据管线。不要把两类误差混在一起。
5. NativeTFT 现有早停指标是验证段合并后的 Pearson 相关。保留其口径。训练、验证、测试的日度 IC 和 Rank IC 按原实现独立报告。训练损失异常、没有有效预测或最佳权重缺失时明确失败。

## 4. CPU 和 GPU 如何协作

| 环节 | CPU 工作 | MPS 工作 |
| --- | --- | --- |
| 数据准备 | DuckDB 读必要字段和日期，清洗、标签、训练段筛选、切分、按股排序，生成连续 FP32 数组 | 探测可用性和模型所需算子 |
| 训练 | 按批量索引准备下一批，最多预取 1 批。记录等待时间，控制内存 | 输入投影、序列网络、注意力、损失、反向、梯度处理、Adam 更新 |
| 验证与训练后预测 | 汇总分数、计算 IC、早停、排序、生成文件 | eval 模式批量前向，按块回传向量 |
| 单日推理 | 按交易日读取窗口，构造股票映射，保持过滤和输出顺序 | inference_mode 下执行批量前向 |
| 结果提交 | API 校验模型、注册、信号持久化及合并 pred.parquet | 释放任务资源 |

**先优化批处理，再看设备收益。** 假设当日有 5,213 个有效窗口，逐股调用需要 5,213 次前向；批量 512 时为 11 次，1024 时为 6 次。这只说明调用次数。实际可用股票数受窗口影响，延迟还取决于读取、预处理、启动和回传。拆分比较旧 CPU 逐股、新 CPU 批量、新 MPS 批量三条路径。个股入口目前在产生全市场分数后裁剪，自动路由依据实际送入网络的窗口数，不能只看用户选了几只股票。

**内存与吞吐。** 首版继续每次一个 Mac 任务、一个子进程。使用 CPU 线程准备批次，先保留 DataLoader 的 num_workers=0，不引入 fork。预取从 0 与 1 对照，确认 CPU 等待明显时才扩大。不要一次性展开所有滑窗。以 120 万行、20 步、42 特征、FP32 估算，完整展开约 3.76 GiB，原始特征矩阵约 192 MiB，均未计中间拷贝、优化器、激活和模型权重。后台继续沿用单 OpenMP 运行库，限制 BLAS 嵌套线程。

**批量与精度。** 模型先以 FP32 运行。建议训练物理批量从 256、512、1024 中实测，推理从 512、1024 起步。前端默认批量为 4000，需展示请求批量、物理批量及实际优化器更新批量。优先保持用户指定的更新批量，NativeTFT 可按样本数加权累积梯度，包含不等长尾批。若有批归一化或不支持等价拆批的模型，明确拒绝超限配置并给出建议。训练中途不静默换设备或批量。注意力层不消费权重，单独验证 `need_weights=False` 的速度和数值。[PyTorch 注意力接口](https://docs.pytorch.org/docs/stable/generated/torch.nn.MultiheadAttention.html?highlight=multiheadattention)

**监控。** 在子进程中读取 `torch.mps.current_allocated_memory()`、`driver_allocated_memory()` 和 `recommended_max_memory()`，与进程 RSS、系统可用内存分别上报，避免把重叠的统一内存读数相加。保留 Mac 内存保护，MPS 分配比例采用可配置的保守上限。禁止关闭高水位保护。保持每批异步执行，在基准计时边界调用 `torch.mps.synchronize()`。首版保留独立子进程以便取消和释放内存，只有启动成本确实占主导时再考虑常驻缓存。[PyTorch MPS 内存及同步接口](https://docs.pytorch.org/docs/main/mps.html)

## 5. 设备、模型及交接协议

### 5.1 从请求到运行

1. **启动探测。** Mac 主进程启动短生命周期子进程，使用正式任务相同的 Python、OpenMP 和环境变量。依次检查 MPS 编译支持、运行时可用性、每个模型的训练和推理能力。对选定小输入做前向、损失、反向、优化器更新、CPU 权重重载及推理，检查结果有限且输出长度正确。区分训练和推理是否通过。失败只关闭对应模型能力，保留 LightGBM CPU。
2. **心跳与展示。** 继续使用 `.qm-mac/queue/heartbeat.json`。增加协议版本、Torch 版本、已支持的 train/infer 模型列表、设备、可用内存及失败原因。API 取配置允许列表与探测通过列表的交集。旧心跳缺字段时只启用第一阶段。保留 20 秒失效判定。页面不再检查硬编码的 local-mps 禁用条件，显示“未启用、离线、模型不兼容、忙碌、就绪”等具体状态。
3. **解析目标。** 显式 `local-native`、`local-mps`、`local-docker` 或 AutoDL 优先。旧 `local` 别名继续按 `QM_TRAIN_LOCAL_TARGET` 解析。推荐保持 local-native 默认，用户手动选 Apple GPU。若允许把别名配置成 local-mps，提交不兼容模型时提示改选 CPU。推理按独立模型策略选设备，不从训练来源猜测。
4. **交接。** 复用队列目录、原子发布、截止时间、取消标记和终态。请求新增 protocol_version、node_id、device、model_type、operation。API 和 Mac 两侧校验设备与模型组合、参数范围及文件清单。Worker 从白名单生成子进程的 `QM_EXECUTION_DEVICE=cpu|mps`，不允许请求覆盖进程环境、解释器、脚本或路径。原生训练的进度、取消、完成幂等检查及重启接管同时覆盖两个 Mac 节点。
5. **设备执行。** 首次创建优化器前把模型和 buffer 移到目标设备。输入、标签、权重、隐藏状态、位置编码和掩码都要检查设备；浮点用 FP32，布尔和索引保留所需类型。统计和高精度计算留在 CPU。记录首批参数、输入、输出、梯度所在设备。显式 MPS 的设备不符、算子不支持或内存不足均返回失败，说明具体阶段。不要用一个 gpu_available 布尔开关替代设备选择。[PyTorch MPS 后端和精度约束](https://docs.pytorch.org/docs/main/notes/mps.html)
6. **重载与归档。** NativeTFT 模型键统一解析为小写 nativetft，兼容旧元数据 NativeTFT。使用显式架构标识与版本、model_arch、input_spec、step_len、feat_norm、feature_columns、factor_schema_hash 和 factor_catalog_version。保存 CPU 上的 state_dict 到 `model.pth`。记录 requested_device、execution_device、execution_node、精度、批量、耗时、峰值、运行时版本。与 `model.lgb` 分开定义必需产物；更新请求默认清单、Worker 输出、接收器和 compare 命令。保留原 pred.pkl、pred.parquet、metadata.json、result.json、config.yaml 和推理模板。现有 [本地模型注册](../backend/shared/model_registry.py#L1815) 已能识别 model.pth。
7. **推理回传。** 只运行仓库提供的网络构造函数与模板。主机拒绝任意 Python 模块名、整对象反序列化、自定义脚本和未知权重；只接收受管架构、已校验大小及形状的权重，`map_location="cpu", weights_only=True`，严格校验参数名。线上沿用 ScriptRunner 的交易日、股票池和持久化处理。缺口判断仍同时检查数据库分数和 pred.parquet，合并失败必须报告失败。compare 使用临时副本和 persist=False。

### 5.2 代码复用与 Qlib

- 建议在 `backend/shared/training/` 增加轻量设备解析和受管网络构造模块。Torch 依赖仅在需要时导入。核对本地 Docker 子容器的挂载和 [AutoDL 代码同步清单](../backend/services/engine/training/remote_ssh_orchestrator.py#L731)，确保公共模块可达。原有独立模板兼容老模型，新 Mac 任务缺少模块时直接提示更新。
- 2A 先让同一个 NativeTFT 构造函数服务 CPU、MPS 的训练、重载、训练后全窗口预测和线上推理；保留 CUDA 与旧权重兼容。复用已训练模型进行指标计算，避免训练、验证、全窗口三次单独构造并从磁盘读权重。检查分段历史语义后才能复用相同分数。
- 2B/2C 按模型写薄适配器。Qlib 0.9.7 以 GPU 整数选择 CUDA 或 CPU，直接设置 GPU=0 不会选择 MPS。以 CPU 初始化后提取内部网络，迁移模块、buffer 和设备属性，再重建绑定新参数的优化器；核对损失、梯度裁剪、权重、正则与早停。包装器能安全复用时保留其训练循环，否则只替换设备相关循环。TCN 使用 [B,F,T]，Transformer 接收 [B,T,F] 并在内部转置。部分模型末尾调用 squeeze，尾批 1 个样本要恢复一维向量。[Qlib 0.9.7 GRU 源码](https://raw.githubusercontent.com/microsoft/qlib/v0.9.7/qlib/contrib/model/pytorch_gru_ts.py)

## 6. 拟议 .env 配置

下列是**实施后的启用示例**。新增功能默认关闭。当前环境不需要修改。保留 `QM_COMPUTE_MODE=hybrid`、现有资源参数与 LightGBM 默认路由。

```dotenv
# 现有
QM_COMPUTE_MODE=hybrid
QM_TRAIN_LOCAL_TARGET=local-native
QM_INFER_LOCAL_TARGET=local-native
TRAIN_NTHREADS=6
QM_WORKER_DUCKDB_THREADS=3
QM_WORKER_DUCKDB_MEMORY_GIB=2
QM_WORKER_MEMORY_GIB=12
QM_WORKER_RESERVE_GIB=3

# 新增，2A 先允许手动申请训练、单日对照
QM_MPS_ENABLED=true
QM_MPS_TRAIN_MODELS=nativetft
QM_MPS_INFER_MODELS=nativetft
QM_MPS_INFER_MODE=compare
QM_MPS_TRAIN_MICROBATCH=512
QM_MPS_INFER_BATCH=1024
QM_MPS_PREFETCH_BATCHES=1
QM_MPS_MEMORY_FRACTION=0.50
PYTORCH_ENABLE_MPS_FALLBACK=0
```

- `QM_MPS_ENABLED` 默认 false，两份模型允许列表默认空。Compose 将开关、模型列表及推理策略显式传给 quantmind 和 celery-worker。Mac 进程读取根 .env 的允许项并把设备与资源参数注入干净的子进程环境。现有 environment() 会重建环境，单独向终端导出变量不会生效。
- `QM_MPS_INFER_MODE` 取 off、compare、enabled。off 不接 MPS 推理。compare 仅允许显式单日对照，正式结果走原路线。enabled 才将名单内受管模型的正式推理送到 MPS，其余保持原路由。显式申请失败应可见。启用正式推理前应确认同一执行器覆盖的单日、批量和补全任务范围。
- 物理批量、预取和内存比例仅由 Mac 子进程使用。0.50 表示按 Metal 建议工作集的比例设置进程 GPU 分配上限，不能直接换算为整机 16 GiB。变量必须在首次 MPS 操作前生效。算子回退只在单独诊断中允许，若启用则结果标记为混合执行，不参与纯 MPS 验收。[PyTorch MPS 环境变量](https://docs.pytorch.org/docs/main/mps_environment_variables.html)
- 回退时先停止新 MPS 派发，等待或取消在途任务，关闭开关并保留 CPU 路由，重启本机进程并重新创建 API、Celery 容器。验证已有权重可在 CPU 重载，原生 CPU 继续支持已上线的受管模型。

## 7. 交付与验收

| 步骤 | 交付物 | 放行条件 |
| --- | --- | --- |
| 2A-1 | NativeTFT CPU 基线、公共模型构造、批量窗口、模型文件清单 | 同权重逐股和批量 CPU 结果可对齐；短窗口、尾批 1、缺失因子有明确行为 |
| 2A-2 | MPS 探测、节点选择、训练、取消、回收与 CPU 重载 | 首批训练和反向实际在 MPS，梯度有限，权重更新。取消不注册，任务失败不冒充成功，已有 Docker/AutoDL 入口不变 |
| 2A-3 | MPS 单日批量推理、同权重对照、耗时和内存报告 | 对照通过后再打开正式推理。保留用户手工执行对照的方式 |
| 2B–2D | 按模型独立接入 Qlib | 每个模型单独通过训练和推理检查，分别加入允许列表，失败不影响已开放模型 |

**对照方法。** 扩展现有 `bash scripts/mac-compute.sh compare 模型ID YYYY-MM-DD`，LightGBM 保留 Mac CPU 对 Docker CPU；NativeTFT 默认 Mac CPU 对 MPS。该扩展尚未实现。只读相同权重、同一数据版本、相同股票集合与交易日，报告缺失股票、最大及平均绝对误差、分数排序相关、Top 50 重合率和冷启动耗时。短窗口排除原因需一致。全市场和个股场景分开观察。只比较单日，不自动提交补全。

**建议初始门槛。** 同权重 FP32 预测要求股票集合一致、无意外非有限值；逐项对照初始采用 `atol=1e-5, rtol=1e-4`。辅助观察 Spearman ≥ 0.999、Top 50 重合 ≥ 98%，并列分数及临界值单列。超差时先核对输入张量、权重、eval 模式和设备，再定位算子。独立重训比较损失趋势与验证集 IC，不要求两次训练逐位一致，也不根据测试集挑选参数。

**性能判断。** 合成小批验证算子，再用用户选定的短时间窗和单日数据，统一批量和步数，预热后记录至少 3 次中位数。分别报告数据读取、预处理、等待批次、前后向、验证、回收及端到端耗时。训练吞吐和单日总耗时分别决定是否推荐 MPS。建议同负载端到端耗时至少降低 20%、内存稳定且精度达标才推荐默认切换。低于该收益保留手选。第一阶段 LightGBM 的单日时间不能作为时序模型的性能预测。

**产物管理。** 遵守 [RULES.md](../RULES.md)。每轮验证使用单独的 `gpt-tests/` 子目录，外部不可重定向的临时文件逐一记录位置，不新增回归测试代码文件。本文只分析源码、依赖和分区信息，未执行模型训练、推理或性能测试。
