# 室内木质自行车馆赛道时段精排与修板调度设计文档

## 1. 项目定位与核心目标

- **应用领域**：AI/ML - 搜索与推荐（精排重排与多样性、时效约束）
- **工程定位**：面向 250 米室内松木倾斜赛道的时段预约精排引擎，将骑手体能与车种安全边界、Welford 赛道遥测标准化、温度缩放校准精排、配速组别滑动窗口打散、半开修板维护窗剔除及 SQLite WAL 版本发布整合为可审计的纯标准库后端系统。
- **目标场景**：场馆调度员、场地车训练组与竞赛运营团队在多配速组混跑与木板打磨养护窗口约束下，生成安全、均衡且可追溯的赛道时段终排单。

## 2. 系统模块划分与调用入口

| 子系统模块 | 核心职责 | 对外入口 | 核心实现 | 测试套件 |
|---|---|---|---|---|
| `rider_ctx_prep` | 骑手预约上下文校验与脏请求隔离 | `VelodromeRankOrchestrator.rank_pipeline` | `src/velodrome_track_rank/rider_ctx_prep/service.py` | `tests/test_rider_ctx_prep.py` |
| `pace_welford_norm` | Welford 单趟在线归约与零方差标准化 | `TrackWelfordNormalizer` | `src/velodrome_track_rank/pace_welford_norm/service.py` | `tests/test_pace_welford_norm.py` |
| `bank_safety_ranker` | 极值平移 LogSumExp 校准与自由能 OOD 拒识 | `POST /api/track/rank` | `src/velodrome_track_rank/bank_safety_ranker/service.py` | `tests/test_bank_safety_ranker.py` |
| `cadence_div_mixer` | 滑动窗口配速打散与最大余额配额守恒 | `POST /api/track/diversify` | `src/velodrome_track_rank/cadence_div_mixer/service.py` | `tests/test_cadence_div_mixer.py` |
| `plank_maint_rerank` | 半开维护窗剔除与批不变性临近衰减重排 | `POST /api/track/maint-filter` | `src/velodrome_track_rank/plank_maint_rerank/service.py` | `tests/test_plank_maint_rerank.py` |
| `track_policy_vault` | WAL `BEGIN IMMEDIATE` 乐观锁策略发布与缓存广播 | `POST /api/policy/publish` / `rollback` | `src/velodrome_track_rank/track_policy_vault/service.py` | `tests/test_track_policy_vault.py` |
| `velodrome_journal` | SHA-256 哈希链审计日志与原子 JSON 导出 | `GET /api/journal/chain` | `src/velodrome_track_rank/velodrome_journal/service.py` | `tests/test_velodrome_journal.py` |
| `pace_rank_eval` | NDCG@k、MRR、ILD 离线评测与空桶防护 | `POST /api/eval/rank` / `CLI eval` | `src/velodrome_track_rank/pace_rank_eval/service.py` | `tests/test_pace_rank_eval.py` |
| `reservation_batch` | 晚训高峰预约合批：公平拼批规划、乱序/补空槽分块不变打分、版本化维护窗、流式内存 SLO 与拼批日志 | `POST /api/track/reservations/batch` / `CLI run|bench|fuzz|fault-replay` | `src/velodrome_track_rank/reservation_batch/{contracts,planner,scoring,memory,workload,executor}.py` | `tests/test_reservation_batch.py` |

## 3. 关键边界条件与防错设计

| 边界场景 | 潜在风险 | 本项目设计策略 | 代码实现 | 验证测试 |
|---|---|---|---|---|
| 赛道遥测大常数偏移与零方差 | 传统平方差公式下溢成负数开方报错或除以零 | 采用 Welford 递推累加 `M2`，`eps` 置于 `sqrt(var + eps)` 内且常量通道直出 `0.0` | `src/velodrome_track_rank/pace_welford_norm/service.py` | `tests/test_pace_welford_norm.py` |
| 极端打分 `±500` 与域外噪声输入 | `exp()` 溢出产生 `NaN/Inf`，噪声骑手获高置信放行 | 局部极值平移 `LogSumExp` + 温度缩放，联合 Helmholtz 自由能阈值触发 OOD 拒识 | `src/velodrome_track_rank/bank_safety_ranker/service.py` | `tests/test_bank_safety_ranker.py` |
| 配速配额四舍五入尾差 | 冲刺/追逐/耐力组配额合计偏离目标 `top_k` | 使用 `Decimal` 精度 Hamilton 最大余额法补齐余数并校验总和恒等 | `src/velodrome_track_rank/cadence_div_mixer/service.py` | `tests/test_cadence_div_mixer.py` |
| 修板维护窗整点交界碰撞 | 闭区间判定误杀紧邻修板前后的合法训练时段 | 强制半开区间 `[start_min, end_min)`，以 `a < d and c < b` 判定相交 | `src/velodrome_track_rank/plank_maint_rerank/service.py` | `tests/test_plank_maint_rerank.py` |
| 混长短拼批填充污染单条排序 | 填充虚拟槽位参与批内归一化或排序拉偏得分 | 逐层传递 `valid_mask`，仅做单请求局部衰减加权，单条与混批差值 `< 1e-6` | `src/velodrome_track_rank/plank_maint_rerank/service.py` | `tests/test_plank_maint_rerank.py` |
| 并发换版覆盖与陈旧缓存复用 | 后写请求覆盖新策略，下游仍读取旧版本得分缓存 | SQLite WAL `BEGIN IMMEDIATE` 校验 `expected_version`，提交后广播新 `config_hash` 失效三处缓存 | `src/velodrome_track_rank/track_policy_vault/service.py` | `tests/test_track_policy_vault.py` |
| 空正例与全负样本评测除零 | `IDCG=0` 引发 `ZeroDivisionError` 或误报高分 | 显式划分空正例、全负例与空预测桶并从分母剔除未定义查询 | `src/velodrome_track_rank/pace_rank_eval/service.py` | `tests/test_pace_rank_eval.py` |
| 预约接口合批后倾角安全分与配速打散偏离逐单结果 | 候选被乱序切批/补空槽后，批内局部 Softmax 分母与填充槽参与归一化，拉偏概率与顺序 | 单槽安全判定与 logit  chunk 内独立计算；Softmax/LSE/自由能与排序在规范候选顺序的完整合格集上全局归约；chunk 覆盖不重不漏校验；填充成员 `valid_mask=False`/`None` 直接掩码 | `bank_safety_ranker/service.py::score_and_rank_chunked`、`reservation_batch/scoring.py` | `tests/test_reservation_batch.py::TestChunkedSafetyInvariance` |
| 长短预约混跑短单等待久、峰值内存上涨 | 纯 FIFO 拼批使短单排在长单之后；跨订单最大长度填充与全量结果留存抬高内存 | 短单优先 SJF + FIFO 平局的确定性公平序列，按订单数/成本/组界/批内短单等待预算切批并记录原因；执行器严格单飞、候选分块、支持 sink 流式消费；tracemalloc 增量峰值对最大单订单探针给出 ≤2× SLO | `reservation_batch/planner.py`、`reservation_batch/executor.py`、`reservation_batch/memory.py` | `tests/test_reservation_batch.py::TestBatchPlanner`、`TestCoordinatorBatchEquivalence::test_memory_report_within_two_x_per_order_bound` |
| 合批进行中维护策略并发切换或回滚 | 批次复用旧策略快照，新排期仍放行新停用时段；陈旧写覆盖 | 策略 JSON 增加版本化 `maint_windows` 并经半开契约校验；协调器逐单重读 `get_active_policy()` 并合并请求/策略/种子窗；发布与回滚仍走 WAL `BEGIN IMMEDIATE` 乐观锁与缓存广播；`fault-replay` 以钩子注入换版/回滚/并发陈旧写 | `track_policy_vault/service.py`、`reservation_batch/executor.py::resolve_maint_windows`、`cli.py::_run_fault_replay` | `tests/test_reservation_batch.py::TestPolicyVersionedMaintenance`、CLI `fault-replay` |
| 跨组凑批的取舍不可审计 | 拼批策略黑盒，短单可能被长单拖累且无日志 | 规划器输出每批 `strategy/reason_codes/rationale/等待投影`，并以 `reservation_batch_plan` 载荷写入 SHA-256 哈希链；CLI `bench/fuzz` 量化跨组凑批、晋升数、等待预算与不变性 | `reservation_batch/planner.py`、`reservation_batch/executor.py` | `tests/test_reservation_batch.py::test_batch_decisions_are_journaled_and_chain_valid` |

## 4. 核心一致性与工程不变式

- **依赖有向无环（DAG）**：所有业务子包均物理隔离，跨模块仅经由公开 `contracts.py` / `service.py` / `__init__.py` 门面衔接，不存在反向循环依赖与穿透导入。
- **版本单调与缓存协同**：策略发布与回滚均推进单调递增版本号并生成规范化 SHA-256 `config_hash`，同步清理 `bank_safety_ranker`、`plank_maint_rerank` 与 `velodrome_journal` 的历史缓存条目。
- **确定性与批不变性**：同输入、同策略快照与同维护窗下，单条推理与任意长度混合填充批量推理产生逐元素一致的终排顺序与分值；决策日志链支持全链路哈希复核与原子文件替换导出。
- **合批语义隔离与资源边界**：预约合批只改变订单的分组与调度，不改变任何订单的逐单流水线结果；候选乱序切批/补空槽对安全分与终排严格不变（概率 `<1e-9`、终分 `<1e-6`）。执行器串行单飞、候选分块、结果可流式下沉，同负载峰值内存 ≤ 逐单探针的 2 倍；拼批决策与逐单决策均入哈希链，策略换版/回滚后逐单按当前版本排除停用时段。

## 5. 当前范围与运行边界

- 纯 Python 3.11 标准库离线运行，无需外部数据库、消息队列或第三方科学计算库。
- 已知非目标范围：不包含实时硬件计时器串口采集协议与 Web 前端控制台。
