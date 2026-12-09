# velodrome_track_rank 规格契约文档

## 1. 数据结构与字段契约

### 1.1 骑手预约上下文 (`RiderContextProfile`)

| 字段 | 类型 | 合法范围 / 枚举 | 说明 |
|---|---|---|---|
| `rider_id` | `str` | 非空字符串 | 骑手唯一标识 |
| `bike_type` | `str` | `track_fixed`, `sprint_carbon`, `pursuit_aero`, `keirin_steel` | 拒收带刹车公路车/山地车/电动辅助车 |
| `max_bank_deg` | `float` | `[15.0, 52.0]` | 骑手可承受最大赛道倾角（度） |
| `target_pace_group` | `str` | `sprint`, `pursuit`, `endurance` | 目标配速组别（支持别名规范化） |
| `preferred_start_min` | `int` | `[0, 1440)` | 期望窗口起始分钟（含） |
| `preferred_end_min` | `int` | `(preferred_start_min, 1440]` | 期望窗口结束分钟（不含） |
| `fitness_tier` | `str` | `elite`, `competitive`, `club`, `novice` | 体能等级及速度权重系数 |
| `tire_width_mm` | `float` | `[18.0, 28.0]` | 管胎宽度（毫米） |
| `tire_pressure_psi` | `float` | `[95.0, 205.0]` | 管胎气压（PSI） |
| `top_k` | `int` | `[1, 50]` | 返回推荐时段上限 |

### 1.2 赛道遥测特征通道 (`TRACK_FEATURE_NAMES`)

- `track_humidity_pct`：木质馆内相对湿度（%）
- `bank_friction_mu`：松木斜坡与管胎静摩擦系数
- `lane_speed_kph`：道次基准巡航/冲刺速度（km/h）
- `plank_wear_idx`：木板表面磨损指数
- `air_density_kgm3`：馆内空气密度（kg/m³）

### 1.3 半开维护窗 (`MaintWindow`)

- 所有时段与维护窗严格采用分钟级半开区间 `[start_min, end_min)`，满足 `0 <= start_min < end_min <= 1440`。
- 相交判据：`slot_start < eff_maint_end and eff_maint_start < slot_end`，其中 `eff_maint_start = max(0, start_min - maint_buffer_minutes)`、`eff_maint_end = min(1440, end_min + maint_buffer_minutes)`。

## 2. 核心数学公式与数值容限

### 2.1 Welford 在线标准化

对每个通道递推维护样本计数 $n$、均值 $\mu_n$ 与二阶中心矩累加量 $M_{2,n}$：
$$
\delta = x_n - \mu_{n-1}, \quad \mu_n = \mu_{n-1} + \frac{\delta}{n}, \quad M_{2,n} = \max\left(0,\ M_{2,n-1} + \delta (x_n - \mu_n)\right)
$$
方差 $\sigma^2 = M_{2,n} / (n - \text{ddof})$，标准化输出：
$$
z(x) = \begin{cases} 0.0, & \sigma^2 \le 10^{-2}\varepsilon \land |x - \mu_n| \le \sqrt{\varepsilon} \\ \frac{x - \mu_n}{\sqrt{\sigma^2 + \varepsilon}}, & \text{其他} \end{cases}
$$

### 2.2 极值平移 LogSumExp、温度缩放 Softmax 与 Helmholtz 自由能

给定温度 $T > 0$ 与候选分值 $z_1, \dots, z_m$，令 $s_i = z_i / T$、$s_{\max} = \max_i s_i$：
$$
\text{LSE}(s) = s_{\max} + \ln\sum_{i=1}^m \exp(s_i - s_{\max}), \quad p_i = \frac{\exp(s_i - s_{\max})}{\sum_{j=1}^m \exp(s_j - s_{\max})}
$$
$$
E(z; T) = -T \cdot \text{LSE}(z / T)
$$
在 `±500` 量级 logits 下，相对 60 位高精度 `Decimal` 参考值最大绝对误差 `< 1e-6`。当 $E(z; T) > \text{max\_free\_energy}$ 或特征标准化偏离超出安全阈值时触发 OOD 拒识。

### 2.3 Hamilton 最大余额配额与场次临近衰减

- 配额分配：先取各组配额下界 $\lfloor w_g / \sum w \cdot K \rfloor$，按小数余数降序补齐差额至 $\sum_g q_g = K$。
- 场次临近衰减：$\text{final\_score}_i = \text{base\_score}_i \cdot \exp(-\lambda \cdot \max(0, \text{lead\_hours}_i))$。批处理仅按 `valid_mask` 对有效样本独立计算，单条与混长短批处理得分差 `< 1e-6`。

### 2.4 SHA-256 哈希链与原子导出

- 创世前置哈希为 64 个 `'0'`；第 $k$ 条记录摘要对规范化 JSON `{"config_hash", "entry_id", "payload", "prev_hash"}` 计算 SHA-256。
- 文件导出通过同目录临时文件、`flush()`、`os.fsync()` 与 `os.replace()` 完成。

## 3. 错误码与状态桶约定

- 请求参数或领域约束违例：HTTP `400`，返回 `{"ok": false, "error_code": "...", "message": "..."}`
- 策略版本乐观锁冲突：HTTP `409`，`error_code = "STALE_POLICY_VERSION"`
- 离线评测分桶状态：`VALID`、`EMPTY_RELEVANT_SET`、`ALL_NEGATIVE_BUCKET`、`EMPTY_PREDICTIONS`
- 合批子系统错误码：`MISSING_BATCH_ORDERS`、`INVALID_BATCH_REQUEST`、`INVALID_ORDER`、`MISSING_RIDER`、`INVALID_PLANNER_CONFIG`、`CHUNK_COVERAGE_MISMATCH`、`CHUNK_DUPLICATE_SLOT`、`INVALID_CHUNK_ORDER`、`INVALID_CHUNK_MEMBER`；脏订单在批内隔离为 `OrderBatchOutcome(ok=false)` 并携带其原始领域码（如 `UNSAFE_BIKE_TYPE`），不中止整批。

## 4. 晚训高峰预约合批契约 (`reservation_batch`)

### 4.1 合批请求与逐单不变性

- 批量请求为 `{"orders": [ <rank payload + 调度提示> ... ], "planner": {...}, "run_id": "...", "memory": {"limit_ratio": 2.0}}`；每个 order 即一个完整 `rank_pipeline` 载荷，额外接受 `order_id`、`enqueue_seq`、`group_key`、`cost_units`、`duration_min`、`chunk_size`、`chunk_seed`、`chunk_order`、`pad_empty`。
- 合批只决定**调度分组与资源边界**；每个订单仍独立执行 rider 校验 → Welford → 安全打分 → 配速打散 → 维护重排。跨订单不池化候选、不跨单填充。
- 对同一订单，无论候选时段以何种顺序切批（`chunks` 任意顺序 / `chunk_order` 置换 / `chunk_seed` 打乱）、是否补空槽（`None`、空 chunk、`valid_mask=false` 占位），分块路径与完整逐单结果必须满足：
  - 终排 slot id 顺序、blocked 顺序、`ood_rejected` 完全一致；
  - 逐槽 `raw_logit` 一致，`calibrated_prob` 最大绝对误差 `< 1e-9`；
  - 配速打散 `diversity_mix.items` 的 slot 顺序一致；
  - 维护重排 `kept_slots` 顺序一致且 `final_score` 最大绝对误差 `< 1e-6`。
- 实现要点：单槽安全判定与 logit 在 chunk 内独立计算；温度 Softmax 的分母/自由能/排序必须在按规范候选顺序归约后的完整合格集上计算；chunk 覆盖必须恰好等于完整候选集合（不重不漏），否则抛 `CHUNK_COVERAGE_MISMATCH` / `CHUNK_DUPLICATE_SLOT`。

### 4.2 拼批规划与短单公平

- 规划器 `ReservationBatchPlanner.plan` 为纯确定性函数：先按 `short → medium → long`（阈值由 `BatchPlannerConfig` 的成本/时长判定）做短单优先 SJF、同档按 `(cost, arrival_seq, order_id)` FIFO 平局排序，再沿该序列在 `max_batch_orders`、`max_batch_cost_units`、`cross_group_coalesce` 组界与 `max_short_response_wait_cost`（批内短单等待预算，单位为成本单元）约束下贪心切批。
- 每个 `BatchDecision` 必须包含唯一 `batch_id`、`order_ids`、`dispatch_order`、`strategy`（`SHORT_FAST_LANE` / `SOLO_DISPATCH` / `SAME_GROUP_COALESCE` / `CROSS_GROUP_COALESCE`）、稳定 `reason_codes`（含 `SPLIT_ORDER_CAP` / `SPLIT_COST_CAP` / `SPLIT_SHORT_WAIT_CAP` / `SPLIT_GROUP_BOUNDARY`）、中文 `rationale` 与 `process_wait_cost` / `response_wait_cost` 投影。
- 每个订单恰好属于一个批次；相同输入两次规划输出逐字段相同。跨组凑批允许不同 `group_key`（配速组）同批以摊薄固定开销；当拼入会使批内短单完成等待超过预算时必须切批并记录原因。
- 每条拼批决策以 `entry_id = "batch-plan:<run_id>:<batch_id>"`、`payload.kind = "reservation_batch_plan"` 追加到 SHA-256 哈希链；逐单日志 `entry_id` 使用 run 作用域 `<run_id>:<order_id>` 以保证重复批次不撞唯一约束，链仍须全链核验通过。

### 4.3 策略版本与停用时段

- 策略 JSON 可选携带 `maint_windows: MaintWindow[]`，发布/回滚经 `TrackPolicyVaultService.validate_policy` 按半开区间契约校验（非法窗口以 `INVALID_MAINT_WINDOW` 拒绝且版本不前进）。
- 协调器对**每个订单**在处理前重新读取 `vault.get_active_policy()`：请求显式 `maint_windows` 与当前策略版本窗合并去重；请求缺省时采用"当前策略窗 + 种子默认窗"合并。因此并发发布或回滚之后处理的新排期必须按当时当前版本排除对应停用时段；批次进行中换版只影响换版后开始处理的订单。
- 并发换版仍受 SQLite WAL `BEGIN IMMEDIATE` + `expected_version` 乐观锁保护，陈旧提交返回 `STALE_POLICY_VERSION`（HTTP 409）并写入拒绝审计。

### 4.4 峰值内存 SLO

- 执行器严格串行、同一时刻只有一个订单在计算，候选按 `chunk_size` 分块，不构造跨订单的最大长度填充张量；结果经 sink 可流式消费（`run_orders(collect_outcomes=False)`）。
- 报告 `memory` 块以 tracemalloc 区间增量峰值计量：`baseline_probe_peak_bytes`（最大成本订单完整流水线探针）、`max_order_peak_bytes`、`batch_peak_bytes`、`peak_ratio_vs_single_order` 与 `within_limit`；同负载下 `batch_peak / baseline` 必须 `<= memory_limit_ratio`（默认 `2.0`）。CLI `bench` 另以独立的逐单循环 vs 流式合批两次测量给出外部 tracemalloc 比值并据此决定退出码。
