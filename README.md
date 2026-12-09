> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# velodrome_track_rank

室内木质自行车馆（250m 西伯利亚松木倾斜赛道）预约时段精排、配速组别滑动窗口打散与木板打磨维护窗调度引擎。

项目采用 **Python 3.11 纯标准库** 实现，不依赖任何第三方运行时包，提供独立子包算法库、CLI 工具与标准库 HTTP JSON 服务（容器内端口 `8000`，Compose 映射宿主机 `19613`）。

## 核心能力与架构

1. `rider_ctx_prep`：解析场地车骑手预约请求（车种校验、倾角耐受、目标配速组别映射、半开期望时段、管胎宽度与胎压校验），支持脏请求批隔离。
2. `pace_welford_norm`：基于单趟 Welford 在线归约与 Chan 并行归并计算赛道湿度、斜坡摩擦系数、道次速度、木板磨损与空气密度均值方差，并在大常数偏移与零方差常数特征下保持数值稳定。
3. `bank_safety_ranker`：安全护栏过滤后执行局部极值平移 LogSumExp 与温度缩放 Softmax 精排（支持 `±500` 量级 logits 稳定计算），通过 Helmholtz 自由能与物理边界触发域外（OOD）拒识，结果缓存严格绑定 `config_hash`。
4. `cadence_div_mixer`：基于滑动窗口限制 `sprint` / `pursuit` / `endurance` 连续同组刷屏，采用最大余额法（Hamilton 配额分配）保证各组配额之和严格守恒。
5. `plank_maint_rerank`：采用严格半开区间 `[start_min, end_min)` 剔除木质斜板打磨/修补维护时段，应用场次临近指数衰减加权，并保证单条预约重排与混长短填充批推理结果严格一致（误差 `< 1e-6`）。
6. `track_policy_vault`：基于 SQLite WAL `BEGIN IMMEDIATE` 事务乐观锁管理配速配额与维护权重版本（发布与回滚），拒绝陈旧版本号并发提交，变更 `config_hash` 后同步失效下游缓存。
7. `velodrome_journal`：SHA-256 哈希链排序凭证日志，支持全链篡改核验与 `fsync + os.replace` 原子 JSON 快照导出。
8. `pace_rank_eval`：离线计算 NDCG@k、MRR 与类内多样性 ILD，显式隔离空正例集合、全负样本桶与空预测集合。

## 快速运行

### 运行单元测试（零第三方依赖）

```bash
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v
```

### 运行 CLI

```bash
PYTHONPATH=src python3 -m velodrome_track_rank.cli demo
PYTHONPATH=src python3 -m velodrome_track_rank.cli degraded
PYTHONPATH=src python3 -m velodrome_track_rank.cli policy state
PYTHONPATH=src python3 -m velodrome_track_rank.cli eval
```

### 启动 HTTP JSON 服务

```bash
PYTHONPATH=src python3 -m velodrome_track_rank.server
# 或使用 Docker Compose（映射 19613:8000）
docker compose up --build
```

### HTTP API 清单

- `GET /healthz`：健康检查与当前生效 `config_hash`
- `GET /routes`：路由清单
- `POST /api/track/rank`：完整预约时段精排、配速打散、修板窗过滤与日志落链
- `POST /api/track/diversify`：独立配速滑动窗口打散
- `POST /api/track/maint-filter`：独立半开维护窗过滤与临近衰减重排
- `GET /api/policy/state`：查询当前策略版本、历史与下游缓存状态
- `POST /api/policy/publish`：乐观锁发布新策略版本
- `POST /api/policy/rollback`：乐观锁回滚至历史策略版本
- `POST /api/eval/rank`：离线评测 NDCG@k、MRR、ILD
- `GET /api/journal/chain`：校验并返回 SHA-256 哈希链凭证日志
