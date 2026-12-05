# 契约规范与持久化架构（`docs/SPEC.md`）

## 1. 模块依赖有向无环图（DAG）

所有跨模块依赖均严格通过目标模块的公开契约（`contracts.py`）或服务门面（`service.py`）进行，禁止穿透私有算法文件，亦无任何循环依赖：

- `token_offsets`（M1）-> 无业务模块依赖
- `tariff_glossary`（M2）-> `core.tariff_vault`
- `effective_epoch`（M3）-> `core.tariff_vault`
- `bilingual_expand`（M4）-> `core.tariff_vault`, `token_offsets`, `tariff_glossary`, `effective_epoch`
- `heading_ranker`（M5）-> `core.tariff_vault`, `bilingual_expand.contracts`
- `ambiguity_gate`（M6）-> `heading_ranker.contracts`
- `customs_trace`（M7）-> `core.tariff_vault`, `token_offsets.contracts`, `effective_epoch.contracts`, `bilingual_expand.contracts`, `heading_ranker.contracts`, `ambiguity_gate.contracts`

## 2. SQLite WAL 数据字典

持久化层由 `src/freight_hs_query/core/tariff_vault.py` 管理，文件数据库自动启用 `PRAGMA journal_mode=WAL` 与外键约束。

| 数据表 | 主键 | 核心字段与跨模块传播语义 |
| :--- | :--- | :--- |
| `tariff_epochs` | `epoch_id` | `effective_from`, `effective_until`, `status` (`STAGED`/`ACTIVE`/`RETIRED`/`CONFLICT_OVERLAP`/`ROLLED_BACK`), `lock_version`, `glossary_revision`, `glossary_digest` |
| `synonym_edges` | `edge_id` | 按 `epoch_id` 隔离的多语同义边 `(term_a, term_b, lang_a, lang_b, weight, hs_hint)` |
| `synset_members` | `(epoch_id, normalized_term)` | 顺序无关归并产出的 `synset_id`、`canonical_term` 与关联 HS 提示列表 |
| `hs_headings` | `(epoch_id, hs_code)` | 税目中英名称、税率、词法关键词集、12 维双语语义轴向量，以及物理容量上限 `max_weight_kg`（千克）与 `max_voltage_v`（伏），用于越限候选降级 |
| `expansion_cache` | `cache_key` | 绑定 `epoch_id + glossary_revision + glossary_digest + config_digest + spec_facts_digest` 的双语词图缓存，指纹（含结构化规格/预填税号）变化自动作废 |
| `trace_receipts` | `trace_id` | 报关查询追踪单、跨模块纪元传播一致性标识 `proof_consistent` 与完整 JSON 证据链 |
| `epoch_audit_log` | `event_id` | 纪元登记、元数据修订、激活与回滚的状态迁移审计记录 |

## 3. 跨模块版本传播协议

当运维通过 CLI `activate-epoch` 或 HTTP `POST /api/epochs/activate`（或 `/rollback`）切换活跃税则纪元时：

1. `effective_epoch` 在 SQLite 事务中校验 `expected_version == lock_version` 且目标纪元非 `CONFLICT_OVERLAP`，原子更新旧 `ACTIVE` 为 `RETIRED`/`ROLLED_BACK`、目标纪元为 `ACTIVE` 并递增版本号。
2. `bilingual_expand` 每次读取当前 `ACTIVE` 纪元的 `(epoch_id, glossary_revision, glossary_digest)` 并比对 `expansion_cache` 记录；任何纪元/词典/配置指纹不一致均触发自动失效（`INVALIDATED_EPOCH_CHANGE` / `INVALIDATED_GLOSSARY_CHANGE` / `INVALIDATED_CONFIG_CHANGE`）并重算词图。
3. `heading_ranker` 严格依据 `ExpansionLattice.epoch_id` 从 `hs_headings` 加载对应年度税目目录与向量。
4. `customs_trace` 核验活跃纪元、扩展词图纪元与排序纪元三者完全一致，并生成带防篡改 `proof_digest` 的 `CustomsTraceReceipt`；若出现漂移则强制标记 `EPOCH_DRIFT_DETECTED` 并转为 `MANUAL_REVIEW`。

## 4. HTTP JSON API 与 CLI 契约

### HTTP 路由（容器内端口 `8000`，Compose 映射宿主机 `18203`）

- `GET /healthz`：健康检查与当前活跃税则纪元版本号。
- `GET /routes`：返回已注册路由清单。
- `POST /api/rewrite`：入参 `{"query": "...", "declaration_id": "...", "prefilled_hs_code": "...", "weight_kg": 12.5, "voltage_v": 48}`（可选 `prefilled_hs_codes`、或嵌套 `prefilled: {hs_code, weight_kg, voltage_v}`），输出切分偏移、结构化规格事实、双语扩展词图、HS 税目候选排序、校准门控决策与追踪单。预填税号仅作排序提速信号且须与品名主判核对，预填重量/电压参与税目物理上限核验。
- `GET /api/epochs`：列出全部税则纪元。
- `POST /api/epochs`：登记新税则纪元；若生效时间窗重叠返回 `409 Conflict` 并附重叠区间列表。
- `POST /api/epochs/activate`：入参 `{"epoch_id": "...", "expected_version": 1}`；版本号过期或窗口冲突返回 `409 Conflict`。
- `POST /api/epochs/rollback`：入参 `{"epoch_id": "...", "expected_version": 2}`；原子回滚并清理陈旧缓存。
- `GET /api/traces` 与 `GET /api/traces/{trace_id}`：检索持久化追踪单与跨模块纪元一致性汇总。
- `GET /api/cache/stats`：查看扩展词图版本缓存分布。

### CLI 子命令

- `python3 -m freight_hs_query.cli demo`
- `python3 -m freight_hs_query.cli degraded`
- `python3 -m freight_hs_query.cli rewrite --query "..." [--seed] [--prefilled-hs-code 8507.60] [--weight-kg 12.5] [--voltage-v 48]`
- `python3 -m freight_hs_query.cli activate-epoch --epoch-id HS-2026-CN --expected-version 1 [--rollback]`
- `python3 -m freight_hs_query.cli trace [--trace-id TRC-... | --epoch-id HS-2025-CN]`
