> 本地环境准备见 [RUNNING.md](RUNNING.md)。当前执行环境不提供 Docker，不要先尝试 `docker compose`。

# 跨境货运品名跨语查询改写与税则词典生效系统 (`freight_hs_query`)

面向跨境报关与货运清关场景的纯 Python 3.11 标准库搜索改写与税则版本生效系统：输入中英混排、含全角规格单位或缩写的报关品名查询，产出绑定当前生效税则纪元的双语扩展词图、异构融合排序的 HS 税目候选单、温度缩放校准后的放行/转人工复核决策及可审计追踪单。

## 核心能力与模块划分

系统采用严格无环的 7 模块物理子包架构（`src/freight_hs_query/`），底层以 SQLite WAL（`core/tariff_vault.py`）承载跨模块状态与版本传播：

1. `token_offsets`：中英混排、缩写、全角规格单位与 Unicode 组合字符保序切分与精确原文字符 Offset 回切验证。
2. `tariff_glossary`：跨境贸易多语同义等价类词典归并（并查集 + 顺序无关规范代表元与稳定 `synset_id`）。
3. `effective_epoch`：税则年度纪元半开生效时间窗管理、重叠冲突检测（`CONFLICT_OVERLAP`）与乐观锁版本号防陈旧覆盖。
4. `bilingual_expand`：绑定当前活跃税则纪元的双语查询扩展词图构建，以及按 `(query, epoch_id, glossary_revision, glossary_digest, config_digest)` 自动作废旧缓存重算。
5. `heading_ranker`：BM25 词法通道与双语语义向量通道的 RRF + 经验分位数校准融合（正缩放不变），以及 LogSumExp 数值稳定 Softmax 归一化。
6. `ambiguity_gate`：税目候选温度缩放概率校准（NLL 最小化拟合 `T` 与 ECE 验证），以及对高歧义竞争与分布外（OOD）未知新品名的显式拒识转人工复核。
7. `customs_trace`：跨 `effective_epoch -> bilingual_expand -> heading_ranker` 纪元一致性传播证明、双语扩展证据与持久化报关检索追踪单。

## 快速运行（零第三方依赖）

环境要求：Python 3.11+（仅使用标准库，无需 `pip` 安装）。

```bash
# 运行全部单元测试与端到端集成测试
PYTHONPATH=src python3 -m unittest discover -s tests -p "test_*.py" -v

# 运行端到端演示（2025 基线检索 -> 缓存命中 -> 冲突窗拦截 -> 激活 2026 纪元 -> 缓存自动失效重算）
PYTHONPATH=src python3 -m freight_hs_query.cli demo

# 运行脏数据与降级场景（组合字符偏移、高歧义竞争、OOD 未知新品名与空串显式拒识）
PYTHONPATH=src python3 -m freight_hs_query.cli degraded

# 执行单条报关品名跨语改写与排序（货主预填税号仅作提速信号，重量/电压按税目物理上限核验）
PYTHONPATH=src python3 -m freight_hs_query.cli rewrite --seed --query "Li-ion电池 3.7V/２０００ｍＡｈ 便携设备用锂电芯"
PYTHONPATH=src python3 -m freight_hs_query.cli rewrite --seed --query "Li-ion电池 3.7V 便携设备用锂电芯" --prefilled-hs-code 8507.60 --weight-kg 2.5 --voltage-v 3.7

# 启动内置多线程 HTTP JSON 服务（容器内监听 8000，compose 映射宿主机 18203）
PYTHONPATH=src python3 -m freight_hs_query.server --host 0.0.0.0 --port 8000
```

## 容器部署

```bash
docker compose up --build -d
curl -s http://127.0.0.1:18203/healthz
curl -s http://127.0.0.1:18203/routes
```

## 文档索引

- 深度设计与陷阱映射：[docs/DEPTH.md](docs/DEPTH.md)
- 契约规范、数据表与接口定义：[docs/SPEC.md](docs/SPEC.md)
