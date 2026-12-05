# 工程深度与陷阱登记（`freight_hs_query`）

- 项目名称：跨境货运品名跨语查询改写与税则词典生效系统
- 领域：AI/ML - 搜索与推荐
- 子方向：查询改写与词典版本生效
- 规模：精简
- 运行形态：纯后端 CLI + 标准库 HTTP JSON API + SQLite WAL 持久化
- 运行依赖：Python 3.11 纯标准库（零第三方依赖）

## 功能模块

| 编号 | 模块名称 | 核心职责与输入输出契约 | 核心源码位置 | 专属测试 |
| :--- | :--- | :--- | :--- | :--- |
| M1 | `token_offsets` | 中英混排/缩写/全角规格与组合字符切分，保障原文精确字符 Offset 回切 | `src/freight_hs_query/token_offsets/contracts.py`, `src/freight_hs_query/token_offsets/span_tokenizer.py`, `src/freight_hs_query/token_offsets/service.py` | `tests/test_token_offsets.py` |
| M2 | `tariff_glossary` | 多语贸易品名同义等价类并查集归并，输出顺序无关规范代表元与摘要指纹 | `src/freight_hs_query/tariff_glossary/contracts.py`, `src/freight_hs_query/tariff_glossary/synset_merger.py`, `src/freight_hs_query/tariff_glossary/service.py` | `tests/test_tariff_glossary.py` |
| M3 | `effective_epoch` | 税则年度纪元半开生效窗重叠检测、冲突标记与乐观锁原子切换/回滚 | `src/freight_hs_query/effective_epoch/contracts.py`, `src/freight_hs_query/effective_epoch/epoch_ledger.py`, `src/freight_hs_query/effective_epoch/service.py` | `tests/test_effective_epoch.py` |
| M4 | `bilingual_expand` | 绑定活跃税则纪元的双语查询扩展词图构建与版本指纹缓存自动失效重算 | `src/freight_hs_query/bilingual_expand/contracts.py`, `src/freight_hs_query/bilingual_expand/lattice_expander.py`, `src/freight_hs_query/bilingual_expand/service.py` | `tests/test_bilingual_expand.py` |
| M5 | `heading_ranker` | BM25 与双语语义向量异构尺度 RRF/分位数校准融合与数值稳定 Softmax 打分 | `src/freight_hs_query/heading_ranker/contracts.py`, `src/freight_hs_query/heading_ranker/hybrid_scorer.py`, `src/freight_hs_query/heading_ranker/service.py` | `tests/test_heading_ranker.py` |
| M6 | `ambiguity_gate` | 税目候选温度缩放概率校准（NLL/ECE）与高歧义/OOD 未知新品名显式拒识 | `src/freight_hs_query/ambiguity_gate/contracts.py`, `src/freight_hs_query/ambiguity_gate/calibration_gate.py`, `src/freight_hs_query/ambiguity_gate/service.py` | `tests/test_ambiguity_gate.py` |
| M7 | `customs_trace` | 跨模块税则纪元传播一致性证明、双语扩展证据链与 SQLite 追踪单落库 | `src/freight_hs_query/customs_trace/contracts.py`, `src/freight_hs_query/customs_trace/provenance_builder.py`, `src/freight_hs_query/customs_trace/service.py` | `tests/test_customs_trace.py` |

## 陷阱登记

| 陷阱编号 | 业务场景与工程难点 | 防御实现要点 | 处理位置 | 测试 |
| :--- | :--- | :--- | :--- | :--- |
| TRAP-22 | 跨境多语同义别名等价类归并（输入边打乱或翻转后代表元漂移） | 并查集连通分量内按 `(lang_priority, len, norm_term)` 确定性选举唯一规范代表元，并对有序成员集哈希生成稳定 `synset_id` 与词典摘要 | `src/freight_hs_query/tariff_glossary/synset_merger.py` | `tests/test_tariff_glossary.py::TestTariffGlossary::test_trap_22_permutation_invariant_canonical_representative` |
| TRAP-25 | 税则年度纪元生效时间窗重叠与边界贴合误判 | 半开区间 `[effective_from, effective_until)` 精确求交，允许相邻纪元边界贴合，真重叠及开放结束窗冲突自动标记 `CONFLICT_OVERLAP` 并拒绝生效 | `src/freight_hs_query/effective_epoch/epoch_ledger.py` | `tests/test_effective_epoch.py::TestEffectiveEpoch::test_trap_25_overlapping_window_marked_and_blocked_from_activation` |
| TRAP-26 | 税则词典元数据编辑与纪元切换并发写入被陈旧提交静默覆盖 | SQLite 事务内执行 `UPDATE ... WHERE epoch_id=? AND lock_version=?` 原子乐观锁校验，陈旧版本号抛出 `StaleVersionError` 拒绝覆盖 | `src/freight_hs_query/effective_epoch/epoch_ledger.py` | `tests/test_effective_epoch.py::TestEffectiveEpoch::test_trap_26_optimistic_lock_rejects_stale_metadata_write` |
| TRAP-31 | 税目候选打分在极端正/负 logits 下 Softmax 溢出或下溢产生 NaN/Inf | 严格采用先减 `max_logit` 的 `stable_logsumexp` 与 `stable_softmax`，拒绝非有限值并保证概率和误差小于 `1e-12` | `src/freight_hs_query/heading_ranker/hybrid_scorer.py` | `tests/test_heading_ranker.py::TestHeadingRanker::test_trap_31_extreme_positive_and_negative_logits_softmax_stability` |
| TRAP-44 | 未校准税目概率过自信与分布外（OOD）未知新品名误判放行 | 网格扫描 + 黄金分割搜索最小化 NLL 拟合温度缩放系数 `T` 降低 ECE，结合词法覆盖率、余弦相似度、Top2 间隔与归一化熵显式拒识转人工复核 | `src/freight_hs_query/ambiguity_gate/calibration_gate.py` | `tests/test_ambiguity_gate.py::TestAmbiguityGate::test_trap_44_temperature_scaling_reduces_nll_and_ece` |
| TRAP-45 | 中英混排 + 全角单位 + Unicode 组合字符品名切分后字符偏移错位 | 直接在原始 Unicode 码点索引空间切分，保持组合字符簇不拆断并在切片后单独做 NFKC/去零宽规范化，确保 `raw[start:end] == surface` | `src/freight_hs_query/token_offsets/span_tokenizer.py` | `tests/test_token_offsets.py::TestTokenOffsets::test_trap_45_combining_marks_and_fullwidth_exact_roundtrip` |
| TRAP-50 | BM25 无界得分与余弦相似度异构尺度下线性融合随倍率崩溃 | 采用并列平均名次的 RRF 与经验分位数校准融合，严格满足单调正缩放不变性（BM25 乘以任意正常数排名完全不变） | `src/freight_hs_query/heading_ranker/hybrid_scorer.py` | `tests/test_heading_ranker.py::TestHeadingRanker::test_trap_50_scale_invariance_under_bm25_constant_multiplier` |
| TRAP-54 | 税则纪元切换、词典修订或扩展配置变更后命中陈旧扩展缓存 | 扩展缓存键绑定 `(normalized_query, epoch_id, glossary_revision, glossary_digest, config_digest, spec_facts_digest)`，检出指纹漂移即自动删除旧缓存并实时重算 | `src/freight_hs_query/bilingual_expand/lattice_expander.py` | `tests/test_bilingual_expand.py::TestBilingualExpand::test_trap_54_epoch_switch_invalidates_stale_expansion_cache` |
| TRAP-60 | 报关单货主预填税号被直接采信，错报候选反超品名主判；重量/电压规格被当普通词展开而忽略税目物理容量上限 | 预填税号仅按加性小幅提速且须与品名主判名称相关度核对，严重背离（含目录外码）时强制 `MANUAL_REVIEW`（`PREFILL_NAME_SEVERE_DISAGREE`）；结构化抽取重量/电压规格（不展开为检索词并纳入缓存键），越限候选以 logit 惩罚降级、置 `eligible_for_high_confidence=False` 并失去高置信排位，门控以 `TOP_CANDIDATE_PHYSICAL_EXCEEDED` 兜底拒识；全部规格/预填/越限依据落 `trace_receipts` 溯源单 | `src/freight_hs_query/heading_ranker/hybrid_scorer.py`, `src/freight_hs_query/ambiguity_gate/calibration_gate.py`, `src/freight_hs_query/customs_trace/provenance_builder.py` | `tests/test_heading_ranker.py::TestHeadingRanker::test_physical_ceiling_demotes_candidate_beyond_high_confidence`, `tests/test_end_to_end.py::TestEndToEnd::test_prefilled_hs_and_physical_limits_through_entry_points` |
