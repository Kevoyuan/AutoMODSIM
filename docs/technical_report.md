# TopoResearch 技术报告：面向有限元结构设计的自主算法发现与评估陷阱诊断

> **结项技术报告** · 版本 `v2.1.0` · 基于真实 CPU 有限元求解、独立 `scikit-fem` 交叉验证与 Phase 1–9 多阶段受控实验

![TopoResearch 闭环自主算法发现架构](figures/architecture.png)

---

## 摘要

受 Karpathy `autoresearch` 启发，**TopoResearch**（原 AutoMODSIM）研究大语言模型（LLM）代码代理如何在无模型训练、纯 CPU 闭环有限元反馈下，自主发现、评估与改进物理约束结构优化算法。本文系统汇总了从粗网格过拟合诊断与修复（Phase 3–4）、多工况开发集与同预算随机对照（Phase 5）、受载方向条件化与跨模型验证（Phase 6）、预注册冻结迁移（Phase 7），到强非 LLM 对照与独立 `scikit-fem` 交叉验证（Phase 8）、组件因果消融与非悬臂边界条件泛化及同预算外层 LLM vs. 非 LLM 发现对照（Phase 9）的完整实证结果。

主要科研结论如下：

1. **评估器失真主导了早期失败（Phase 3–4）**：在 1.0 mm 粗网格上，自主发现策略在开发集取得 8.10%–10.38% 提升，但在 0.5 mm 细网格盲测中全部劣于原始随机启发式（`+0.52%` 至 `+0.80%`）。细网格评估（`--refinement 2`）修正了排名翻转并消除了单向盲测算例（Case A）上的系统性劣化，但因开发集缺少多工况算例，在双向盲测算例（Case B）上仍落后于充分收敛的 SIMP（`-5.75%` 对 `-11.60%`）。
2. **多工况开发集与受载轴条件化解决单/双工况权衡（Phase 5–6）**：加入 `multi_load_dev` 排除了“纯增求解次数”假说（480 次随机对照仅达 `1.7983`，自主轨迹 234–264 次求解达 `1.5958`–`1.7183`），同时暴露出单向/双向弯曲的截面权衡；在 `request["problem"]` 中显式暴露 `load_axes` 并使用模型无关 `exchange-editor` 后，仅 5 轮修订（174 次 FEM 求解）即收敛至载荷轴感知先验 + 应变能 BESO，`phase6-run1` 以 25 次求解在 Case A 与 Case B 上双双超越 100 次收敛 SIMP。
3. **预注册迁移、强非 LLM 基线与机器精度跨求解器验证（Phase 7–8）**：在 24 次 FEM 求解预算下，`phase6-run1` 在 Phase 7 预注册四组配置中有三组于 0.5 mm 和 0.333 mm 两档网格均超过 3 个百分点门槛；Phase 8 将内部 P1 求解器与独立第三方 `scikit-fem 12.0.2` P1/Q1 交叉核验（P1 最大相对误差 **`1.26 × 10⁻¹²`**），并在矩形、L 型支架及穿孔悬臂梁 5 个算例中的 4 个上同时领先 `reference_beso`、`general_simp`、`parametric_search` 与 `hybrid`（双轴矩形 Q1 上 `general_simp` 略优 `+0.63%`，与 Phase 7 的 `Within margin` 判定一致）。
4. **因果消融揭示“初始化 vs. 反馈优化”区间分化与停滞机理（Phase 9 消融）**：横跨 6 种变体 × 5 种几何 × 100 次求解（共 **3,000 次消融 FEM 求解**，P1 最大相对误差 **`4.45 × 10⁻¹²`**）表明：在规则矩形悬臂梁上，约 98% 的收益来自第 1 次调用的载荷感知先验（`ai_prior_only`）；而在 L 型支架与穿孔域上，仅靠先验并不具备竞争力，后续基于应变能的 BESO 反馈迭代带来核心增益（穿孔悬臂梁自 Call 1 降至 Call 100 降低 `-41.8%`）。高预算停滞则源于 `staleness` 饱和导致 `42–67` 次重复掩码提案。
5. **跨边界条件过拟合风险与外层发现的峰值—均值—成本权衡（Phase 9 外层对照）**：将悬臂梁调优的 `phase6` 直接迁移至细长简支桥（`bridge_heldout_long`）会导致相对 `reference_beso` **`+23.0%`** 的柔度劣化。在非悬臂开发集与严格对齐的 **144 次开发 FEM 求解**预算下，最优 LLM 轨迹（`llm_codex_run2`）取得 **`+7.18%`** 开发提升（随机基因搜索 `+4.79%`，演化基因搜索 `+2.30%`）并在两座未见简支桥上均列第一；但 LLM 平均开发墙钟耗时为非 LLM 对照的 **`~15.6×`**（`623.4 s` 与 `145k–199k` tokens 对 `39.9 s` 与 `0` tokens），单条轨迹在未见双轴安装支架上存在明显方差（`llm_codex_run1` 退化 `+7.0%`），当前小样本实验**尚未证明 LLM 在留出集平均性能上系统性优于非 LLM 搜索**。

![TopoResearch 自主进化曲线与 3D von Mises 应力场对比](teaser.png)

---

## 1. 问题定义与受保护的 CPU 有限元评估器

TopoResearch 将问题严格拆分为四个职责边界（核心仅依赖 `numpy` 与 `scipy`，独立验证可选 `scikit-fem`）：

1. **受保护物理层（`toporesearch/problems.py`、`fem.py`、`cross_solver.py`）**：
   - 支持规则矩形悬臂梁、L 型支架、穿孔悬臂梁（`holed_cantilever_z`）、简支桥（`SimplySupportedProblem`）与双耳安装支架（`MountingBracketProblem`）等 2D/3D 体素域，显式暴露 `load_axes` 与 `bc_type`。
   - 几何可行性门控要求：保留完整支座与加载垫块（`pads`）、单一面连通实体（2D 为 4 连通，3D 为 6 连通）、体积分数满足 $V / V_0 \le f_{\max}$。非法掩码消耗 1 次提案配额，不计入 FEM 求解次数。
   - 有限元求解采用精确 Freudenthal 单纯形剖分与各向同性小变形线弹性 P1 单元，`scipy.sparse.linalg.spsolve` 直接求解；并通过独立 `scikit-fem 12.0.2` P1 四面体（`MeshTet`）与 Q1 六面体（`MeshHex`）交叉核验。
   - 当 `--refinement 2` 开启时，每个设计体素细分为 $2^d$ 个子体素（0.5 mm 步长）求解，并将子体素应变能聚合映射回设计网格的 `cell_energy`，保持策略接口不变。
2. **唯一可变策略（`design.py`）**：
   - 在隔离的 `worker.py` 子进程（默认 `--sandbox process`，可选 `--sandbox docker` 容器隔离）中调用 `propose_design(request)`，仅读取 `step`、`seed`、`domain`、`pads`、`target`、`problem`（含 `load_axes`、`bc_type`）及当前最优设计 `best`（含 `score`、`mask`、`energy`、`params`），仅返回二值掩码。
3. **外层棘轮控制器（`toporesearch/engine.py`、`manifest.py`）**：
   - 每轮修订在开发集所有 `(case, seed)` 上以相同预算评估，按参考柔度归一化并取均值。
   - 仅当全部开发算例可行且归一化均分严格下降超过 $10^{-9}$ 时保留（`keep`）并更新 `accepted.py`，否则回滚（`discard`）。每轮前后校验核心文件的 SHA-256 指纹，并通过追加式目录与 `manifest.json` 绑定全部输入与输出哈希。
4. **留出评估与基线对照（`comparison.py`、`simp.py`、`baselines.py`、`outer_baselines.py`）**：
   - 内层基线涵盖过滤 SIMP（`simp`）、支持任意掩码与多边界条件的 `GeneralSIMP`、Huang & Xie 敏感度过滤 BESO（`reference_beso`）、无梯度参数搜索（`parametric_search`）与能量启发式（`hybrid`）。
   - 外层非 LLM 对照在 8 维边界条件无关算法基因空间中运行同预算演化搜索（`non_llm_evolution`）与去重随机搜索（`non_llm_random`）。

---

## 2. Phase 3–9 实验演进与实测数据

### 2.1 Phase 3 → Phase 4：粗网格过拟合的诊断与修复

在 [Phase 3](../results/phase3-replication/README.md) 中，3 组独立 Codex 轨迹在 1.0 mm 粗网格开发集上取得 8.10%–10.38% 提升，但在 0.5 mm 盲测 Case A 上全部劣于原始随机启发式（`+0.52%` 至 `+0.80%`）。

在 [Phase 4](../results/phase4-fine-mesh/README.md) 中，对 Phase 3 的 5 个冻结策略进行 1.0 mm 与 0.5 mm 交叉重打分：粗网格将 `run2`（`1.2625`）错排在 `run3`（`1.2723`）之前，而 0.5 mm 细网格正确将 `run3`（`1.4244`）排在 `run2`（`1.4399`）之前，与盲测 Case B 排序一致。随后使用 `--refinement 2` 重跑 3 组 Codex 轨迹（各 15 轮修订）：Case A 劣化消失（`phase4-run1`: `-0.00%`，`phase4-run2`: `-0.04%`），但因开发集仅含单向算例，Case B 最优仅达 `-5.75%`，远落后于充分收敛的 `simp-100`（`-11.60%`）。

### 2.2 Phase 5：多工况开发集与同预算随机对照

在 [Phase 5](../results/phase5-multiload-dev/README.md) 中，将非对称双向悬臂梁 `multi_load_dev` `(8, 5, 4)` 加入 `DEV`，并设立两项严格对照：
- **开发集同预算对照**：连续运行原始 `random` 启发式 480 次求解（80 次/对），归一化均分仅降至 **`1.798267`**；3 组 Codex 轨迹仅用 234–264 次求解即降至 **`1.595771`–`1.718329`**。
- **盲测加预算对照**：在 Case B 上将 `random` 从 25 次增至 80 次（`initial-80`）仅带来 **`-1.01%`** 改进，排除了“提升仅来自多跑求解”的解释。

同时，`phase5-run3` 在 Case B 上以 25 次求解达到 `-11.06%`，追平 100 次收敛 SIMP（`-11.08%`），却在 Case A 上倒退 `+33.29%`。代码审计显示，Codex 自主发明了带横向加劲肋的**空心箱型梁先验**（`radius = max(|y|, |z|)`），因接口未提供受载方向，无法在单向 Case A 上切换回工字梁截面。

### 2.3 Phase 6：`load_axes` 条件化与跨模型验证

在 [Phase 6](../results/phase6-load-aware/README.md) 中，在 `Problem` 中显式暴露 `load_axes`，并通过模型无关的 `toporesearch exchange-editor` 串行运行 3 组隔离 Subagent 轨迹（每组仅 5 轮修订，174 次 FEM 求解）。全部 3 组轨迹在开发集上达到 `1.5794`–`1.6016`（提升 16.28%–17.44%），并收敛至确定性的“载荷轴感知解析初值 + 保连通 Dijkstra 桥接 + 应变能 BESO 局部置换”算法。

### 2.4 Phase 3–6 的 A/B 留出评估汇总（0.5 mm，种子 `47/53/67/71/83`）

| 方法 | 阶段特征 | 求解/pair | Case A（单向弯曲） | Case B（双向弯曲） | A vs initial-25 | B vs initial-25 |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| `initial-25` | 原始随机启发式 | 25 | `0.027439` (det.) | `0.024505 ± 0.000234` | +0.00% | +0.00% |
| `initial-80` | 随机加预算对照 | 80 | `0.027439` (det.) | `0.024257 ± 0.000149` | +0.00% | -1.01% |
| `phase4-best` | 0.5 mm，无多工况 | 25 | `0.027464 ± 0.000051` | `0.023245 ± 0.000074` | +0.09% | -5.14% |
| `phase5-run2` | 0.5 mm + 多工况，无 `load_axes` | 25 | `0.030603 ± 0.000534` | `0.021926 ± 0.000107` | +11.53% | -10.53% |
| `phase5-run3` | 0.5 mm + 多工况，无 `load_axes` | 25 | `0.036572 ± 0.002784` | `0.021794 ± 0.000033` | +33.29% | -11.06% |
| **`phase6-run1`** | **0.5 mm + `load_axes`（交换代理）** | **25** | **`0.028014` (det.)** | **`0.021750` (det.)** | **+2.09%** | **-11.24%** |
| **`phase6-run2`** | **0.5 mm + `load_axes`（交换代理）** | **25** | **`0.027437` (det.)** | **`0.021894` (det.)** | **-0.01%** | **-10.66%** |
| `phase6-run3` | 0.5 mm + `load_axes`（交换代理） | 25 | `0.029941` (det.) | `0.021894` (det.) | +9.12% | -10.66% |
| `simp-24` | 过滤 SIMP（12 轮） | 24 | `0.032841` (det.) | `0.021916` (det.) | +19.69% | -10.56% |
| `simp-100` | 过滤 SIMP（50 轮收敛） | 100 | `0.030685` (det.) | `0.021789` (det.) | +11.83% | -11.08% |

### 2.5 Phase 7 的冻结策略迁移

Phase 7 在选定最终尺寸前冻结了策略、基线、预算及判读规则。矩形梁为 `11 × 5 × 4`，L 型支架为 `10 × 6 × 3`，分别测试 z 单轴和 y/z 双轴载荷。各方法在 1 mm 网格上搜索，预算为 24 次 FEM 求解，再用同一胜出掩码在两档细网格分别复算。14 个回合全部完成，共 336 次搜索求解与 28 次复算。[实验协议](../results/phase7-transfer/protocol.md) · [逐回合数据](../results/phase7-transfer/summary.json)

| 配置 | 同预算对照 | 柔度降低（0.5 mm） | 柔度降低（约 0.333 mm） |
| --- | --- | ---: | ---: |
| 矩形梁，单轴 | SIMP-24 | 11.51% | 13.40% |
| 矩形梁，双轴 | SIMP-24 | 0.75% | 0.13% |
| L 型支架，单轴 | Hybrid-24 | 12.54% | 13.73% |
| L 型支架，双轴 | Hybrid-24 | 25.26% | 25.79% |

### 2.6 Phase 8 强非 LLM 对照、独立 `scikit-fem` 交叉验证与溯源 Profiling

![Phase 8 24 次 FEM 求解同预算基线对照](figures/phase8_baselines.png)

在 [Phase 8](../results/phase8-controls/README.md)（溯源加固后运行 `run_20261201T231441Z_dd9e6db3`）中，新增三类强非 LLM 基线（Huang & Xie 敏感度过滤 `reference_beso`、同参数空间无梯度 `parametric_search`、支持任意非矩形/穿孔域的 `general_simp`），引入全新穿孔算例 `holed_cantilever_z`（`11×6×3` 中心贯通孔），并对全部 25 个胜出掩码使用第三方开源库 `scikit-fem 12.0.2` 进行独立 P1 四面体与 Q1 六面体复算：

1. **独立求解器精度验证**：25 个胜出掩码上 `scikit-fem` P1 与自研 `fem.py` 的最大相对柔度误差为 **`1.26 × 10⁻¹²`**（机器精度），排除了内部刚度组装或面力积分存在系统性数值错误的可能。
2. **强非 LLM 对照与跨单元族稳定性（24 次 FEM，0.5 mm）**：在 `rectangle_z`、`bracket_z`、`bracket_yz` 与 `holed_cantilever_z` 四个算例上，`phase6` 在 P1 四面体与独立 Q1 六面体双求解器上均位列第一（优于 `reference_beso` 3.7%–20.6% P1 / 4.2%–24.6% Q1，并直接击败同预算 `general_simp`）。在 `rectangle_yz` 上，P1 略倾向 `phase6`（`-0.54%`）而 Q1 略倾向 `general_simp`（`+0.63%`），独立印证了 Phase 7 的 `Within margin` 判定。
3. **溯源核验 Profiling 与无迭代上限同墙钟预算（5.0 s 进程内）**：`manifest.json` 绑定的分步计时表明，子进程隔离模式与进程内总耗时的残差占比达 **`93.1%–95.2%`**（`phase6` 24 次进程内 `propose_design` 本身仅耗 **`0.019 s`**）。在移除 `general_simp` 人为迭代上限的 5.0 s 进程内同墙钟预算下，`phase6` 在 `rectangle_z`（314 次求解）与 `bracket_z`（670 次求解）分别在第 **5** 次与第 **21** 次求解后即陷入平台期，而 `reference_beso`（`bracket_z` 645 次求解，第 406 次仍改善）与 `general_simp`（724 次求解 / 362 步）持续收敛，使 `bracket_z` 差距缩小至 `0.6%`。

### 2.7 Phase 9 组件消融、参数敏感性与非悬臂边界条件泛化

![Phase 9 组件消融与高预算停滞诊断](figures/ablation_regime_split.png)

在 [Phase 9 消融研究](../results/phase9-ablation/README.md)（`run_20261201T214202Z_4f580a77`）中，将 `phase6` 拆解为 `random`、`ai_prior_only`、`reference_beso`、`ai_prior_plus_ref_beso`、`phase6_iso_no_sym`、`full_phase6` 六个独立变体，在 5 种几何上各运行 100 次 FEM 求解（共 **3,000 次消融 FEM 求解**，全部审计掩码最大 `scikit-fem` P1 相对误差 **`4.45 × 10⁻¹²`**）：

1. **清晰的“先验主导 vs. 反馈主导”区间分化**：
   - 在**规则矩形悬臂梁**（`rectangle_z`、`rectangle_yz`）上，`ai_prior_only` 在第 1 次求解即分别取得 `0.028895` 与 `0.024469`，贡献了 `full_phase6` 最终优势的约 **98%**，甚至在 Call 1 就优于 100 次求解的 `reference_beso`（`0.030081`、`0.026366`）。
   - 在**非矩形与穿孔域**（`bracket_z`、`bracket_yz`、`holed_cantilever_z`）上，`ai_prior_only` 单独表现不佳（Call 100 为 `0.098837`、`0.071785`、`0.082798`）；反而是基于应变能反馈的 BESO 细化（`ai_prior_plus_ref_beso` → `phase6_iso_no_sym` → `full_phase6`）贡献了核心下降，例如 `holed_cantilever_z` 从 Call 1 的 `0.108463` 降至 Call 24 的 `0.063857` 与 Call 100 的 `0.063073`（`-41.8%`）。
2. **高预算停滞的精确诊断**：`full_phase6` 在 `rectangle_z`、`bracket_z`、`bracket_yz` 的 100 次求解中仅探索了 `33–58` 个唯一掩码（产生 `42–67` 次重复提案），根因在于 `staleness` 计数器饱和并使 `swap_frac` 衰减至 `0.008`，将搜索锁死在局部重复掩码上。
3. **`reference_beso` 参数敏感性与非悬臂边界条件拓展**：在 $3 \times 3$ 半径/置换比例网格扫描中，即使最优配置（`r=1.2`）的 `reference_beso` 在 24 次求解下仍略落后于 `full_phase6`（`0.030059` vs `0.028755`；`0.067073` vs `0.065736`）。将 `fem.py`、`cross_solver.py` 与 `GeneralSIMP` 扩展至 `simply_supported` 简支桥与 `mounting_bracket` 双耳安装支架后，P1 跨求解器误差保持在 **`<= 7.48 × 10⁻¹³`**。

### 2.8 Phase 9 同预算外层控制实验（LLM vs. 非 LLM 算法发现）

![Phase 9 外层算法发现的峰值潜力、均值泛化与成本权衡](figures/outer_loop_tradeoff.png)

在 [Phase 9 外层控制研究](../results/phase9-outer-loop/README.md)（`run_20261201T214911Z_60814f77`）中，三类外层搜索器从完全相同的初始算法 `reference_beso`（`score = 1.0000`）出发，在非悬臂开发集（`bridge_dev`、`mount_dev`）上执行严格对齐的 **144 次开发 FEM 求解**（6 轮 × 4 回合 × 6 次求解），每类运行 2 条独立轨迹，并在 3 个未见非悬臂盲测算例（`bridge_heldout_long`、`bridge_heldout_deep`、`mount_heldout_biaxial`）上进行 24 次求解 0.5 mm 审计（全部 27 组盲测最大 `scikit-fem` P1 误差 **`7.48 × 10⁻¹³`**）：

| 发现家族 / 基线 | 开发集提升（最优 / 均值） | 平均开发墙钟耗时（Tokens） | `bridge_long` P1（最优 / 均值） | `bridge_deep` P1（最优 / 均值） | `mount_biaxial` P1（最优 / 均值） |
| --- | ---: | ---: | ---: | ---: | ---: |
| `reference_beso` *(起点)* | 0.00% | — | 0.003906 | 0.002193 | 0.043263 |
| `general_simp` *(经典基线)* | — | — | 0.004069 (`+4.2%`) | 0.002188 (`-0.2%`) | 0.043156 (`-0.2%`) |
| `phase6` *(悬臂梁先验迁移)* | — | — | 0.004803 (**`+23.0%`**) | 0.002095 (`-4.5%`) | **0.040630** (`-6.1%`) |
| **`LLM Codex (gpt-6.2-sol)`** | **+7.18%** / **+5.90%** | 623.4 s (`172k` tok) | **0.003842** / 0.003930 (`+0.6%`) | **0.002092** / 0.002121 (`-3.3%`) | 0.042685 / 0.044486 (`+2.8%`) |
| `Non-LLM Random Genome` | +4.79% / +4.77% | **31.8 s** (`0` tok) | 0.003910 / 0.004040 (`+3.4%`) | 0.002107 / **0.002114** (`-3.6%`) | 0.042407 / 0.047149 (`+9.0%`) |
| `Non-LLM Evolution Genome` | +2.30% / +1.15% | 48.0 s (`0` tok) | 0.003906 / **0.003925** (`+0.5%`) | 0.002117 / 0.002155 (`-1.7%`) | 0.043263 / **0.043771** (`+1.2%`) |

核心科学启示：
1. **先验过拟合风险**：悬臂梁调优的 `phase6` 迁移到细长简支桥 `bridge_heldout_long` 时，由于根部变截面假设与跨中弯矩分布失配，造成 **`+23.0%`** 的显著劣化。
2. **峰值能力与单轨迹方差并存**：针对非悬臂开发集重新运行外层循环后，`llm_codex_run2` 自主综合出按 `bc_type` 分支的力学先验与算子（`+7.18%` 开发提升，并在两座未见简支桥均居第 1）；但 `llm_codex_run1` 在未见双轴安装支架上退化 `+7.0%`（`0.046286` vs `0.043263`），而 `non_llm_random_run2` 在该算例上反而优于两条 Codex 轨迹（`0.042407`）。
3. **成本与均值可靠性权衡**：LLM 外层探索平均耗时是非 LLM 基因搜索的 **`15.6×`**（成对区间 `11.2×–22.7×`，且消耗 `145k–199k` tokens）。按家族 2 条轨迹均值衡量，当前小样本实验**不能宣称 LLM 在留出集平均泛化性能上优于非 LLM 方法**。

---

## 3. 力学机理分析

跨 Phase 1–9 的演进清晰展示了**问题物理建模精度与先验适用边界如何决定自主算法发现的成败**：

- **网格分辨率决定优化目标是否真实**：1.0 mm 粗网格 P1 单元的剪切锁死与对角连接伪影会诱导 Agent 过拟合网格误差；升级到 0.5 mm 后，应变能梯度反馈开始与细网格真实柔度对齐，并与独立 `scikit-fem` P1 保持机器精度一致（`<= 4.45 × 10⁻¹²`）。
- **受载方向与边界条件信息决定结构拓扑的正确分化**：在单向弯曲（`load_axes = [1]`）下，最优截面将材料集中于上下极端翼缘与剪力腹板（工字梁）；在双向弯曲（`load_axes = [1, 2]`）下，最优截面需同时最大化 $I_y$ 与 $I_z$（空心薄壁箱型梁）；在简支桥（`simply_supported`）下，跨中弯矩主导而非根部固支弯矩，因此悬臂梁先验会显著失效。
- **初始化提升样本效率，反馈优化决定复杂域上限**：规则域上正确的解析几何先验即可在 Call 1 解决 ~98% 的刚度差距；但在开孔、拐角或非典型载荷域上，必须依赖精确的应变能反馈迭代（如 BESO）并避免步长衰减过快导致的重复提案停滞。

---

## 4. 局限性与安全边界声明

本报告仅针对**小尺寸线弹性体素结构域上的研究型基准**，不构成工业有限元分析或工程安全认证（详见 [limitations.md](limitations.md)）：

1. **物理模型简化**：仅考虑小变形静态各向同性线弹性柔度最小化，不含屈服、接触、屈曲、疲劳、动力学及制造工艺约束（最小壁厚、悬垂角、CAD 水密性等）；P95 应力仅为网格相关诊断量而非失效判据。
2. **几何规模与样本量边界**：尽管算例已覆盖悬臂梁、L 型支架、穿孔悬臂梁、简支桥与双耳安装支架，所有基准仍属于小规模粗体素网格（`< 500` 单元）；Phase 9 外层对照每族仅含 2 条轨迹，主要用于揭示峰值潜力、过拟合风险与成本权衡，而非大样本统计显著性证明。
3. **执行与安全隔离**：默认 `--sandbox process`（`python -I worker.py`）仅用于受信任本地实验，防止意外干扰；对不可信模型生成的 `design.py`，需显式启用 `--sandbox docker`（基于 [Dockerfile.sandbox](../Dockerfile.sandbox)，强制 `--network=none`、`--read-only`、`--cap-drop=ALL`、`no-new-privileges`、非 root 运行及 Docker 不可用时 fail-closed）。
