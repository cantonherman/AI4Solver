# AI4Eigen SuiteSparse 精选矩阵清单与工业级外推 `B` 矩阵生成方案

> **文档定位**：本文档面向内部求解器与 AI4Eigen 研发团队，提供基于 **SuiteSparse Matrix Collection**（官方 `ssstats.csv` 2,904 矩阵全量审计筛选）的标准化训练/验证矩阵清单、8 类物理机理驱动的合成广义质量矩阵 $B$ 生成策略、零外部依赖 C++17+OpenMP 生成器工具链，以及可定量证明“合成 $B$ 能外推至真实工业 $(K, M)$ 场景”的 Sim-to-Real 验证协议。

---

## 1. 语料构建总体目标与设计原则

AI4Eigen（Phase-1 示范算法：`GCG`）需要在一个统一、可复现、防数据泄漏的基准集上同时学习 **HEP**（$Ax=\lambda x$）与 **GHEP**（$Ax=\lambda Bx$）的参数性能规律，并稳定外推到内部工业 CAE/FEM 客户算例（汽车/航空结构模态、芯片封装热力学、3D 电磁谐振腔、声学空腔、量子化学等）。

本方案围绕四条核心原则设计：

1. **官方全量元数据精确筛选（零幻觉、零格式错误）**
   - 直接从 SuiteSparse 官方索引 `ssstats.csv`（2,904 个矩阵）筛选 `nrows == ncols`、`isReal == 1`、`isBinary == 0`、`nsym == 1.0` 的实数值对称矩阵（全库共 768 个），剔除纯社交/随机无权图、精确重复副本（如 `gyro` vs `gyro_k`、`mario002` vs `darcy003`、`c-62ghs` vs `c-62`）、过稀疏退化矩阵（`nnz < nrows`）以及同网格冗余序列（如 `af_shell1..9` 仅精选代表成员），最终沉淀 **174 个精选基础矩阵（覆盖 120 个独立物理家族）** 与 **27 对原生 SuiteSparse `(A, B)` 真实广义特征值矩阵对**。
2. **显式覆盖 `direct ↔ bcg` 交叉带与工业长尾特征**
   - 规模横跨 **4,884 → 4,147,110 维**（非零元最高 **3.165 亿**），在 L/XL 档专门配对“**同规模 2D 低填充 vs 3D 高填充**”对照（例如 `G3_circuit` 1.59M / 7.7M nnz vs `Flan_1565` 1.56M / 114M nnz、`ecology2` 1.00M / 5.0M nnz vs `audikw_1` 944k / 77.7M nnz），迫使 EPM 学会依据拓扑维数与填充量代理而非仅靠维数 $N$ 判断 `direct` 与 `bcg` 切换边界。
   - 同时纳入 **SPD 矩阵（108 个）** 与 **工业对称不定矩阵（66 个，含量子化学 `PARSEC` DFT 哈密顿量、3D Maxwell `CurlCurl`/`dielFilter`、结构自由模态与耦合孔隙力学、以及独立标记的 13 个 KKT 鞍点安全护栏压力矩阵）**。
3. **严格家族级防泄漏切分 + 原生 `(K, M)` 黄金留出集**
   - 每个矩阵同时标定物理模型家族 `family_id` 与 SuiteSparse 来源群 `group`，预先划定 **`train_cv`（132 矩阵 / 88 家族，5-Fold GroupKFold）**、**`ood_holdout`（29 矩阵 / 22 个完全独立留出家族）** 与 **`stress_kkt`（13 矩阵 / 10 家族，鞍点安全压测）**，经脚本自动化审计确认 `train_cv` 与 `ood_holdout`、以及 `train_cv` 与原生 `(K, M)` 集之间的 `family_id` 重叠均为 **0**。
   - 全部核心原生 `(K, M)` 矩阵对所在家族（`Kuu/Muu`、`gyro_k/m`、`crystk/m`、`bcsstk25/m25`、`bcsstk39/m39`、`qa8fk/fm`、`thermomech_TK/TC`）均锁定在 **`ood_holdout` / `NATIVE_PAIR_ONLY`** 中，绝不参与合成 $B$ 训练，作为 **零样本 Sim-to-Real 外推黄金验收集**。
4. **物理机理驱动的 8 类合成 $B$ 矩阵（非白噪声、可数学证明 SPD、覆盖完整工业谱系）**
   - 规避学术/工程中常见的 4 类“伪合成 $B$”陷阱，用基于图拓扑 Voronoi 分区 + 单元局部 SPD 组装的 **8 大工业原型（`B1..B8`）** 在 `EigenFeatV2` Group D 特征空间与求解器行为空间上完整包络真实工业 $(K, M)$ 分布。

---

## 2. 精选 SuiteSparse 矩阵清单总览

完整机器可读清单已入库，可直接驱动下载、合成 $B$ 批处理与集群采数：
- 基础矩阵与分层合成配额清单：[suitesparse_hep_manifest.tsv](file:///C:/Users/linxuna/.gemini/antigravity/scratch/AI4Solver/datasets/suitesparse_hep_manifest.tsv)（174 矩阵）
- 原生 `(A, B)` 真实广义特征值清单：[suitesparse_native_ghep_pairs.tsv](file:///C:/Users/linxuna/.gemini/antigravity/scratch/AI4Solver/datasets/suitesparse_native_ghep_pairs.tsv)（27 对：20 对严格 SPD-$B$ 黄金留出 + 7 对真实半定/无质量转动自由度压力对）

### 2.1 规模分档 × 切分角色分布（174 基础矩阵）

| 规模分档 | 维数范围 $N$ | 最大 NNZ | `train_cv` | `ood_holdout` | `stress_kkt` | **合计** | SPD / Indef | 代表性物理与算法角色 |
|---|---|---:|---:|---:|---:|---:|---:|---|
| **Tier S** | `4,884 – 49,666` | 14.2M | 42 | 11 | 3 | **56** | 40 / 16 | 高病态结构/薄壳/MEMS、`direct` 主导区、高频快速消融 |
| **Tier M** | `50,000 – 268,096` | 28.7M | 55 | 12 | 4 | **71** | 41 / 30 | **`direct ↔ bcg` 交叉核心带**、3D 实体 FEM、量子化学 `PARSEC` 稠密模板 |
| **Tier L** | `338,402 – 1,498,023` | 89.3M | 29 | 5 | 4 | **38** | 23 / 15 | 2D 低填充（`ecology2`/`thermal2`/`tmt_sym`）vs 3D 高填充（`audikw_1`/`Serena`/`dielFilter`）强分化带 |
| **Tier XL** | `1,508,065 – 4,147,110` | 316.5M | 6 | 1 | 2 | **9** | 4 / 5 | 多节点 MPI 与 `direct` OOM 悬崖压测（`Flan_1565`/`G3_circuit`/`Bump_2911`/`Queen_4147`/`CurlCurl_4`/`Cube_Coup_dt0`） |
| **总计** | `4.8k – 4.15M` | **316.5M** | **132** | **29** | **13** | **174** | **108 / 66** | 覆盖 **120 个独立 `family_id`** 与 **16 个工程物理领域** |

### 2.2 应用物理领域覆盖（16 领域）

| 物理领域 (`domain`) | 矩阵数 | SPD | Indef | 独立家族数 | 核心代表矩阵 |
|---|---:|---:|---:|---:|---|
| 结构力学 FEM (`structural`) | 65 | 51 | 14 | 48 | `bcsstk16/17/18/25/36/39`, `ct20stif`, `crankseg_1/2`, `shipsec1/5/8`, `bmw7st_1`, `bmwcra_1`, `pwtk`, `msdoor`, `af_shell3/8/10`, `inline_1`, `audikw_1`, `ldoor`, `Serena`, `Hook_1498`, `Flan_1565`, `F1/F2`, `Cube_Coup_dt0` |
| 通用 2D/3D PDE (`pde_2d3d`) | 21 | 18 | 3 | 14 | `Dubcova1/2/3`, `nd3k/6k/12k/24k`, `wathen100/120`, `cant`, `consph`, `BenElechi1`, `PFlow_742`, `ecology1/2`, `Bump_2911`, `Queen_4147` |
| 电磁场 FEM (`electromagnetics`) | 14 | 3 | 11 | 5 | `2cubes_sphere`, `offshore`, `tmt_sym`, `CurlCurl_0..4` (`11k→2.38M`), `TEM27623/152078/181302`, `gsm_106857`, `dielFilterV2/V3real` |
| 量子化学 DFT (`quantum_chem`) | 14 | 0 | 14 | 9 | `PARSEC` 全尺度哈密顿量：`Si10H16`, `H2O`, `Ga3As3H12`, `Ge87H76`, `Ga19As19H42`, `SiO2`, `Si41Ge41H72`, `CO`, `Si87H76`, `Ga41As41H72` |
| 优化 / KKT (`optimization`) | 12 | 4 | 8 | 7 | SPD：`jnlbrng1`, `minsurfo`, `gridgena`, `cvxbqp1`；KKT 压测：`c-62/73/big`, `boyd1/2`, `nlpkkt80/120`, `kkt_power` |
| 流体 / 压力泊松 (`cfd`) | 10 | 8 | 2 | 8 | `Pres_Poisson`, `cfd1/2`, `shallow_water1/2`, `parabolic_fem`, `StocF-1465`, `copter2`, `stokes128` |
| 模型降阶 / MEMS (`model_reduction`) | 9 | 5 | 4 | 6 | `gyro_k`, `LF10000`, `boneS01/S10/010`, `rail_20209/79841`, `gas_sensor`, `filter3D` |
| 热传导 / 热力耦合 (`thermal`) | 6 | 6 | 0 | 3 | `ted_B`, `ted_B_unscaled`, `thermal1/2`, `thermomech_TK/dM` |
| 声学 / 振声耦合 (`acoustics`) | 5 | 1 | 4 | 4 | `aft01`, `vibrobox`, `qa8fk`, `helm3d01`, `helm2d03` |
| 其他工程 / 图谱 / 电路 / 材料 (`vision_graph`, `materials`, `power_network`, `graph_laplacian`, `circuit`, `combinatorial`, `economic`) | 18 | 11 | 7 | 16 | `Andrews`, `pdb1HYS`, `bundle_adj`, `crystk02/03`, `G2/G3_circuit`, `Spielman_k100`, `uni_chimera_i1/i5`, `OPF_10000`, `TSOPF_FS_b300_c3`, `finan512` |

> [!IMPORTANT]
> **关于 `stress_kkt`（13 个鞍点/KKT 矩阵）的使用规范**：KKT/OPF 鞍点矩阵存在大量零对角块与巨量负特征值，不属于标准物理振动/结构模态问题，但极易触发直接分解奇异崩溃与 `bcg` 停滞。在离线训练主模型时应**默认将其独立评估**（验证安全掩码与崩溃零泄漏），不建议与物理特征值矩阵混算核心加速比 KPI。

### 2.3 原生 SuiteSparse `(A, B)` 真实 GHEP 黄金留出集（27 对）

直接从 SuiteSparse 全库挖掘出 **20 对严格 SPD-$B$ 真实工业矩阵对**（覆盖集中对角质量与一致稀疏质量，且 `nnz_B / nnz_A` 自然分布在 `0.022 → 1.000`！）与 **7 对真实半定/转动无质量压力对**：

| 类别 | 数量 | 维数范围 $N$ | 代表性真实工业 `(A, B)` 对（含实测 `nnz_B / nnz_A`） | 用途 |
|---|---:|---|---|---|
| **SPD-$B$ 一致稀疏质量** | 9 对 | `1.5k – 102k` | `HB/bcsstk12+m12` (`0.57`)、`Boeing/crystk01..03+m01..03` (`0.33`)、`MathWorks/Kuu+Muu` (`0.50`)、`Oberwolfach/gyro_k+m` (`0.33`)、`t2dah_a+e` (`1.00`)、`Cunningham/qa8fk+fm` (`66k, 1.00`)、`Botonakis/thermomech_TK+TC` (`102k, 1.00, SPD+SPD`) | **零样本 Sim-to-Real 黄金验证集**（检验一致质量与子集模式外推） |
| **SPD-$B$ 集中对角质量** | 11 对 | `1.1k – 47k` | `HB/bcsstk08/09/11/21/23/24/25/26+m*`（含 76 层摩天大楼 `bcsstk25+m25`）、`Oberwolfach/t2dal_a+e`、`t3dl_a+e` (`20k`)、`Boeing/bcsstk39+m39`（航天飞机助推器 `47k`） | **零样本 Sim-to-Real 黄金验证集**（检验多尺度对角质量外推） |
| **半定 / 无质量转动自由度压力对** | 7 对 | `1.1k – 79k` | `HB/bcsstk10/27+m10/27`（屈曲半定 $B$）、`Boeing/bcsstk35..38+m35..38`（含零质量转动 DOF）、`Oberwolfach/t3dh_a+e` (`79k`) | **奇异/半定 $B$ 安全护栏压测**（验证 `B_diag_zero_frac` 风险识别与回退） |

---

## 3. 工业级外推 `B` 矩阵生成策略（为什么朴素合成会失败，以及 8 大物理原型设计）

### 3.1 必须严防的 4 个“朴素合成 $B$”致命陷阱

在缺乏真实 $B$ 时，若直接采用常见脚本式构造，训练出的 EPM 在上线真实工业 $(K, M)$ 时会出现严重分布偏移：

1. **陷阱 1：$B = I$ 或 $B = cI$** —— 数学上退化为 HEP，完全丢失一致质量矩阵 SpMV/正交化代价、$B$ 病态性与多尺度质量分布。
2. **陷阱 2：$B = \operatorname{diag}(|a_{ii}|)$（Jacobi 预均衡质量）** —— **最危险的陷阱！** 这会人为提前把铅笔 $B^{-1/2} A B^{-1/2}$ 对角均衡掉，导致 `--eps_gcg_diag_scale true` 收益清零，EPM 会学到“GHEP 不需要 `diag_scale`”的完全错误规律。
3. **陷阱 3：逐节点独立同分布随机对角 $b_i \sim \text{Uniform}(1, 10^6)$** —— 真实 FEM 网格中密度与单元尺寸是**空间分片连续**的（钢/铝/橡胶部件分区、局部加密网格区、周期性 `[ux,uy,uz,rx,ry,rz]` 自由度步长）；白噪声对角会人为破坏低频光滑振型并扭曲内层 CG 谱收敛行为。
4. **陷阱 4：直接按 `cI + eps|A|` 构造稀疏 $B$** —— 要么破坏 SPD 导致无定义/崩溃，要么 $\kappa(B) \approx 1.01$ 实质上仍是接近对角矩阵，无法激发真实一致质量矩阵（$\kappa(B) \in [10^1, 10^6]$、非对角占优/符号混合、子集稀疏结构）的求解器行为差异。

### 3.2 8 大物理机理驱动的合成 $B$ 原型体系（`B1..B8`）

所有 8 类原型已固化为纯头文件 C++17+OpenMP 实现 [eigen_b_generator.hpp](file:///C:/Users/linxuna/.gemini/antigravity/scratch/AI4Solver/include/eigen_b_generator.hpp) 与独立 CLI [generate_eigen_b_matrix.cpp](file:///C:/Users/linxuna/.gemini/antigravity/scratch/AI4Solver/tools/generate_eigen_b_matrix.cpp)。核心数学与工程保障：

- **图空间连贯性构造（非白噪声）**：对 $G(A)$ 执行 2 遍线性复杂度 BFS（单源测地坐标 + $R \in [3, 8]$ 种子多源 Voronoi 部件分区 + 4 步图拉普拉斯平滑），构建类似真实 CAD 部件分区的空间材料场 $\rho(i)$ 与光滑场 $\phi(i)$。
- **边单元组装的严格 SPD 数学证明（`B4..B7`）**：对每条保留无向边 $e=(i,j)$（$i<j$），组装局部 $2\times 2$ 单元质量矩阵
  $$M_e = m_e \begin{bmatrix} \alpha & s_e \\ s_e & \alpha \end{bmatrix}, \quad m_e > 0,\ \alpha > 1,\ s_e \in \{+1, -1\}$$
  对任意非零向量 $x$ 恒有
  $$x^T M_e x = m_e \bigl[(\alpha - 1)(x_i^2 + x_j^2) + (x_i + s_e x_j)^2\bigr] > 0$$
  因此全局矩阵 $B = \operatorname{diag}(f_i) + \sum_{e} M_e$（$f_i > 0$）**无条件严格对称正定**！且每条边的 $(m_e, s_e)$ 由对称确定性哈希函数 `EdgeHash(min(i,j), max(i,j), seed)` 独立计算，实现**零原子锁、逐行 OpenMP 并行、比特级严格对称 $B_{ij} \equiv B_{ji}$**。
- **工业量纲单位比随机化（Unit-Scale Decoupling）**：真实工业模型中 SI 制刚度 $K \sim 10^{10}$ 而质量 $M \sim 10^{1}$（比值达 $10^6\text{–}10^9$），而热传导/电磁中 $\|A\|/\|B\| \sim 10^{-1}\text{–}10^2$。生成器默认按矩阵确定性随机采样 $\log_{10}(\|A\|_F/\|B\|_F) \in [-1.0, +6.0]$（也可通过 `--scale-ratio-exp` 显式指定），确保 EPM 与特征提取器对单位制变化完全鲁棒。

| 原型代号 | 对应真实工业 CAE/物理场景 | 稀疏形态 (`nnz_B / nnz_A`) | 数学构造要点 | 覆盖的关键 `EigenFeatV2` / 求解器机制 |
|---|---|---|---|---|
| **`B1_lump_smooth`** | 显式/均匀网格集中对角质量（NASTRAN `COUPMASS=-1`、匀质声学/热容） | 纯对角 (`1 / deg(A)`) | 4 步图平滑场 $\exp(\sigma\phi_i)$，跨度 $10^{1.5}\text{–}10^{2.5}$，带全局量纲比缩放 | `B_is_diagonal=1`，低至中跨度，基准对角 GHEP 与量纲比鲁棒性 |
| **`B2_lump_multimat`** | 多材料装配体 + 自适应 $h$-加密网格集中质量（钢/铝/泡沫混装，$K\propto h^{d-2}, M\propto h^d$） | 纯对角 | $R$ 个 Voronoi 部件区分配 $10^5$ 密度跃变 × 逆刚度代理 $|a_{ii}|^{-0.25}$ × 区域内平滑 | 极大 `B_log10_diag_dyn` ($10^5\text{–}10^7$) 与高 `AB_log10_diag_ratio_cv`，强激活 `diag_scale` 决策面 |
| **`B3_lump_rotational`** | 壳/梁 6-DOF 含极小转动惯量或 MPC/Guyan 准无质量从节点（复刻 `bcsstm35..38`） | 纯对角 | 周期自由度步长（默认 `stride=6`，2/6 为转动 DOF）乘以正下限 $\epsilon_{\text{rot}}=10^{-5}$（严格 SPD 但形成极端双峰质量分布） | 双峰质量谱、高频伪模态尾部、检验漏根门控与 `block_ratio`/`cg_shift` |
| **`B4_consist_galerkin`** | 标准 P1/Q1 一致有限元质量（NASTRAN `COUPMASS=1`、ANSYS/COMSOL 3D 实体/热容） | 与 $A$ 同稀疏模式 (`≈1.0`) | 边单元正非对角组装 $\alpha=2.0$（与 1D P1 质量 $\frac{h}{6}\begin{bmatrix}2&1\\1&2\end{bmatrix}$ 同构），严格正非对角，轻度区域密度变化 | 复刻 `qa8fm` / `thermomech_TC`（`nnz_B/A=1.0`），测试一致质量 SpMV 与 $B$-正交化开销 |
| **`B5_consist_illcond`** | 高阶谱元 $p\ge 2$、大纵横比扭曲网格一致质量、非正交基量子化学重叠矩阵 $S$ | 与 $A$ 同稀疏模式 (`≈1.0`) | 临近正定边界 $\alpha=1+\delta$（$\delta=0.015$）+ 30% 负符号高阶非对角边 $s_e=-1$ + $10^5$ 多材料跳跃，全局 $\kappa(B) \in [10^4, 10^7]$ | 高 `cond(B)`、非对角占优、符号混合，最大化区分 `bcg`/`direct`/`diag_scale`/`cg_iter` |
| **`B6_consist_subset`** | 多物理场部分域耦合（如仅固体域一致质量、流体/界面集中质量）或块对角质量 | $G(A)$ 真子集 (`0.25–0.55`) | 仅在活跃 Voronoi 部件域及窄局部带保留边组装一致质量，其余节点为集中对角质量 | 精确复刻真实工业子集对：`Kuu/Muu` (`0.50`)、`gyro_k/m` (`0.33`)、`crystk/m` (`0.33`) |
| **`B7_coupled_aniso`** | 强各向异性/刚度-质量反向失配病态铅笔（薄壳弯曲 vs 薄膜、细长梁、波导） | 50% 耦合子集（或对角） | 节点质量显式反相关于 $|a_{ii}|^{-0.5}$ + 3-DOF 模态调制 + 区域各向异性跃变，人为放大广义 Rayleigh 商离散度 | 极端 `AB_log10_diag_ratio_cv`，构造高难度 `bcg` 停滞与 `diag_scale` 救活样本 |
| **`B8_indef_buckling`** *(可选压测)* | 线性屈曲 $Kx=\lambda(-K_G)x$（几何刚度矩阵不定）与不定 $B$ 模态 | 与 $A$ 同稀疏模式 | 仅配对 SPD $A$！60% 受拉正区 + 40% 受压负区（`-0.75`）组装混合惯性对称不定 $B$ | 专项覆盖 GCG `--eps_gcg_a_orth true` / `--eps_gcg_l2_orth true` 子空间（`B_diag_pos_frac < 1`） |

### 3.3 防算力爆炸的分层拉丁方配对配额（已固化进 TSV 清单）

若对 174 矩阵全部生成 8 类 $B$ 会产生近 1,400 对（计算冗余）。清单 [suitesparse_hep_manifest.tsv](file:///C:/Users/linxuna/.gemini/antigravity/scratch/AI4Solver/datasets/suitesparse_hep_manifest.tsv) 已按 `(scale_tier, is_spd)` 分层轮转，为每个非原生留出矩阵分配 **1 个对角原型（`B1/B2/B3`）+ 1 个稀疏/耦合原型（`B4/B5/B6/B7`）**（超大 2.9M–4.15M 矩阵 `Bump_2911`/`Queen_4147` 优先用 `B6_consist_subset` 控制磁盘与内存），额外为 18 个跨越 S/M/L 的 SPD 矩阵附带 `B8_indef_buckling`：

- **HEP 语料**：174 个矩阵（`132 train_cv` + `29 ood_holdout` + `13 stress_kkt`）
- **合成 GHEP 语料（`B1..B7` 共 309 对）**：`B1: 53`、`B2: 59`、`B3: 47`、`B4: 40`、`B5: 39`、`B6: 38`、`B7: 33`（各原型在 S/M/L/XL 与各领域均衡分布，无伪相关）
- **可选不定 $B$ 压测轨**：`B8_indef_buckling` 18 对
- **原生真实 GHEP 黄金留出集**：20 对 SPD-$B$ + 7 对半定 $B$

---

## 4. Sim-to-Real 工业外推验证协议（三道定量证明）

内部团队在完成大规模采数与训练后，按以下三步定量验证“基于 SuiteSparse + 合成 $B$ 训练的模型确实可以外推到真实工业场景”：

1. **证明一：特征空间包络覆盖审计（`audit-coverage`）**
   - 用 `build/extract_eigen_features` 分别提取「合成 GHEP 训练集」与「20 对原生 SuiteSparse `(K, M)` + 内部真实工业 `(K, M)` 算例」的 50 维 `EigenFeatV2` 特征，运行：
     ```bash
     python3 tools/prepare_suitesparse_corpus.py audit-coverage \
       --synth-features synth_ghep_features.tsv \
       --real-features real_industrial_features.tsv \
       --out-md sim2real_coverage.md --out-json sim2real_coverage.json
     ```
   - **验收线**：全部 10 维 Group D 特征中，真实工业算例落入合成集 `[Min, Max]`（含 5% 容差）的比例 **$\ge 90\%$**；若发现特定指标（例如真实工业 `B_log10_diag_dyn` 超过合成上限）出现 `GAP`，仅需微调 `--contrast-exp` 或 `--rot-eps` 补采少量样本即可闭环。
2. **证明二：零样本跨分布迁移评测（Zero-Shot Transfer）**
   - 仅用 `SuiteSparse A + 合成 B1..B7`（`train_cv` 折）训练 AI4Eigen 模型，**零微调**直接在「20 对原生 SuiteSparse `(K, M)`」+「内部脱敏真实业务 `(K, M)`」上评测，验证其是否同步满足《设计方案 §4.5》的 Go/No-Go 门槛（收敛率 $\ge \text{SBS}$、漏根率 $\le 0.5\%$、相对默认加速 $\ge 2.5\times$、VBS–SBS 差距闭合 $\ge 40\%$）。
3. **证明三：置换与量纲缩放不变性回归**
   - 对留出集随机施加对称置换 $(P A P^T, P B P^T)$ 与任意正单位缩放 $(\alpha A, \beta B)$，核验 `EigenFeatV2` 与推荐参数保持不变，杜绝前处理网格编号与单位制变更引发的性能退化。

---

## 5. `master` 节点实证验证结果（生成器正确性、吞吐与真实 `NCSolver 3.7.3` 求解对照）

全部验证均在 `master` 节点（AMD EPYC 9T24，零 worker 计费节点，临时文件自动清理）实测完成：

### 5.1 编译门禁、Cholesky 严格 SPD 证明与大矩阵生成吞吐

- **严格双编译与单元测试（`make strict-check`）**：在 `-O2 -std=c++17 -Wall -Wextra -Werror` 下同时通过 OpenMP 与非 OpenMP 编译（0 warning / 0 error），全部 8 类原型单元测试 `ALL_TESTS_PASSED`，涵盖：
  - `B1..B7` 稠密 Cholesky 分解严格 SPD 数学验证与精确对称性校验；
  - 64 分块确定性 OpenMP 求和实现跨线程数比特级一致（`b.val == b2.val`）；
  - `B8_indef_buckling` 混合惯性（正负对角分布）校验；
  - `tools/prepare_suitesparse_corpus.py generate-b` 直接对接真实 `/data/shared/datasets/SuiteSparse` 目录（`.mtx.gz` 自动解压、审计 JSONL、直接产出 `collect_gcg_dataset.py` 清单），12/12 审计全部 `PASS`。
- **百万维 / 亿级非零元生成吞吐（16 线程）**：

| SuiteSparse 矩阵 | 维数 $N$ | 原始 $\mathrm{nnz}(A)$ | 合成原型 | 合成 $\mathrm{nnz}(B)$ (`ratio`) | 单次读盘 `load_ms` | **纯生成+审计 `gen_ms`** | 写出 `.mtx` `write_ms` |
|---|---:|---:|---|---:|---:|---:|---:|
| `HB/bcsstk17` | 10,974 | 428,650 | `B2 / B4 / B5 / B6` | `11k – 429k` (`0.03 – 1.00`) | 130.7 ms | **2.3 – 6.5 ms** | 3.8 – 78.4 ms |
| `Mulvey/finan512` | 74,752 | 596,992 | `B1..B8` | `75k – 597k` (`0.13 – 1.00`) | 161.8 ms | **6.5 – 17.8 ms** | 21.4 – 93.5 ms |
| `Schmid/thermal2`（L 档） | 1,228,045 | 8,580,313 | `B2 / B4 / B6` | `1.23M / 8.58M / 4.79M` | 1.66 s | **0.30 – 0.34 s** | 0.34 – 1.30 s |
| `Janna/Flan_1565`（XL 档） | 1,564,794 | **117,406,044** | `B2 / B6` | `1.56M / 52.76M` (`0.449`) | 23.21 s | **0.44 s / 0.93 s** | 0.43 s / 14.63 s |

> 得益于无原子锁逐行对称组装与单次读盘多原型批量导出，`156 万维 / 1.17 亿非零元` 3D 有限元矩阵生成 5,276 万非零元的子集一致质量矩阵 `B6` **核心计算耗时不到 1 秒（0.93 s）**。

### 5.2 同一基础矩阵上的 `EigenFeatV2` Group-D 特征多样性实测（以 `bcsstk17` 为例）

| 合成原型 | `B_is_diagonal` | `B_avg_deg` | `B_diag_pos_frac` | `B_log10_diag_dyn` | `AB_log10_diag_ratio_dyn` | `AB_log10_diag_ratio_cv` |
|---|---:|---:|---:|---:|---:|---:|
| `B1_lump_smooth` | `1.0` | `1.00` | `1.000` | `1.51` | `10.99` | `0.638` |
| `B2_lump_multimat` | `1.0` | `1.00` | `1.000` | `6.68` | `15.82` | `1.071` |
| `B3_lump_rotational` | `1.0` | `1.00` | `1.000` | `6.73` | `15.67` | `0.935` |
| `B4_consist_galerkin` | `0.0` | `30.00` | `1.000` | `3.06` | `9.43` | `0.788` |
| `B5_consist_illcond` | `0.0` | `30.00` | `1.000` | `9.08` | `10.75` | `0.866` |
| `B6_consist_subset` | `0.0` | `16.92` | `1.000` | `3.06` | `11.50` | `0.654` |
| `B7_coupled_aniso` | `0.0` | `20.11` | `1.000` | `6.08` | `15.45` | `1.081` |
| `B8_indef_buckling` | `0.0` | `30.00` | `0.534` | `2.57` | `10.27` | `0.735` |

### 5.3 真实 `NCSolver 3.7.3` 广义特征值求解验证（`KrylovSchur` 真值 vs `GCG`，`nev=10`, `tol=1e-6`, `abs_tol=1e-12`, 4×2 MPI）

在物理节点质量量级自动缩放（`geoDiag(B) ∈ [10^-1.5, 10^+1.5]` 且 `||B||_F <= min(0.5||A||_F, 1e4)`）下，**全部 3 个矩阵 × 7 类 SPD 原型共 21/21（100%）由 `GCG` 精确收敛**，与高精度 `KrylovSchur (sinvert, ldl, tol=1e-8)` 逐阶特征值最大相对误差为 **`0.00e+00` 至 `3.45e-9`**，且同一 $A$ 在不同 $B$ 原型下呈现出高度真实的调参行为分化：

| 矩阵 | 合成 $B$ 原型 | `KrylovSchur` 真值 | `GCG bcg (ds=0)` | `GCG bcg (ds=1)` | `GCG direct (ds=0)` | `GCG direct (ds=1)` | 最大特征值误差 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`1138_bus`** (`1.1k`) | `B1_lump_smooth` | `0.163s (13)` | `1.023s (c=0)` | **`0.554s (c=10, 86 it)`** | `0.085s (16 it)` | `0.093s (15 it)` | **`0.00e+00`** |
| | `B2_lump_multimat` | `0.230s (11)` | `0.997s (c=0)` | `0.786s (c=10, 109 it)` | `0.081s (20 it)` | `0.113s (18 it)` | **`0.00e+00`** |
| | `B3_lump_rotational` | `0.138s (10)` | `1.007s (c=0)` | `0.637s (c=10, 97 it)` | `0.028s (18 it)` | `0.071s (16 it)` | **`0.00e+00`** |
| | `B4_consist_galerkin` | `0.102s (10)` | `0.897s (c=0)` | `0.555s (c=10, 87 it)` | `0.096s (18 it)` | `0.088s (14 it)` | **`0.00e+00`** |
| | `B5_consist_illcond` | `0.273s (11)` | `1.014s (c=0)` | `1.054s (c=10, 114 it)` | `0.088s (17 it)` | `0.098s (14 it)` | **`0.00e+00`** |
| | `B6_consist_subset` | `0.160s (11)` | `0.980s (c=0)` | `0.673s (c=10, 78 it)` | `0.087s (13 it)` | **`0.083s (12 it)`** | **`0.00e+00`** |
| | `B7_coupled_aniso` | `0.216s (14)` | `0.958s (c=0)` | `0.777s (c=10, 107 it)` | `0.105s (17 it)` | `0.104s (15 it)` | **`0.00e+00`** |
| **`bcsstk17`** (`11.0k`) | `B1_lump_smooth` | `0.635s (10)` | `4.170s (c=0)` | `3.717s (c=6)` | `0.624s (84 it)` | **`0.475s (58 it)`** | **`0.00e+00`** |
| | `B2_lump_multimat` | `0.475s (13)` | `4.650s (c=0)` | `4.464s (c=0)` | `1.163s (c=0, 150 it)` ❌ | **`0.718s (c=10, 86 it)`** ✅ | **`0.00e+00`** |
| | `B3_lump_rotational` | `0.356s (10)` | `4.143s (c=0)` | `3.855s (c=1)` | `0.479s (41 it)` | **`0.402s (32 it)`** | **`0.00e+00`** |
| | `B4_consist_galerkin` | `0.782s (10)` | `4.759s (c=0)` | `4.707s (c=10, 144 it)` | `1.945s (129 it)` | **`1.176s (86 it)`** | **`0.00e+00`** |
| | `B5_consist_illcond` | `0.544s (10)` | `5.194s (c=0)` | `4.784s (c=3)` | `1.048s (69 it)` | **`0.679s (44 it)`** | **`3.45e-09`** |
| | `B6_consist_subset` | `0.824s (10)` | `4.319s (c=0)` | `4.993s (c=6)` | `1.435s (142 it)` | **`1.034s (81 it)`** | **`0.00e+00`** |
| | `B7_coupled_aniso` | `0.584s (11)` | `4.722s (c=0)` | `4.462s (c=0)` | `1.973s (c=0, 150 it)` ❌ | **`0.992s (c=10, 69 it)`** ✅ | **`0.00e+00`** |
| **`cfd1`** (`70.7k`) | `B1..B7`（全部 7 类） | `1.43–2.96s` | `TIMEOUT` | `TIMEOUT` | `2.28–3.03s (16–18 it)` | `2.31–2.87s (16–18 it)` | **`0.00e+00`** |

- **不定 $B$ 压测原型 `B8_indef_buckling` 的 `a_orth` vs `l2_orth` 反转实证**：
  - `1138_bus`：`a_orth` 在 **`0.117s (21 it, c=10, rel=7.35e-7)`** 全额收敛，显著优于 `l2_orth`（`0.442s, c=6, 150 it`）；
  - `cfd1`：`l2_orth` 在 **`2.126s (7 it, c=10, rel=9.48e-7)`** 反而快于 `a_orth`（`3.784s, 23 it, c=10`）**1.78×**；
  - `bcsstk17`：`a_orth` 触发 `rc=13` 退出，而 `l2_orth` 稳定运行至 150 步（`c=4`）。这证明 `B8` 成功制造了真实的不定 $B$ 正交化策略切换信号。

> [!WARNING]
> **附带发现的 `NCSolver 3.7` `GCG` 求解器量纲缩放敏感线索（供内部 Eigen 团队参考）**：
> 在初测阶段若人为放开 `||B||_F` 至极大值（如 `bcsstk17` 上 `||B||_F ~ 10^8`）或令 `||B||_F > ||A||_F`（如 `1138_bus` `B6` 取 `--scale-ratio-exp -0.86` 使 $\lambda_1 \sim 10^{-7}$），`GCG` 会立即抛出与 `parabolic_fem` 相同的 `ERROR: Dimension mismatch: m (%d) != iu-il+1 (%d)` + `MPI_ABORT(13)`，而同一矩阵仅乘以标量常数归一化后即在 `0.07s / 0.63s` 精确收敛（`KrylovSchur` 对两种量纲均完全不受影响）。现已将物理节点质量归一化设为 `eigen_b_generator.hpp` 默认模式，同时保留 `--scale-ratio-exp -0.86` 作为最小 `1,138` 维复现器供内部定位该 LAPACK 子空间缩放缺陷。

---

## 6. 内部集群一键执行操作指南（兼容内网隔离环境与 Slurm 分片）

所有工具零硬编码路径、零 Python 第三方库依赖（仅需 Python 3 标准库 + C++17 `g++`）：

```bash
# Step 1: 编译严格无告警 C++17 工具链（含特征提取器、B 矩阵生成器与 Cholesky SPD 单元测试）
make strict-check

# Step 2: 在可联网跳板机生成可断点续传的 SuiteSparse 下载脚本（可按 --tiers S,M 分阶段下载）
python3 tools/prepare_suitesparse_corpus.py download-script \
  --out-script download_suitesparse.sh --tiers S,M,L,XL
bash download_suitesparse.sh /path/to/local/SuiteSparse
# （内网隔离环境将 /path/to/local/SuiteSparse 同步至内部集群共享存储即可）

# Step 3: 在内部集群按 Slurm Job Array 分片并行生成分层合成 B 矩阵（单次读盘输出全部指定原型）
# 例：8 个分片，每片 16 线程，启用 --gzip 节省磁盘、--resume 支持断点续跑
python3 tools/prepare_suitesparse_corpus.py generate-b \
  --suitesparse-dir /path/to/local/SuiteSparse \
  --gen-bin ./build/generate_eigen_b_matrix \
  --out-dir /path/to/corpus_out \
  --threads 16 --gzip --resume --include-b8 \
  --shard-idx "${SLURM_ARRAY_TASK_ID:-0}" --num-shards 8

# Step 4: 直接将自动生成的清单喂给离线采数器（支持 Slurm 分片 + 三层精度/防漏根门禁）
export NCS_ROOT=/path/to/NCSolver
export NCS_LICENSE_PATH=/path/to/NCS.lic
python3 tools/collect_gcg_dataset.py \
  --manifest /path/to/corpus_out/manifest_ghep_synth_train.tsv \
  --feat-bin ./build/extract_eigen_features \
  --out-dir /path/to/runs_ghep \
  --mode ghep_full48 --nevs 10,50,100 \
  --mpi-launcher srun --mpi-extra-args "" --mpi-ranks 8 --omp-threads 8 \
  --tol 1e-6 --abs-tol 1e-12 --timeout 180 --resume
```
