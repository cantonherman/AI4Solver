# AI4Eigen 技术方案、小规模实证验证与内部大规模实验计划

> **目标**：基于现有 `NCS::AI4SOLVER`（EPM + XGBoost 回归）框架，选取特征值求解器（`NCSEigenSolver`）中最具代表性且调参收益最大的算法，设计可直接由内部团队源码集成的 **AI4Eigen** 参数推荐模块，系统吸收前期 KSP-PC / AMG 评测暴露的工程与算法教训，并给出在内部多节点集群可落地的完整实验与验收计划。

---

## 0. 执行摘要（Executive Summary）

1. **示范算法选型：`GCG`（Generalized Conjugate Gradient，`--eps_type gcg`）**
   - **为何选 GCG**：
     - **工程高频场景**：计算大规模对称/广义对称矩阵（结构模态 FEM $Kx=\lambda Mx$、量子化学、电磁/热扩散 PDE）最小 $k$ 阶特征对（`SM`）是工业 CAE/HPC 最核心的大规模特征值需求；当问题规模达到数十万至千万自由度或跨节点分布式求解时，直接谱变换（`krylovschur + sinvert`）受限于稀疏分解的 $O(N^{4/3})$ 内存与通信瓶颈，`GCG` 是 NCSolver 面向大规模分布式对称问题的主力求解器。
     - **调参收益远超其他算法**：在 `master`（AMD EPYC 9T24）8 矩阵横向摸底（`SM, nev=50`）与 12 矩阵 HEP + 8 矩阵 GHEP + 4 矩阵 500k–1.23M 规模验证中：
       - **`GCG`**：默认配置在 `HEP_20` 仅收敛 **4/12（33.3%）**、在 `GHEP_20` 仅收敛 **3/8（37.5%）**；调优后分别跃升至 **9/12（75.0%）** 和 **8/8（100%）**，PAR-2 加速 **2.41×**（HEP）至 **29.1×**（GHEP），在默认本就能收敛的矩阵上也稳定获得 **1.54×–4.10×** 加速（`1138_bus` 达 **27.25×**）；在 `af_shell8`（505k）、`ecology2`（1.0M）、`thermal2`（1.23M）上默认 `bcg` 全部超时（>30s），调优后仅 **3.60s–8.71s** 全部精确收敛。同时 `direct` 在 `parabolic_fem`（526k）和 `rail_20209` 崩溃（`rc=13` / LAPACK 错误），说明**静态默认（`bcg`）和静态直接法（`direct`）均不可通用，必须依赖实例感知的 EPM 推荐**。
       - **`KrylovSchur`（Phase-2 联动目标）**：虽是最通用默认算法，但当前暴露可调参数（`--eps_st_pc_type`、`--eps_ncv`、`--eps_vs_orthog_type`、`--eps_deflation`）收益仅 **1.04×–1.43×**（`SM + sinvert`）和 **1.00×–1.21×**（`LM + shift`），因为 `sinvert` 耗时 60%–80% 在内部稀疏直接分解且目前未透传 `--ordering`/`--sn_relax`。Phase-2 只需在内部直接复用现有 `DirectRecommender` 即可获得主要收益。
       - **`AMLS` / `AMLS_PC`（Phase-3 专用）**：属降阶近似模态法，`nev=50` 时残差为 $3.5\times 10^{-3}\sim 5.6\times 10^5$ 且比 `KrylovSchur` 慢 **3×–6×**，仅适合超大 `nev`（500–2000+）且允许工程近似精度的结构模态，属多目标精度-速度权衡问题，不适合作为单目标 EPM 首发示范。
2. **小规模实证发现的 3 个 P0 级正确性陷阱（已由内部源码 Issue #1 第一轮核实确认）**
   - **P0-1（求解器 Bug，内部已确认未修复并将提单）**：`--eps_gcg_diag_scale true` 在 HEP（无 B 矩阵）下静默输出错误特征值！在 `Dubcova1` 偏差 **38.8%**、在 `1138_bus` 偏差 **16.3×**，但求解器仍返回 `status=0, conv=nev, max_rel=7.3e-5`；而在 **GHEP**（显式传入 B）下经验证精确至 **9 位有效数字**。内部源码（`Gcg.h::DiagScaleAndGetPreconditionerBTF`）已定位精确根因：**HEP 路径实际构造了隐式 $B'$ 矩阵，但对角误取了 $D$ 而非 $D^2$**，实际求解 $(DAD)y=\lambda(Dy)$（同时存在未使用预条件子及两处堆内存泄漏）；且开启缩放时自报残差 `res_` 处于缩放空间，必须在原始 $(A,B)$ 空间复核。
   - **P0-2（特征值特有伪收敛，内部已确认 GCG 无内置检测）**：谱跳跃/漏根（Spectral Skipping / Missed Modes）！在 `bcsstk17` 上配置 `H11_dir_b100_m4` 仅用 **0.156s** 即返回 `status=0, conv=20, max_rel=6.86e-7`，但与 `KrylovSchur` 基准比对发现**漏掉了 20 个最小特征值中的 5 个**（最大特征值相对误差 99.96%）。仅靠残差门禁无法拦截，离线打标必须加入**谱完整性核验（Missed-Modes Gate）**（内部认可三层门禁及 $N>5\times 10^5$ 包络谱判据）。
   - **P0-3（参数语义陷阱，内部已确认）**：① 默认 `--eps_abs_tol` 等于 `--eps_tol`（1e-6）且采用“绝对 OR 相对”判据，属刻意设计，离线采数统一收紧为 `--eps_tol 1e-6 --eps_abs_tol 1e-12`；② `--eps_gcg_shift_mat` 不会自动反偏移还原特征值，属于改变原问题定义的参数，**严禁纳入 AI 自动调参空间**。
   - **补充证据（`compw_method=direct` 失败机制）**：内部确认 `direct` 固定走 supernodal Bunch-Kaufman $2\times 2$ LDL（支持非奇异不定矩阵，奇异/半定或 OOM 时 `SetUp` 直接 `throw std::runtime_error` 终止进程，无 `bcg` 回退）；已按要求复现并归档 `parabolic_fem` 与 `rail_20209` 原始失败日志（见 `docs/evidence/`），发现 `parabolic_fem` 实为 LAPACK 特征值范围错误 `m != iu-il+1` 而非 OOM。
3. **框架对齐与开销结论**
   - `NCS::AI4SOLVER` 现有的 **`DirectRecommender` + `ModelPredictorXGB` + `FeatureExtractorAmg`（325 维，见 [feature.txt](file:///c:/Users/linxuna/Desktop/feature.txt)）** 架构**已原生支持 40–64 候选 × 混合数值/类别动作特征的批处理 XGBoost 回归**。AI4Eigen 可做到 **90%+ 复用**、**零改动 `ModelPredictorXGB` 核心推理代码**、**零破坏现有 ABI**。
   - 实测当前 `NCSAIHelper` + `FeatureExtractorAmg` 推理总开销在 `1k–150k` 矩阵上仅 **0.038s–0.108s**，在 `500k–1.23M` 矩阵（`af_shell8` / `ecology2` / `thermal2`）上仅 **0.202s–0.409s**，仅占大矩阵特征值求解时间的 **4.7%–10.6%**（比迭代线性求解器摊销优势大得多）。
4. **小规模实验局限与内部实验核心目标**
   - 在单机 247 GiB 内存、`1k–150k` 矩阵的 LOMO-EPM 概念验证中，EPM 相对默认配置已取得 **2.40×**（HEP）和 **25.33×**（GHEP）的端到端 PAR-2 加速（含实测 AI 开销），闭合了 **99.5%–99.8%** 的 Default→VBS 差距；但该尺度下静态 `SBS`（`compw_method=direct`）几乎垄断全部算例（`SBS ≈ VBS`）。因此，**内部多节点集群大规模实验的核心使命**是覆盖 `10k → 10M+` 3D 网格与多节点 MPI，完整刻画 **`direct ↔ bcg` 交叉边界**、内存 OOM 约束及子空间块参数收益，使 AI4Eigen 相对强 `SBS` 也形成显著净收益。

---

## 1. 现有 `NCS::AI4SOLVER` 内部架构映射（基于 `libNCSolver.so.3.7.3` 符号/资源反推）

通过分析 `libNCSolver.so.3.7.3` 的导出符号（`.dynsym`）、反汇编调用链、内置 JSON 资源与 `include/NCSAIHelper*.h`、`interface-ai-ncs-direct`，重构出当前 AI4SOLVER 的完整模块布局如下。

### 1.1 类层级与控制流

```mermaid
flowchart TD
    User["用户 / 宿主求解器<br/>(NCSIterativeSolver / interface-ai-ncs-direct / 未来 NCSEigenSolver)"]
    Factory["CreateAIHelper&lt;Scalar&gt;(HelperType)<br/>0=KSP_PC, 1=DIRECT, 2=EIGEN(新增)"]
    BaseH["NCSAIHelper&lt;Scalar&gt; (PIMPL Impl)<br/>Init / SetOption / SetFromOptions / RunForRec<br/>GetCandidate / GetBestOptions / SearchHistory / SaveHistory"]
    KspIf["KspPcRecInterface&lt;Scalar&gt;"]
    DirIf["DirectRecInterface&lt;Scalar&gt;"]
    EigIf["EigenRecInterface&lt;Scalar&gt; (新增)"]
    BaseR["Recommender&lt;Scalar&gt;<br/>Init / SetFromOptions / SelectBestClass / GenerateFeatureCSV"]
    KspR["KspPcRecommender&lt;Scalar&gt;"]
    DirR["DirectRecommender&lt;Scalar&gt;"]
    EigR["EigenRecommender&lt;Scalar&gt; (新增)"]
    Res["ResourcesSelector<br/>modelselector_config.json -> GetJson / GetBuffer"]
    FE["FeatureExtractorAmg&lt;double,int,double&gt;<br/>325 维矩阵特征 (feature.txt)"]
    BFE["EigenContext & B-Matrix Extractor (新增)<br/>14维B特征 + 10维任务/硬件特征"]
    XGB["ModelPredictorXGB (零改动复用)<br/>BuildRowFromVec / EncodeCatOrMinus1 / PredictRegression / Predict2D"]

    User --> Factory
    Factory --> BaseH
    BaseH --> KspIf & DirIf & EigIf
    KspIf --> KspR
    DirIf --> DirR
    EigIf --> EigR
    KspR & DirR & EigR --> BaseR
    BaseR --> Res
    KspR & DirR --> FE
    EigR --> FE & BFE
    FE & BFE --> XGB
```

### 1.2 已确认的内部关键机制与资源契约

| 组件 / 资源 | 反推确认的精确实现细节（来自 `libNCSolver.so.3.7.3`） | 对 AI4Eigen 集成的直接启示 |
|---|---|---|
| **资源根目录** | `src/ncs/ai4solver/resources/`，统一由 `modelselector_config.json` 索引 38 个逻辑 key（`modelcontroller_*` + `gbdt_*` + `gbdt_*_config`） | AI4Eigen 按同命名规范追加 `modelcontroller_eigen_gcg_{hep,ghep}_config` 与 `gbdt_eigen_gcg_{hep,ghep}{,_config}` 即可接入 `ResourcesSelector` |
| **`DirectRecommender` 参考范式** | 加载 `xgb_regr_{spd,sym,asym}_direct.model` + `_config.json` + `modelcontroller_direct_{spd,sym,asym}_config.json`；候选规模 **40–64 类**，特征维度 **331–333**（6–8 维动作参数 + 325 维矩阵特征） | **`DirectRecommender` 是 AI4Eigen 最接近的母版**（同为多参数联合调优的 EPM 回归），比仅剩 7 个 `candidate_ids` 的旧 AMG 模型现代得多 |
| **`ModelPredictorXGB` 推理流程** | `PredictRegression(feat_vec)` 遍历 `model.class_maps.candidate_ids`，对每个候选调用 `BuildRowFromVec(cand_id, feat_vec, row)`（类别字段经 `cat_encodings` + `EncodeCatOrMinus1` 编码，数值字段直填，其余按 `featureList` 从 `feat_vec` 拷贝），拼成 `[N_cand, N_feat]` 矩阵后一次 `Predict2D` 批量推理并选最小预测时间 | **无需修改 XGBoost 推理引擎！** 只要在 `featureList` 中于 325 维矩阵特征之后追加任务特征（`log10_nev`, `is_ghep` 等）和 B 矩阵特征，由 `EigenRecommender::Run` 填好一并传入 `feat_vec` 即可无缝工作 |
| **AMG 7 预设受限的根因确认** | 反推发现 `xgb_regr_{sym,asym}_amg_config.json` 中 `class_maps` 实际存有 **193 组配置（0..192）**，但 `candidate_ids` 被硬裁剪为仅 `[1,27,44,53,103,142,190]` 7 组 | AI4Eigen 切忌把 `candidate_ids` 过窄裁剪，应在 32–64 组高覆盖候选空间上进行推理（64 候选批量 `Predict2D` 实测仅毫秒级） |
| **SafeABI / C 封装层** | `NCSAIHelperSafeABI.hpp` 暴露 `AIHelper_new`, `AIHelperInit`, `AIHelperSetOption`, `AIHelperSetFromOptions`, `AIHelperRunForIterative_*`, `LinearSolverSetAIHelper`；`NCSEigenSolver` 已有 `EigenSolver_*` 全套 C 接口但暂无 `EigenSolverSetAIHelper` | 增量新增 `HelperType::EIGEN_RECOMMENDER = 2`、`EigenSolverSetAIHelper`、`AIHelperRunForEigen_double`，严格向后兼容 |
| **325 维特征构成** | 与用户提供的 [feature.txt](file:///c:/Users/linxuna/Desktop/feature.txt) 完全一致：基本规模/非零元(14)、对称性及主/±1/±2对角 Bray-Curtis 距离(10)、对角线统计与占优(10)、归一化带宽(6)、范数(5)、0值阈值(20)、主/±1对角前50阶 DCT 谱系数(150)、值/非零元直方图及分位数(110) | **DCT 谱特征(150) + 对角动态范围/CV/占优(10) + 归一化带宽/行非零元方差(14)** 对特征值谱聚类、条件数及 `direct` 填充量具有极强物理指示性，应全量复用 |

### 1.3 需由内部源码最终核对的少数细节（反编译边界声明）

以下 5 项在 stripped `.so` 中无法 100% 确认，建议集成前核对内部源码（均不阻塞当前架构设计与实验计划）：

1. **`NCSAIHelper<Scalar>::Impl` 私有成员与虚表钩子**：已确认 `NCSAIHelper` 通过 `CreateRecommender(MatType)` 与 `ResolveOptionPrefix(MatType, std::string&)` 派生 `KspPcRecInterface` 和 `DirectRecInterface`，但需确认基类是否已有扩展钩子（如 `RunForRec` 能否重载接收 `B` 矩阵与 `Options`，或推荐在 `EigenRecInterface` 新增 `RunForEigenRec` 并让基类 `RunForRec` 走单矩阵 HEP 快捷路径）。
2. **`NCSIterativeSolver::Solve` 合并 AI 选项的内部代码位置**：前期评测已实证 `solver.SetOption("--ksp_type", ...)` 会覆盖 AI 推荐，但合并逻辑内联在 `Solve()` 中（size 13.9 KB）；集成 `NCSEigenSolver::SetAIHelper` 时需按 §3.3 的三层优先级重新实现，切勿直接复制旧合并代码。
3. **CMake 内嵌资源生成脚本**：已确认 `ResourcesSelector` 通过内置 buffer 读取 `src/ncs/ai4solver/resources/*`，集成时需将新增的 `.model` 与 `.json` 登记到对应的 CMake/embed 生成列表。
4. **`NCSEigenSolverImpl::Solve` 的分布式 CSR 持有路径**：已确认 `--eps_master_input_only 1` 模式下 rank 0 持有完整全局 CSR（见 `UpdateScaledPointersMaster`），但纯分布式输入（各 rank 仅传本地行块 `SpDodMatrixMpi`）下，需确认是否已有现成的轻量化汇总接口，或采用 §3.4 的分级特征方案。
5. **最新内部开发分支是否已修复 `--eps_gcg_diag_scale true` 的 HEP 缩放缺陷**：本报告基于 3.7.3 发布版实测；若内部主干尚未修复，必须同时提单修复并在 AI4Eigen 中保留合法性掩码。

---

## 2. 示范算法选型与小规模实证验证（`master` 节点）

全部小规模实验均在 `master`（1-socket 32 核 AMD EPYC 9T24，247 GiB RAM，未启动任何计费 worker 节点）串行独占执行，测试矩阵来自 `/data/shared/datasets/{SuiteSparse,AMG-PPO}` 与 `/data/lx/eda_bench`，求解器为 `NCSolver 3.7.3`。

### 2.1 六大特征值算法综合评估矩阵

| 算法 (`--eps_type`) | 支持场景与并行模式 | 暴露可调参数数量 | 实测调参收益（8 矩阵 `SM, nev=50`） | 选型结论 |
|---|---|---|---|---|
| **`gcg`** | 对称/广义对称 (`HEP/GHEP`)，MPI 分布式主力 | **10+ 强耦合参数**（`compw_method`, `diag_scale`, `block_size`, `nev_init`, `nev_max`, `cg_iter`, `cg_shift`, `l2_orth`, `a_orth`） | **极高**：收敛率 **12.5% → 87.5%**，收敛算例最高 **4.14×**（`nev=20` 达 **27.25×**），7 矩阵出现 5 种不同最优配置 | **首选（Phase-1 AI4Eigen 示范）** |
| **`krylovschur`** | 全问题类型 (`HEP/GHEP/NHEP/GNHEP`)，共享内存 + MPI，默认求解器 | **4 暴露参数**（`st_pc_type`, `ncv`, `vs_orthog_type`, `deflation`）；实证内部直接求解器参数 `--ordering`/`--sn_relax` **未透传** | **偏低**：`SM+sinvert` **1.04×–1.43×**；`LM+shift` **1.00×–1.21×**（`cholesky` 在非 SPD 矩阵 `rail_20209` 崩溃） | **Phase-2 联动**：内部直接复用 `DirectRecommender` + 轻量 `st_pc_type/ncv` 选择 |
| **`amls` / `amls_pc`** | 仅共享内存，`HEP/GHEP` 大 `nev` 结构模态近似 | **7 暴露 + 11 隐藏参数**（子域/界面保留因子、凝聚阈值、SI 精化步数等） | **精度-速度多目标**：`nev=50` 相对残差高达 $3.5\times 10^{-3}\sim 5.6\times 10^5$ 且比 `krylovschur` 慢 **3×–6×** | **Phase-3 专用**：不适合单目标时间 EPM 示范 |
| **`lobpcg`** | 仅 MPI 分布式（文档注明为 GCG 早期版本） | 5 参数（GCG 子集） | 被 GCG 覆盖 | 不单独建示范 |
| **`spectrumslice`** | 区间特征值 `[left, right]`，需精确惯性数 | 4 参数（`backtrack_coef`, `step_coef`, `inner_product`, `st_pc_type`） | 依赖 `st_pc_type` 惯性分解（实测在 `bcsstk16` 触发 `Supernodal unknown inertia` 报错） | 场景偏窄 |
| **`contourintegral` / `arnoldi`** | 围道积分区域特征值 / 传统重启 Arnoldi | 4 参数 / 2 参数 | 非主流通用场景 | 优先级低 |

### 2.2 实验一：三大候选算法横向摸底数据（8 个对称矩阵，`SM, nev=50`, 8 核）

| 矩阵（维数 / 领域） | `KrylovSchur` 默认(`lu`) vs 最优（加速比） | `AMLS_PC` 默认时间（最大相对残差） | `GCG` 默认 (`bcg`) | `GCG` 调优最优（`max_it=100`） |
|---|---:|---:|---|---|
| `bcsstk16` (4.9k, 结构) | 0.142s → 0.136s (`1.04×`) ⚠️默认`cgs`残差 `5.0` | 0.272s (`1.8e+0`) | 1.179s (`c=0/50`) | `bcg+dscale+blk25` 0.370s (`c=50`) ⚠️见§2.3 |
| `s1rmq4m1` (5.5k, 壳体) | 0.151s → 0.114s (`1.33×`) | 0.609s (`1.7e+0`) | 1.218s (`c=0/50`) | `direct+dscale` 0.261s (`c=50`) |
| `bcsstk17` (11.0k, 结构) | 0.335s → 0.270s (`1.24×`) | 0.625s (`3.5e-3`) | 2.026s (`c=0/50`) | `c=4/50`（条件数极高需高 `max_it`） |
| `Pres_Poisson` (14.8k, CFD) | 0.408s → 0.285s (`1.43×`) | 0.720s (`9.3e-2`) | 2.769s (`c=1/50`) | `direct+blk25` 0.657s (`c=50`) |
| `rail_20209` (20.2k, 降阶/负定) | 0.336s → 0.314s (`1.07×`) ⚠️`chol`崩溃 | FAIL (`status=5`) | CRASH (LAPACK) | `bcg+dscale+sh1` 3.203s (`c=50`) ⚠️`direct`崩 |
| `Dubcova2` (65.0k, PDE) | 1.502s → 1.330s (`1.13×`) | 10.347s (`3.1e-2`) | **10.279s (`c=50`)** | `direct+dscale` **2.485s (`4.14×`)** |
| `ct20stif` (52.3k, 结构) | 1.741s → 1.294s (`1.35×`) | 7.132s (`2.0e-2`) | 10.374s (`c=0/50`) | `direct+dscale` 2.238s (`c=50`) |
| `cfd1` (70.7k, CFD) | 3.202s → 3.010s (`1.06×`) | 16.406s (`3.5e-2`) | 7.895s (`c=15/50`) | `direct+blk25` 4.517s (`c=50`) |

> **补充验证（`KrylovSchur LM` shift 模式，`nev=50`）**：在 `bcsstk16`、`Pres_Poisson`、`Dubcova2`、`ct20stif` 上调优 `ncv` 与 `orthog` 的加速比依次为 `1.21×`、`1.08×`、`1.00×`、`1.08×`，且 `mgs` 比默认 `cgs` 慢 10× 以上，再次印证 `KrylovSchur` 暴露空间收益有限。

### 2.3 实验二：正确性深审——实证捕获的 3 个 P0 级陷阱

> [!CAUTION]
> 以下三个缺陷均是在与高精度 `KrylovSchur (sinvert, ldl, tol=1e-8)` 逐特征值比对时暴露的；若沿用早期只看 `status==0` 或求解器自报残差的离线采数流程，会直接把**错解**训练成 AI 模型的“最优标签”。

1. **陷阱 1（Solver P0 Bug）：`--eps_gcg_diag_scale true` 在 HEP 下静默求解错误谱，但在 GHEP 下完全精确**
   - **HEP（$Ax=\lambda x$，未传 $B$）对比**：
     - `Dubcova1`：基准 $\lambda_1 = 4.81018226\times 10^{-3}$；`diag_scale=false` 得 **$4.81018226\times 10^{-3}$**（精确）；`diag_scale=true` 得 **$2.94568593\times 10^{-3}$**（**错误 38.8%**），却报告 `status=0, conv=5, max_rel=1.70e-4`！
     - `1138_bus`：基准 $\lambda_1 = 3.51686001\times 10^{-3}$；`diag_scale=false` 得 **$3.51686001\times 10^{-3}$**；`diag_scale=true` 得 **$2.15110690\times 10^{-4}$**（**错误 16.3×**），却报告 `status=0, conv=5, max_rel=7.36e-5`！
   - **GHEP（$Ax=\lambda Bx$，`Dubcova1` + 非均匀质量矩阵 $B$）对比**：
     - 基准 $\lambda_1 = 1.76575181\times 10^{-3}$；`diag_scale=false` 得 **$1.76575181\times 10^{-3}$**；`diag_scale=true` 得 **$1.76575181\times 10^{-3}$**（前 5 阶特征值 **9 位有效数字完全一致**，残差 $8.02\times 10^{-7}$）。
   - **数学根因（已由内部源码 Issue #1 精确核实）**：对角缩放 $D=\operatorname{diag}(|A_{ii}|^{-1/2})$ 将 $Ax=\lambda Bx$ 等价变换为 $(DAD)y=\lambda(DBD)y$。当 $B$ 显式存在（GHEP）时双侧缩放谱不变；当 $B$ 隐式为单位阵（HEP）时，`Gcg.h::DiagScaleAndGetPreconditionerBTF` 实际构造了隐式 $B'$，但对角元素误取了 $s_i$（即 $B'=D$）而非 $s_i^2$（$B'=D^2$），导致实际求解 $(DAD)y=\lambda(Dy)$（谱等价于 $D^{1/2}AD^{1/2}$），且底层自报残差处于缩放空间，造成静默错解（同函数另含未使用的预条件子死代码与两处堆内存泄漏，内部将一并修复）。
2. **陷阱 2（特征值特有伪收敛）：谱跳跃/漏根（Spectral Skipping）**
   - 在干净的 `diag_scale=false` 空间中，`bcsstk17` 上配置 `H11_dir_b100_m4` 仅迭代 4 步、耗时 **0.156s** 即返回 `status=0, conv=20, max_rel=6.86e-7`；但逐一比对 `KrylovSchur` 最小 20 个特征值，发现其**跳过了 5 个低阶模态**（收敛到了更高阶的合法特征对，故残差极小！）。
   - **直接推论**：离线数据清洗门禁**必须同时核验 `missed_modes == 0`**。
3. **陷阱 3（`--eps_abs_tol` 默认值与 `--eps_gcg_shift_mat` 语义）**
   - 默认 `--eps_abs_tol = --eps_tol = 1e-6` 且采用“绝对 OR 相对”判据：当 $|\lambda_1|\sim 10^{-5}$（`Pres_Poisson`、`cfd1`）时，绝对残差达到 $10^{-6}$ 即停机，对应相对误差高达 $10^{-2}\sim 10^{-1}$；将 `--eps_abs_tol` 设为 `1e-12` 后，两矩阵相对误差立刻收敛到 $8.3\times 10^{-7}$ 与 $9.3\times 10^{-7}$。
   - 实测 `--eps_gcg_shift_mat 0.1` 在 `Dubcova1` 返回 $\lambda_1 = 0.104810182$（未自动减去 shift），属于改变数学输出的参数，**严禁纳入 AI 推荐参数表**。

### 2.4 实验三：干净空间下的 GCG 系统验证、AI 开销、大矩阵交叉边界与 LOMO-EPM 概念验证

在修复上述采集规范（HEP 禁用 `diag_scale=true`、GHEP 启用 `diag_scale∈{false,true}`、`--eps_tol 1e-6 --eps_abs_tol 1e-12`、`max_it=200`、超时 `15s`、严格三层核验含 `missed_modes==0`）后，执行了 12 矩阵 `HEP_20`（12 候选）、8 矩阵 `GHEP_20`（14 候选）、`nev∈{10,20,50}` 尺度不变性验证、以及 4 个 `500k–1.23M` 大矩阵实测。

#### （1）12 矩阵 HEP & 8 矩阵 GHEP 干净基准汇总（`nev=20`, MPI `4×2=8` 核）

| 矩阵（维数 / 领域） | `AI_OH` 实测 | `HEP_20` 默认 vs 最优（增益） | `GHEP_20` 默认 vs 最优（增益） |
|---|---:|---|---|
| `1138_bus` (1.1k, 电力) | 0.039s | FAIL(`c=13`) → `H08_dir_b50_m3` **0.035s** (RESCUED) | FAIL(`c=10`) → `G10_dir_ds_b50_m3` **0.033s** (RESCUED) |
| `bcsstk16` (4.9k, 结构) | 0.045s | FAIL（HEP缺`dscale`） | FAIL(`c=0`) → `G13_dir_ds_b100` **0.115s** (RESCUED, 7 it) |
| `s1rmq4m1` (5.5k, 壳体) | 0.045s | FAIL(`c=0`) → `H06_dir_auto` **0.107s** (RESCUED) | FAIL(`c=0`) → `G10_dir_ds_b50_m3` **0.104s** (RESCUED) |
| `bcsstk17` (11.0k, 结构) | 0.039s | FAIL（HEP缺`dscale`；拦截 1 例漏根 `fc=1`） | — |
| `Pres_Poisson` (14.8k, CFD) | 0.051s | FAIL(`c=6`) → `H09_dir_b50_m4` **0.360s** (RESCUED) | FAIL(`c=4`) → `G12_dir_ds_b50_m4` **0.380s** (RESCUED) |
| `Dubcova1` (16.1k, PDE) | 0.038s | 1.157s → `H07_dir_b25_m25` **0.325s** (**3.56×**) | 1.475s → `G10_dir_ds_b50_m3` **0.392s** (**3.76×**) |
| `ct20stif` (52.3k, 结构) | 0.108s | FAIL（HEP缺`dscale`） | FAIL(`c=0`) → `G10_dir_ds_b50_m3` **1.040s** (RESCUED, 14 it) |
| `Dubcova2` (65.0k, PDE) | 0.102s | 3.550s → `H06_dir_auto` **1.152s** (**3.08×**) | 4.256s → `G12_dir_ds_b50_m4` **1.225s** (**3.47×**) |
| `cfd1` (70.7k, CFD) | 0.098s | 9.041s → `H08_dir_b50_m3` **2.303s** (**3.93×**) | 9.827s → `G10_dir_ds_b50_m3` **2.394s** (**4.10×**) |
| `finan512` (74.8k, 金融) | 0.108s | 3.670s → `H07_dir_b25_m25` **2.384s** (**1.54×**) | — |
| `2cubes_sphere` (101k, 电磁) | 0.106s | FAIL(`c=0`) → `H09_dir_b50_m4` **7.174s** (RESCUED) | — |
| `G2_circuit` (150k, 电路) | 0.066s | FAIL(`c=0`) → `H07_dir_b25_m25` **2.149s** (RESCUED) | — |

> **关键亮点**：在 `GHEP_20`（`diag_scale=true` 数学精确可用）中，**所有高条件数结构矩阵（`bcsstk16`、`ct20stif`）全被救活，8/8（100%）在 ≤2.4s 内以 ≤1.3e-6 特征值精度收敛**！且在 `nev=10/50` 尺度变换测试中，基于相对比例（`block_ratio`, `init_mult`, `max_mult`）的参数模板无需改写即在 `nev=50` 将收敛率从 `1/4` 提升到 `4/4`（`Dubcova2` **4.33×**，`cfd1` 从超时救活至 3.84s）。

#### （2）50 万–123 万自由度大矩阵验证与 `AI_OH` 占比（`nev=10`, MPI `4×4=16` 核）

| 矩阵（维数 / NNZ） | `AI_OH` 实测 | `bcg_def` | `bcg` 调优(`b100,cg40`) | `direct` 调优 | `AI_OH / 求解耗时` |
|---|---:|---|---|---|---:|
| `af_shell8` (505k / 17.6M) | **0.383s** | TIMEOUT (>30s) | **23.60s** (`c=10`, 救活!) | **3.60s** (`it=11, rel=7.6e-7`) | **10.6%** |
| `parabolic_fem` (526k / 3.7M) | **0.202s** | TIMEOUT (>30s) | TIMEOUT (>30s) | **FAIL (`rc=13`, 3.0s 崩溃!)** | — |
| `ecology2` (1.00M / 5.0M) | **0.297s** | TIMEOUT (>30s) | TIMEOUT (>30s) | **5.82s** (`it=15, rel=9.6e-7`) | **5.1%** |
| `thermal2` (1.23M / 8.6M) | **0.409s** | TIMEOUT (>30s) | TIMEOUT (>30s) | **8.71s** (`it=14, rel=8.4e-7`) | **4.7%** |

> [!IMPORTANT]
> 1. 百万维矩阵上现有单线程 `FeatureExtractorAmg` + 64 类 XGBoost 推理总耗时仅 **0.30s–0.41s**（占比 **4.7%–5.1%**），比线性迭代求解器中的开销占比低一个量级；若将 `MainCycleAmg` 与 `CalcPsymNsym` 加上 OpenMP 并行，可进一步压至 `<0.05s`。
> 2. `parabolic_fem`（526k）和 `rail_20209` 实证 `compw_method=direct` 存在硬崩溃风险（`rc=13` / LAPACK 失败），而在 3D 百万维高填充网格与小内存多节点场景下 `direct` 更会 OOM，因此静态切换到 `direct` 并非银弹。

#### （3）留一矩阵交叉验证（LOMO-EPM）概念验证结果与诚实诊断

基于 11 维基础矩阵特征（`feature.txt` 子集）+ 3 维任务特征 + 7 维动作特征训练轻量级深度-2 GBDT 回归模型（预测 $\log(\text{PAR-2})$）：

| 基准集 | 策略 | 严格收敛率 | PAR-2 (s) | 端到端 PAR-2 (含 `AI_OH`) | 相对默认加速 | Default→VBS 差距闭合 | Hit@1.05 / Top-3 |
|---|---|---:|---:|---:|---:|---:|---:|
| **`HEP_20` (12 矩阵)** | 默认 (`H00_def`) | 4/12 (33.3%) | 21.451 | 21.451 | 1.00× | 0.0% | — |
| | 静态最佳 (`SBS`: `H09`) | 9/12 (75.0%) | 8.875 | 8.875 | 2.42× | 99.7% | — |
| | 理论最优 (`VBS`) | 9/12 (75.0%) | 8.833 | 8.833 | 2.43× | 100.0% | — |
| | **LOMO-EPM (PoC)** | **9/12 (75.0%)** | **8.900** | **8.955** | **2.40×** | **99.5%** | 5/12 / 8/12 |
| **`GHEP_20` (8 矩阵)** | 默认 (`G00_def`) | 3/8 (37.5%) | 20.695 | 20.695 | 1.00× | 0.0% | — |
| | 静态最佳 (`SBS`: `G10`) | 8/8 (100%) | 0.719 | 0.719 | 28.78× | 99.9% | — |
| | 理论最优 (`VBS`) | 8/8 (100%) | 0.710 | 0.710 | 29.15× | 100.0% | — |
| | **LOMO-EPM (PoC)** | **8/8 (100%)** | **0.751** | **0.817** | **25.33×** | **99.8%** | 6/8 / 5/8 |

> [!NOTE]
> **对 `SBS ≈ VBS` 现象的诚实解读（为何必须上内部集群大规模实验）**：
> 在单机 247 GiB RAM、`1k–150k` 2D/薄壳矩阵上，稀疏 LDL 分解耗时极短且永不 OOM，因此 `compw_method=direct`（`SBS`）以 99.7%+ 的统治力覆盖了几乎全部算例，LOMO-EPM 无法在 8–12 个样本上击败 `SBS`（甚至 `gap_closed_vs_sbs < 0`）。这恰恰说明：**AI4Eigen 的真正战场在于内部大规模 3D 网格（`500k–10M+`）与多节点 MPI（2–32 节点）场景**——当 `direct` 出现高填充/OOM/通信瓶颈（或崩溃如 `parabolic_fem`），`bcg` 与 `direct` 之间以及 `block_ratio / cg_iter / cg_shift / diag_scale` 之间才会拉开巨大的 `VBS vs SBS` 剪刀差！第 4 章实验计划正是围绕该核心验证点设计。

---

## 3. AI4Eigen 架构设计与内部源码集成蓝图

设计原则：**最大化沿用现有 `NCS::AI4SOLVER` 主干（零侵入 `ModelPredictorXGB` 与现有 KSP/Direct 路径），精准补齐前期 KSP-PC / AMG 评测暴露的 5 大架构短板，并适配特征值求解特有的 `B` 矩阵、任务上下文与 MPI 同步需求。**

### 3.1 增量源码与资源文件清单（对齐内部目录结构）

```text
include/
  NCSAIHelperOriginal.h           # [微改] HelperType 新增 EIGEN_RECOMMENDER = 2; 新增 EigenTaskContext 结构体
  NCSAIHelperSafeABI.hpp          # [微改] 新增 AIHelperRunForEigen_double / EigenSolverSetAIHelper C ABI
  NCSEigenSolverOriginal.h        # [微改] NCSEigenSolver 新增 SetAIHelper(shared_ptr<NCSAIHelper<Scalar>>)

src/ncs/ai4solver/
  interface/
    EigenRecInterface.hpp/.cpp    # [新增] 继承 NCSAIHelper<Scalar>，工厂注册 HelperType::EIGEN_RECOMMENDER
  recommender/
    EigenRecommender.hpp/.cpp     # [新增] 继承 Recommender<Scalar>，实现 GCG 比例参数物化、合法性掩码与双头/单头推理
  feature/
    EigenFeatureExtractor.hpp     # [新增] 复用 FeatureExtractorAmg(325维) + 14维 B 矩阵特征 + 10维任务/硬件特征
  resources/
    modelselector_config.json     # [微改] 追加 eigen_gcg_* 资源映射 key
    modelcontroller_eigen_gcg_hep_config.json    # [新增] 候选 ID -> 比例化参数模板
    modelcontroller_eigen_gcg_ghep_config.json   # [新增] 候选 ID -> 比例化参数模板
    xgb/
      xgb_regr_eigen_gcg_hep.model               # [新增] XGBoost 回归模型 (V1)
      xgb_regr_eigen_gcg_hep_config.json         # [新增] 356 维特征 + class_maps + cat_encodings
      xgb_regr_eigen_gcg_ghep.model              # [新增]
      xgb_regr_eigen_gcg_ghep_config.json        # [新增]
      xgb_clf_eigen_gcg_{hep,ghep}.model         # [可选 V2] 可行性/防漏根分类头 P(valid)

src/ncs/eig/
  NCSEigenSolverImpl.hpp/.cpp     # [微改] 集成三层优先级选项合并 + MPI rank-0 推理广播 + 不支持类型优雅降级

bin/
  interface-ai-ncs-eigen          # [新增] 对标 interface-ai-ncs-direct 的独立 CLI 验证入口
```

### 3.2 特征工程与 `ModelPredictorXGB` 零改动对接方案（356 维布局）

完全沿用 `DirectRecommender` 的“动作特征前置 + 场景特征紧随”布局，使 `ModelPredictorXGB::BuildRowFromVec` 和 `Predict2D` **一行不改即可运行**：

| 特征分区 | 维数 | 来源与精确定义 | 解决的既往痛点 |
|---|---:|---|---|
| **A. GCG 动作特征（按候选填充）** | **7** | `compw_method` (`bcg`:0, `direct`:1), `diag_scale` (0/1), `block_ratio` (`0`表auto或 `0.1..1.0`), `init_mult`, `max_mult`, `cg_iter`, `cg_shift` | 全部使用**相对 `nev` 的无量纲比例**而非写死绝对 `block_size`，自动泛化至任意 `eps_nev` |
| **B. 矩阵 $A$ 结构与谱特征** | **325** | 100% 复用 `FeatureExtractorAmg`（见 [feature.txt](file:///c:/Users/linxuna/Desktop/feature.txt)） | 零重复开发；对角动态范围/CV、归一化带宽、行非零元方差、150 维 DCT 谱系数直击条件数与填充预测 |
| **C. 质量矩阵 $B$ 摘要特征（GHEP）** | **14** | 轻量单遍扫描（`<5ms`）：`B_isPresent`, `B_isDiagonal`, `B_NNZRatio`, `B_nnzAvgRow`, `B_diagPosRatio`, `B_diagZeroRatio`, `B_DEMAX_log`, `B_DEMIN_log`, `B_diagDynRange`, `B_diagValCV`, `B_diagDominance`, `B_normFroLog`, `AB_froRatioLog` ($\log_{10}\|A\|_F/\|B\|_F$), `AB_diagRatioCV`（$\operatorname{CV}(|A_{ii}|/|B_{ii}|)$）；HEP 时全置 `0` | 填补 KSP-PC 忽略右端项/第二矩阵的短板；`AB_diagRatioCV` 直接决定 `diag_scale` 在 GHEP 上的收益 |
| **D. 任务与并行硬件上下文特征** | **10** | `is_ghep`, `log10_nev`, `nev_over_N`, `log10_tol`, `log10_abs_tol`, `mpi_ranks`, `omp_threads`, `total_cores`, `mem_per_node_gb`, `est_fill_mem_ratio`（基于 `NNZ * bwAvgNorm` 与内存预算的粗估填充比） | 彻底修复 KSP-PC/AMG 忽略线程数、精度和内存约束的缺陷，精准定位 `direct ↔ bcg` 交叉边界 |
| **总计** | **356** | `7 (action) + 349 (context)`，直接写入 `xgb_regr_eigen_gcg_*_config.json` 的 `featureList` | 与现有 `DirectRecommender`（331–333 维）同构，推理延迟 `< 2ms` |

#### 比例化候选配置 JSON 规范（`modelcontroller_eigen_gcg_ghep_config.json` 示例）

```json
{
  "GCG_GHEP_1":  "--eps_gcg_compw_method bcg --eps_gcg_diag_scale false --eps_gcg_cg_iter 20 --eps_gcg_cg_shift 0",
  "GCG_GHEP_12": "--eps_gcg_compw_method bcg --eps_gcg_diag_scale true --eps_gcg_block_ratio 0.5 --eps_gcg_init_mult 2.0 --eps_gcg_max_mult 3.0 --eps_gcg_cg_iter 40 --eps_gcg_cg_shift 1",
  "GCG_GHEP_35": "--eps_gcg_compw_method direct --eps_gcg_diag_scale true --eps_gcg_block_ratio 0.5 --eps_gcg_init_mult 2.0 --eps_gcg_max_mult 3.0"
}
```

在 `EigenRecommender::GetOptionsFromClassName(className, outOpts)` 中读取用户任务 `nev`，动态物化并执行**合法性钳制（Legality Clamping）**：

```cpp
// 动态将比例模板转为 NCSEigenSolver 原生参数，绝不越界
if (blockRatio > 0.0) {
    int bs = std::clamp(static_cast<int>(std::lround(nev * blockRatio)), 1, nev);
    int ni = std::max({3 * bs, nev, static_cast<int>(std::lround(nev * initMult))});
    int nm = std::max({ni + bs, 2 * nev, static_cast<int>(std::lround(nev * maxMult))});
    // 防止超过矩阵维数 N
    ni = std::min(ni, dim);
    nm = std::min(nm, dim);
    outOpts.SetOption("--eps_gcg_block_size", std::to_string(bs));
    outOpts.SetOption("--eps_gcg_nev_init",   std::to_string(ni));
    outOpts.SetOption("--eps_gcg_nev_max",    std::to_string(nm));
}
```

### 3.3 吸收 KSP-PC / AMG 教训的 5 项核心架构加固

1. **三层选项优先级（彻底根除 KSP-PC 的 Fallback-Override 死循环）**
   - 在 `NCSEigenSolverImpl` 中维护两份独立选项表：`userExplicitOpts_`（用户调用 `SetOption` 显式写入）与 `aiFallbackOpts_`（可选，仅在 AI 失败时生效）。
   - 生效顺序严格为：
     $$\text{NCS 内置默认值} \prec \text{AI 推荐参数（仅填充用户未锁定的子项）} \prec \text{用户显式锁定参数}$$
   - **同时在推理阶段感知用户锁定**：若用户显式设置了 `--eps_gcg_compw_method bcg`（例如内存受限），`EigenRecommender` 在 `SelectBestClass()` 前**先按用户锁定项过滤候选集**，在所有 `compw_method == bcg` 的候选中选出最优的 `(block_ratio, cg_iter, cg_shift, diag_scale)`，既尊重用户意图又避免混搭失效！
2. **候选合法性与风险掩码（Pre-Selection Safety Mask）**
   - **硬掩码 1（防 HEP Bug）**：若 `problem_type == HEP` 且未启用“HEP 对角缩放已修复”编译宏，直接屏蔽全部 `diag_scale == true` 候选。
   - **硬掩码 2（防 `direct` OOM / 奇异崩溃）**：内部源码核实 `direct` 走 Bunch-Kaufman $2\times 2$ LDL，支持非奇异不定 Hermitian 矩阵，但在数值奇异/半定或 OOM 时 `SetUp` 直接抛出未捕获异常终止进程且无 `bcg` 回退。保守阶段保留 `diagPosRatio < 1.0` 或 `diagZeroFrac > 0` 或 `est_fill_mem_ratio > 0.65` 时屏蔽 `compw_method == direct`；同时将“`GCG` 侧捕获 `direct` 失败并优雅回退 `bcg` 重试”列入 AI4Eigen V2 求解器协同演进议题。
   - **特征升级选项（`EigenFeatV2`）**：后续实证表明原 325 维特征在对称置换下漂移严重且耗时高；已独立产出 58 维紧凑特征体系及纯头文件原型（见 `docs/reports/ai4eigen_feature_engineering_study.md` 与 `include/eigen_feature_extractor.hpp`），提请内部第二轮评审决定是否直接替换或做集群 A/B 消融。
   - **软风险门控（V2 双头模型）**：当内部数据规模足够后，在时间回归头 $\hat{T}(x,a)$ 外并联一个同构 XGBoost 二分类头 $\hat{p}_{\text{valid}}(x,a) = P(\text{收敛} \land \text{残差达标} \land \text{无漏根} \mid x,a)$，按风险调整期望 PAR-2 排序：
     $$\operatorname{Score}(a) = \hat{p}_{\text{valid}}(x,a)\cdot \hat{T}(x,a) + \bigl(1-\hat{p}_{\text{valid}}(x,a)\bigr)\cdot T_{\text{penalty}}, \quad \text{s.t. } \hat{p}_{\text{valid}} \ge 0.85$$
     若无候选满足 $\hat{p}_{\text{valid}} \ge 0.85$，自动退回最高 $\hat{p}_{\text{valid}}$ 候选并打印告警日志，绝不为了赌一把加速而选择高崩溃/高漏根风险配置。
3. **优雅降级与类型守卫（杜绝 SIGSEGV / SIGABRT）**
   - `NCSEigenSolver<Scalar, NzIdx>::SetAIHelper` 仅对 `double` + 实对称 `HEP/GHEP` + `eps_type == gcg` 触发推理；遇到 `float`、`complex<*>`、`NHEP/GNHEP` 或超小矩阵（$N < 500$）时，记录 INFO/WARN 日志后直接走默认参数，**严禁抛出未捕获异常或访问空指针崩溃**。
   - 注意：`NCSEigenSolver<double, long long>` 若用于 64 位非零元索引（`nnz > 2.1B`），需为 `FeatureExtractorAmg<double, long long, double>` 增加显式模板实例化，或在 `nnz <= INT_MAX` 时零拷贝/低开销转换后提取特征，避免静默拒绝。
4. **MPI 分布式同步协议（Rank-0 决策 + `MPI_Bcast`）**
   - `GCG` 是 MPI 分布式算法，多进程各自独立推理既浪费算力又可能因浮点微差产生参数不一致死锁。
   - **标准流程**：
     - **模式 A（`--eps_master_input_only 1`，常见用户入口）**：Rank 0 已持有完整 CSR，在分发 `SpDodMatrixMpi` 之前，仅由 Rank 0 执行 `aiHelper_->RunForEigenRec(...)`，随后通过 `MPI_Bcast` 将推荐选项字符串广播至 `MPI_COMM_WORLD` 全部 rank。
     - **模式 B（纯分布式输入，各 rank 仅持本地行块）**：分两步演进——Phase-1 复用现有轻量级全局汇聚（仅在 $N \le 2\times 10^6$ 时 `MPI_Gatherv` 主/±1/±2 对角线 + 抽样行统计）或直接提取**分布式零通信开销近似特征子集**（经 `MPI_Allreduce` 聚合 `Nrows, NNZ, diag 统计, 带宽, 行非零元直方图, 范数` 即可低成本获得最关键特征，并训练专用的分布式轻特征模型）；Phase-2 按需支持完整分布式 DCT。
5. **History 缓存与特征提取 OpenMP 加速**
   - 修复现有 `--use_history` 默认语义隐患：历史缓存键由 `(matrix_name_or_struct_hash, problem_type, nev, tol_bucket, mpi_ranks, omp_threads)` 共同构成（默认开启需显式 `--use_history true`，避免误复用不同 `nev` 或不同矩阵的历史记录）；对参数化扫描/拓扑优化等重复求解场景可实现 0ms 二次命中。
   - 将 `FeatureExtractorAmg::MainCycleAmg` 与 `CalcPsymNsym` 加上 OpenMP `parallel for` 归约，预计百万维矩阵特征提取耗时可从 `0.30s–0.41s` 降至 `<0.05s`。

### 3.4 Phase-2 路线图：`KrylovSchur` 无冗余联动方案

完成 `GCG` 示范集成后，覆盖最通用默认算法 `KrylovSchur` 只需极小工程投入：
1. 在 `NCSEigenSolver` 内部 `sinvert` 构造直接求解器时，将 `DirectOptions`（`--ordering`, `--sn_relax`, `--order_strategy`, `--parallel_mode`, `--matching`, `--perturb_mode`）接通现有 `DirectRecommender`（无需训练新模型！）；
2. 仅增加一个极简决策层选择 `--eps_st_pc_type`（`cholesky` vs `ldl` vs `lu`，依据对称正定检测避免 `rail_20209` 崩溃）与 `--eps_ncv`（`min(max(2*nev, nev+30), 3*nev)` 按谱聚集度调节）及 `--eps_vs_orthog_type`（默认 `cgs`，高条件数/强聚类切换 `mgs` 或关闭 `deflation`）。

---

## 4. 内部大规模集群实验与验收计划

鉴于当前外部验证环境仅 3 节点且受限于公开小中型矩阵（`≤150k` 时 `SBS ≈ VBS`），以下给出可在内部多节点 HPC 集群直接执行的 **6 阶段端到端实验与上线验收计划**。

### 4.1 阶段 A：大规模矩阵语料构建与防泄漏划分

- **目标规模**：
  - **HEP 语料**：250–400 个实对称矩阵，维数覆盖 $10^4 \sim 10^7$。
  - **GHEP 语料**：100–150 对真实工业 $(K, M)$ 矩阵对（结构 FEM 刚度-质量矩阵、电磁/声学有限元、芯片封装模态等，含一致质量矩阵与集中对角质量矩阵，另含 15–20 对**不定 $B$** 算例以覆盖 `l2_orth`/`a_orth`）。
- **强制分层维度的覆盖配额（确保覆盖 `direct ↔ bcg` 交叉区）**：
  1. **规模与填充层（核心！）**：
     - S 档（`10k–100k`）：25%（预期 `direct` 主导）
     - M 档（`100k–500k`，含 3D 高带宽 FEM/CFD）：35%（**交叉带核心区**）
     - L 档（`500k–2M`）：25%（3D 网格 `direct` 内存/分解时间暴涨，`bcg` 开始反超）
     - XL 档（`2M–10M+`）：15%（`direct` 频繁 OOM 或严重慢于 `bcg`）
  2. **谱与条件数层**：良态 PDE（$\kappa < 10^6$）、高病态结构刚度（$\kappa \in [10^8, 10^{12}]$）、高重根/强聚集模态（如对称结构、周期晶格）、近零刚体模态（$\lambda \approx 0$）。
  3. **多 `nev` × 多并行配置笛卡尔抽样**：每个矩阵抽样 2–3 个 `nev`（如 `nev ∈ {10, 50, 100, 200, 500}`，保证 `nev ≤ 0.05*N`）和 2–3 档并行配置（单节点 `4×8`、2 节点 `8×8`、4 节点 `16×8`、8 节点 `32×8`）。
- **严格防数据泄漏切分（Group Split）**：
  - 按**矩阵家族 / 业务来源模型**分组（如同一车型不同网格加密版本、SuiteSparse 同一作者群 `bcsstk*` / `Dubcova*` / `af_shell*` 必须归入同一折），严禁同一矩阵的不同 `nev` 或不同网格密度跨入训练集与测试集！
  - 采用 **5-Fold GroupKFold（开发调优） + 20% 完全独立 OOD 业务家族留出集（最终验收）**。

### 4.2 阶段 B：48 组尺度不变 GCG 候选空间设计

摒弃 AMG 的 7 预设窄网格，设计 **48 组结构化比例候选**（HEP 在 `diag_scale` 修复前屏蔽 `ds=1` 剩 24 组，修复后及 GHEP 均开放全 48 组）：

- **`bcg` 子空间（24 组）**：
  - `diag_scale` ∈ `{false, true}` (2)
  - `(block_ratio, init_mult, max_mult)` ∈ `{auto, (0.25, 1.5, 2.5), (0.5, 2.0, 3.0), (1.0, 3.0, 4.0)}` (4)
  - `(cg_iter, cg_shift)` ∈ `{(20, 0), (50, 0), (40, 1)}` (3)
- **`direct` 子空间（24 组）**：
  - `diag_scale` ∈ `{false, true}` (2)
  - `block_ratio` ∈ `{auto, 0.2, 0.35, 0.5, 0.75, 1.0}` (6)
  - `(init_mult, max_mult)` 档位 ∈ `{紧凑型 (2.0, 3.0), 宽裕型 (2.5, 4.0)}` (2)
- **不定 $B$ 专项子空间（可选扩展）**：在 `B_diagPosRatio < 1.0` 时追加 `gcg_a_orth=true`（$A$ 正定）与 `gcg_l2_orth=true` 组合。

### 4.3 阶段 C：离线真值采集规程与三层严苛清洗门禁

> [!WARNING]
> **必须修复的前置依赖**：大规模采数启动前，建议 Eigen 团队先修复 `--eps_gcg_diag_scale true` 在 HEP 下的缩放 Bug（否则 HEP 只能采集 `diag_scale=false` 半空间，损失高病态 HEP 矩阵的绝大部分收敛收益）。

- **集群执行卫生规范**：
  - Slurm 独占节点（`--exclusive`），严禁多作业争抢 NUMA/内存带宽；固定 `OMP_PROC_BIND=close`, `OMP_PLACES=cores`。
  - 统一设定 `--eps_tol 1e-6 --eps_abs_tol 1e-12 --eps_max_it 500`（按规模分档超时 `T_cap`：S 档 `60s`、M 档 `180s`、L/XL 档 `600s`），同时记录每条运行的 `wall_time`, `solve_time_e2e`, `iterations`, `converged`, `peak_rss_gb`, `exit_code`, `max_true_rel_res` 及全部前 `nev` 个特征值。
  - 快速运行（`< 5s`）取 3 次中位数消除抖动；超过 `5s` 采集 1 次并抽样 10% 复测核查方差（要求 CV < 5%）。
- **强制三层离线标注门禁（缺一不可，直接杜绝 KSP-PC 与 `bcsstk17` 类标签污染）**：
  1. **门禁 1（状态与资源完备）**：`exit_code == 0` 且 `solver_status == 0` 且 `GetConverged() >= nev` 且 `peak_rss_gb <= 0.85 * node_mem_gb`。
  2. **门禁 2（原始空间真残差门禁）**：在未缩放原矩阵 $(A, B)$ 上校验 $\max_{i < \text{nev}} \frac{\|A x_i - \lambda_i B x_i\|_2}{\max(|\lambda_i|,\ 10^{-10})\|B x_i\|_2} \le 10 \cdot \text{eps\_tol}$。
  3. **门禁 3（谱完整性 / 防漏根门禁）**：
     - 对 $N \le 5\times 10^5$ 算例：先运行一次高精度 `KrylovSchur (sinvert, ldl, tol=1e-9)` 或 `SpectrumSlice` 惯性计数得到真值谱 $\{\lambda_1^* \le \dots \le \lambda_{\text{nev}}^*\}$，要求 $\max_{i \le \text{nev}} \frac{|\lambda_i - \lambda_i^*|}{\max(|\lambda_i^*|, 10^{-10})} \le 10^{-3}$（`missed_modes == 0`）。
     - 对 $N > 5\times 10^5$ 算例（直接分解可能昂贵）：汇总所有通过门禁 1–2 的 GCG 候选解，取最小包络谱 $\lambda_i^{\min} = \min_{c \in \text{valid}} \lambda_i^{(c)}$（由 Courant-Fischer 极小极大原理，Rayleigh-Ritz 近似总从上方逼近真特征值，**漏根必然表现为某阶 $\lambda_i^{(c)} \gg \lambda_i^{\min}$**！），对任意 $\lambda_i^{(c)} > \lambda_i^{\min} + 10^{-3}\max(|\lambda_i^{\min}|, 10^{-10})$ 的运行直接判为漏根失败并打入删失惩罚！

### 4.4 阶段 D：EPM 模型训练配方与超参建议

- **标签构造（删失失败感知）**：
  - 通过三层门禁的有效样本：$y = \log_{10}(\max(T_{\text{solve}}, 10^{-3}))$。
  - 未收敛 / 超时 / OOM / 崩溃 / 漏根样本：赋删失惩罚值 $y = \log_{10}(k \cdot T_{\text{cap}})$（推荐 PAR-2 即 $k=2$，对高风险 OOM/漏根配置可加重至 $k=3$）；同时保存二分类标签 $z \in \{0,1\}$ 供 V2 风险门控分类头使用。
- **XGBoost 训练配置（对齐线上 `xgboost v1.7.6` C++ 推理库）**：
  - 目标函数：`reg:squarederror`（或 `reg:pseudohubererror` 降低异常长尾矩阵权重）；V2 风险头用 `binary:logistic`。
  - 关键超参搜索范围：`max_depth ∈ {5, 6, 7, 8}`, `min_child_weight ∈ {5, 10, 20}`, `subsample ∈ {0.7, 0.85}`, `colsample_bytree ∈ {0.5, 0.7}`, `learning_rate ∈ {0.03, 0.05}`, `reg_lambda ∈ {1, 5, 10}`，早停以 **验证折平均 PAR-2（而非单纯 MSE！）** 为选择准则（防止高分 MSE 模型却把排名前 3 的最优配置顺序搞反）。
  - 导出格式严格遵守 `libNCSolver.so` 内置的 `xgboost v1.7.6` 模型二进制/JSON 兼容格式，上线前在 C++ 与 Python 间做逐候选预测值比特级/1e-5 精度一致性校验。

### 4.5 阶段 E：评测指标体系、6 项必做消融与上线 Go/No-Go 门槛

#### 核心 KPI 指标表

| 指标 | 定义 | 上线 Go/No-Go 验收标准（OOD 留出集） |
|---|---|---|
| **严格收敛率** | 同时通过三层门禁（含 `missed_modes == 0`）的算例占比 | 相比默认提升 **≥ +25 pp**，且 **≥ 强 `SBS`** |
| **漏根 / 伪收敛率** | 推荐配置返回 `status==0` 但实际漏根或真残差超标比例 | **≤ 0.5%**（目标 **0%**） |
| **OOM / 崩溃率** | 推荐 `direct` 触发内存溢出或 LAPACK 崩溃的比例 | **≤ 1.0%**（显著低于静态 `direct`） |
| **端到端 PAR-2 加速比** | $\frac{\text{PAR-2}_{\text{baseline}}}{\text{PAR-2}_{\text{AI4Eigen}} + \text{AI\_OH}}$（**必须计入实测 AI 开销**） | 相对默认 **≥ 2.5×**；在 M/L/XL 混合集相对强 `SBS` **≥ 1.25×** |
| **VBS–SBS 差距闭合率** | $\frac{\text{PAR-2}_{\text{SBS}} - \text{PAR-2}_{\text{AI4Eigen,E2E}}}{\text{PAR-2}_{\text{SBS}} - \text{PAR-2}_{\text{VBS}}}$ | **≥ 40%**（在存在 `direct↔bcg` 交叉的 M/L/XL 集上 **≥ 55%**） |
| **净胜率 / 无回退保障** | AI4Eigen 端到端快于默认的比例 / P90 遗憾比（$T_{\text{AI,E2E}}/T_{\text{VBS}}$） | 相对默认胜率 **≥ 85%**；P90 遗憾比 **≤ 1.50** |
| **排序质量** | 候选预测排序的组内平均 Spearman $\rho$、Success@1.10、Top-3 命中率 | Spearman $\rho \ge 0.75$；Success@1.10 **≥ 75%**；Top-3 **≥ 85%** |
| **AI 推理开销占比** | $\text{AI\_OH} / T_{\text{solve}}$ 中位数（$N \ge 10^5$ 矩阵） | **≤ 5%**（OpenMP 并行化特征提取后 **≤ 1%**） |

#### 6 项必做消融实验（用于论文/内部评审自证价值）

1. **特征组消融**：`仅 A 矩阵 325 维` vs `+任务特征 (nev/tol)` vs `+B 矩阵 14 维` vs `+并行/内存特征`——量化每一类新增特征对 `VBS-SBS` 差距闭合率的贡献。
2. **三层门禁清洗消融**：用“仅 `status==0` 脏标签”训练的模型 vs 用“三层门禁（含防漏根）干净标签”训练的模型，实测脏标签造成的漏根率与 PAR-2 退化。
3. **单头 vs 双头风险模型消融**：对比纯 `log(PAR-2)` 回归与 `P_valid × T_hat` 双头排序在 OOM/崩溃率与 P90 遗憾比上的差异。
4. **参数化方式消融**：相对比例参数化（`block_ratio`, `init_mult`, `max_mult`）vs 固定绝对值候选，在跨 `nev` 留出集（如仅用 `nev∈{20,50}` 训练，在 `nev∈{10,150,300}` 上测试）检验泛化性。
5. **候选空间粒度消融**：`8 组` vs `16 组` vs `32 组` vs `48 组`，验证扩大候选网格的边际收益与推理开销变化（正面回应 AMG 7 预设教训）。
6. **规模/架构分桶分析**：分别报告 `S (10k–100k)`、`M (100k–500k)`、`L/XL (500k–10M+)` 及 `1 节点 vs 4/8/16 节点` 的分桶加速比与 `direct ↔ bcg` 分类准确率。

### 4.6 阶段 F：分步源码集成与回归落地清单

| 阶段 | 核心交付物 | 验收检查点 |
|---|---|---|
| **P0（前置修复）** | 修复 `NCSEigenSolver` 中 GCG HEP 模式下 `--eps_gcg_diag_scale true` 的缩放 Bug；明确 `--eps_abs_tol` 默认推荐策略 | `Dubcova1`、`1138_bus` HEP `diag_scale=true` 与 `KrylovSchur` 前 20 阶误差 `< 1e-6` |
| **P1（独立 AI 模块）** | 新增 `HelperType::EIGEN_RECOMMENDER`、`EigenRecInterface`、`EigenRecommender`、`EigenFeatureExtractor` 与 `interface-ai-ncs-eigen` | Python vs C++ XGBoost 预测误差 `< 1e-5`；`valgrind`/ASan 零泄漏；`-O2 -Wall -Wextra -Werror` 零警告 |
| **P2（求解器融合）** | 新增 `NCSEigenSolver::SetAIHelper`、`EigenSolverSetAIHelper` SafeABI、三层选项优先级、MPI Rank-0 广播与类型优雅降级 | 单元测试覆盖：用户锁定子参数不被覆盖、AI 失败正确退回 fallback、复数/float/NHEP 零崩溃、多 rank 推荐选项逐字节一致 |
| **P3（集群训练与上线）** | 完成内部 300+ 矩阵采数、三层清洗、XGBoost 模型嵌入 `src/ncs/ai4solver/resources/` 及 CI 回归集 | OOD 集全面达成 §4.5 Go/No-Go 指标；OpenMP 并行化后百万维 `AI_OH < 0.05s` |
| **P4（Phase-2 扩展）** | 在 `KrylovSchur (sinvert)` 内部打通 `DirectRecommender` 并加入 `st_pc_type/ncv` 轻量选择 | `KrylovSchur` 在非 SPD 矩阵零崩溃、SPD 大矩阵 `sinvert` 综合提速 |
