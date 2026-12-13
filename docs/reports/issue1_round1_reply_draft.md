# Issue #1 第一轮答复回执草稿（供发布至 GitHub Issue #1 评论区）

感谢内部团队详尽的源码级核实与正式决议（确认 `GCG` 作为 AI4Eigen 一期核心示范算法）。我们已依据本轮核实结论完成文档校准、失败现场日志补采以及阶段一核心工具链落地，同步信息如下：

### 1. 已补采并归档的 `direct` 失败原始日志（响应 §2.5）

已在 `master`（235 GiB 可用内存，排除 OOM）用 `--eps_loglevel 3` 复现并存档完整原始日志：
- `docs/evidence/parabolic_fem_direct_fail.log`
- `docs/evidence/rail_20209_direct_fail.log`

**重要现场发现**：`parabolic_fem`（525,825 维 SPD）在 `-np 4` 下 rank 1 抢先调用 `MPI_ABORT(13)` 导致标准输出未刷新；切到 `-np 1` 后暴露出与 `rail_20209` **完全相同的精确报错**：
```text
ERROR: Dimension mismatch: m (%d) != iu-il+1 (%d). Check eigenvalue range indices.
ERROR: LAPACK routine returned error info = %d. Numerical factorization or solve failed.
MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD (Errorcode: 13)
```
即 `parabolic_fem` 并非 OOM，而是落在了子空间 LAPACK 特征值范围求解阶段（另附带观察到未初始化的 `target: 6.52e-310` 及日志中 `%d` 未按 `fmt` `{}` 格式化的问题），供内部修复单直接定位。

### 2. 已同步至设计基线的修正项

- **P0-1 精确根因修正**：已在设计方案中将 HEP `diag_scale=true` 根因更新为源码核实的 `Gcg.h::DiagScaleAndGetPreconditionerBTF` 构造隐式 $B'=D$（应为 $D^2$）及伴生内存泄漏；维持 HEP 修复前 24 组 / 修复后 48 组候选切分，并在门禁 2 明确强调因缩放态自报 `res_` 处于缩放空间，须在原始 $(A,B)$ 空间复核真残差。
- **Q5 失败机制与 V2 议题**：更新 Bunch-Kaufman $2\times 2$ LDL 数值奇异/OOM 崩溃条件，保留 `direct` 安全掩码及崩溃 PAR-2 删失标签，并将 `direct→bcg` 捕获降级写入 AI4Eigen V2 议题列表。
- **离线采集口径锁定**：统一采用 `--eps_tol 1e-6 --eps_abs_tol 1e-12`、三层门禁（含 $N>5\times 10^5$ 包络谱防漏根）及严禁调优 `--eps_gcg_shift_mat`。

### 3. 提请第二轮讨论补充审阅：`EigenFeatV2` 紧凑特征研究

针对现有 `FeatureExtractorAmg`（325 维）在非结构化对称矩阵上存在 58.5% 编号敏感特征（随机置换 $PAP^T$ 带宽漂移 `8×–180×`）、8 线程百万维耗时 `307–546 ms` 且不利于纯分布式 `SpDodMatrixMpi` 的问题，我们已完成一代面向 Eigen 的紧凑特征研究 **`EigenFeatV2`**（40 维核心 $A$ + 10 维 $B$/谱笔 + 8 维任务/硬件 = **58 维**），并同步推送至仓库：
- 研究报告：`docs/reports/ai4eigen_feature_engineering_study.md`
- 独立 C++17+OpenMP 纯头文件原型：`include/eigen_feature_extractor.hpp`

21 矩阵实测（`1k → 1.58M` 维，8 线程）核心结果：
- 提取速度比原 325 维快 **2.9×–35.1×（中位数 8.4×）**，505k/17.6M-NNZ `af_shell8` 仅 **75.95 ms**；
- 随机对称置换下 Group A/C 漂移仅 **$10^{-16}\sim 10^{-10}$**（机器精度不变）；
- BFS 填充代理 `log10_est_band_fill` 对真实 `log10(factorNnz)` 相关性达 **$\rho=+0.951$**（旧带宽 `+0.758`），LOMO $R^2$ 由 `+0.805` 升至 **`+0.913`**；
- 融合 8 步 Lanczos 产出的 `lanczos_jacobi_gain > +0.1` 在非双超时 GHEP 算例上 **100% 区分 `diag_scale=true` 的正/负收益**；且 Group A+C 天然纯分布式 MPI 零汇聚可用（直接打通 Phase-2 模式 B）。

建议在第二轮内部评审中一并讨论：**一期直接采用 `EigenFeatV2` 还是在内部集群语料上与原 325 维做 A/B 消融后定案**。

### 4. 已就绪的集群工具链与核心原型

仓库已同步提供无硬编码路径、可直接在内部集群落地的阶段一交付物：
- C++17 策略与特征核心库：`include/eigen_feature_extractor.hpp`、`include/eigen_candidate_policy.hpp` 及 `tests/test_eigen_core.cpp`；
- 离线采数/三层门禁清洗/XGBoost 训练与 Go/No-Go 评测流水线：`tools/extract_eigen_features.cpp`、`tools/collect_gcg_dataset.py`、`tools/train_epm_xgb.py`、`tools/eval_epm_report.py`。

等候内部第二轮答复（P0-1 修复单进展、AI4SOLVER 接口对齐、特征路线选择及内部语料与验收门槛）后即可直接启动大规模集群实验。
