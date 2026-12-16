# AI4Nonlinear 内部团队评审报告：待验证与待讨论事项清单

> **说明**：本报告基于 `NCSolver 3.7.3`（`NCS::CNLS::NCSNonLinearSolver`）在 `master` 单节点的小规模多物理场实证预研与 `libNCSolver.so.3.7.3` 符号/反汇编分析整理，旨在向内部非线性求解器与 AI4SOLVER 团队对齐**需优先核实的求解器行为、潜在缺陷以及待决策的技术议题**。待团队对以下事项达成共识后，再进入源码集成与大规模采数落地。

---

## 一、需优先核实的求解器行为与正确性问题（Nonlinear / CNLS 团队）

在 `master` 节点 21 组多物理场算例（含外部独立重算真实残差 $\|F(x^*)\|_2$、$\|F(x^*)\|_\infty$ 与 `NaN`/`Inf` 审计）中，观测到以下 8 项现象，需在内部源码与最新开发分支上核实：

1. **`LBFGS` 在 11/11 测试算例上全部失败，且 `Broyden` 传入即崩溃（`SIGABRT`）**
   - **实测现象**：`--nls_direction_type LBFGS` 配合 `Backtrack` 在全部 11 个算例（Diode、Bratu、p-Laplacian、Burgers、Allen-Cahn、Freudenstein-Roth、Powell、BroydenTridiag + Rosenbrock/Trig）上 **0/11 收敛**（7 个在 3~13 步内发散至 `inf`，4 个停滞于初始残差）。`Broyden` 虽存在于 `.rodata` 且配套 `--nls_broyden_mem_size` 选项，但不在白名单内，传参后在后台线程抛未捕获 `std::runtime_error` 直接触发进程 `SIGABRT`。类似地，`--nls_log_level` 传入 `"info"` 亦触发崩溃（要求整数）。
   - **待核实**：当前主干分支上 `LBFGS` 与 `Broyden` 的实现状态如何？在非对称方程组 $F(x)=0$ 上 `LBFGS` 是否存在方向/梯度符号或缩放缺陷？非线性工作线程内的配置异常是否计划改为返回 `SolveStateEnum::Failed` 而非 `std::terminate`？

2. **线搜索每次试步均同步重新调用 `JacobianFun`（实测 `je ≈ fe`）**
   - **实测现象**：启用 `Backtrack`、`Polynomial` 或 `MoreThuente` 时，线搜索每次一维试步 $x_k + \alpha d_k$ 都会同时调用 `TargetFun` 与 `JacobianFun`（如 `Burgers2D` 上 `fe=1454, je=1454`；`3D_pLap_27k` 上 `MoreThuente` 8 次 Newton 迭代触发 `je=33`，装配耗时占总解算时间的 **55.7%**）。
   - **待核实**：对于仅依赖残差范数的 `Armijo` 回溯条件，能否在内部解耦 `TargetFun` 与 `JacobianFun` 评估（仅在步长接受后再装配新雅可比）？该改动将直接放大线搜索在工业重装配算例上的收益。

3. **默认 `Backtrack` 回溯失败后仍接受坏步，且 `armijo` 与 `strongwolfe` 行为完全一致**
   - **实测现象**：在 `Burgers2D (nu=0.02)` 上，默认 `Backtrack` 在 100 步内发散至 `1.59e+11`（与 `FullStep` 10 步收敛形成反差），而设置 `--nls_ls_maxiter 20 --nls_ls_minstep_len 1e-8 --nls_ls_rho 0.5` 后在 19 步稳定收敛；在 `Diode2D (x0=0.2)` 上，`BT_20` 比默认 `Backtrack` 提速 **5.3×**（34 步 → 6 步）。同时，在全部 11 组算例上，`--nls_ls_condition armijo` 与 `strongwolfe` 的迭代步数、`fe/je` 与最终残差逐位完全一致。
   - **待核实**：`Backtrack` 默认 `--nls_ls_maxiter` 是否过小、回溯耗尽后默认行为是否是接受满步 $\alpha = 1$？`strongwolfe` 条件在 `Backtrack` 路径下是否实际生效？

4. **`--nls_matrix_type_symmetry` 的存储契约与静默慢收敛/发散风险**
   - **实测现象**：
     - 完整对称 CSR 矩阵传入 `cholesky` 直接失败（`Supernodal retCode=4`, `state=1`），仅上三角 CSR 可成功；
     - 反向测试中，上三角 CSR 误传给默认 `lu` 未报错，求解器按三角阵迭代 **3,139 步 / 6,382 ms（慢 468×）** 仍返回 `state=0 (Success)`；
     - **`ldl` 可直接兼容完整对称 CSR**，在对称问题上比 `lu` 快 **1.4× ~ 2.2×**，但误用于非对称雅可比（`2D/3D Burgers`）时直接发散至 `inf`。
   - **待核实**：内部是否保证 `ldl` 长期支持完整对称 CSR 输入？是否有计划在 `cholesky`/`lu` 入口增加上/下三角格式校验？

5. **`--nls_isostructure true` 在奇异雅可比问题上的失效，及非 `LineSearch` 求解器的符号复用/计时问题**
   - **实测现象**：
     - 在固定网格 PDE 上，`--nls_isostructure true` 带来 **1.4× ~ 2.74×** 无损提速；但在根处雅可比奇异的 `PowellSing` 上，开启 `isostructure=true` 在第 2 步即报 `state=1` 失败，而关闭后 14 步正常收敛；
     - 同开启 `isostructure=true` 时，`TrustRegion (Dogleg)`、`TrustRegionCG`、`NonlinearCG` 单步耗时为 `LineSearch+Newton` 的 **2.2× ~ 3.5×**，且统计报告 `Total time of linear part: 0`。
   - **待核实**：`TrustRegion` / `TRCG` / `NonlinearCG` 是否尚未接入 `FactorizeSolve` 符号复用？`NonlinearCG` 实测仍每步调用 `Supernodal` 求解线性系统，其设计定位是否为预处理/牛顿混合 NCG？

6. **Eisenstat-Walker 强迫项超参生效性确认**
   - **实测现象**：`--nls_direction_ksp_stop_criteria ew2` 在 `FullStep` 下对 `2D_pLap_40k` 与 `2D_AllenCahn_10k` 分别带来 **3.28×** 与 **6.11×** 加速；但在 `3D_pLap_27k` 上调整 `--nls_direction_ksp_stop_gamma`（`0.5` vs `0.9`）与 `--nls_direction_ksp_stop_alpha`（`1.5` vs `2.0`）时，外层迭代数、评估次数和最终残差均逐位相同（`9 it, fe=42, 1.97e-10`）。
   - **待核实**：`--nls_direction_ksp_stop_gamma`、`alpha`、`multiplier` 在当前版本中是否完整透传至 `ew2` 强迫项公式？

7. **`--nls_linear_intelligent_choice` 内部逻辑与 `SceneHandler` 现状**
   - **反汇编/实测现象**：`CNLS` 当前未调用任何 `NCS::AI4SOLVER` 模块；`--nls_linear_intelligent_choice` 存入 `NewtonDirection` 偏移 `0x40` 并在求解期检查 `"Supernodal"`/`"KSP"`，但实测在 `N=400 ~ 62,500` 的 2D Bratu 上全程停留在 `Supernodal`。
   - **待核实**：该开关在内部源码中的真实切换规则与阈值是什么？后续演进方向是废止并统一迁移至 `NCSAIHelper`，还是保留为轻量回退机制？

8. **正式库 stdout 调试输出残留与复数支持边界**
   - **实测现象**：`libNCSolver.so.3.7.3` 每次调用 `Supernodal` 均向 stdout 打印 `[DBG rank 0] Supernodal Solve retCode=...`；另 `.rodata` 中存在 `No implementation for complex value`。
   - **待核实**：`double` 与 `std::complex<double>` 各自完整支持的算法子集范围是什么？

---

## 二、AI4Nonlinear 架构定位与与现有框架对齐（CNLS + AI4SOLVER 联合讨论）

1. **延迟触发点设计（回调驱动架构特有问题）**
   - 非线性求解器调用 `Solve()` 前并不持有雅可比矩阵。推荐在 `Solve()` 内部完成第 0 步 $(F(x_0), J(x_0))$ 装配后立即触发 `NonLinearRecommender` 推荐，并将首步 $(F(x_0), J(x_0))$ 直接复用于第 0 步求解（零重复装配）。
   - **待确认**：在 `NCSNonLinearSolver` 内部重构 `Solve()` 控制流以支持“首步装配后动态决定外层/内层策略并复用 $(F_0, J_0)$”的工程改造量有多大？是否需同步扩展 C SafeABI（严禁复用已有 `reserved[]` 字段）？

2. **内外两层联合推荐 vs 与现有 `KspPcRecommender` / `DirectRecommender` 的协作边界**
   - 小规模实测证实外层全局化与内层线性器存在显著交互（正协同最高 **55.1×**，负耦合如 `MoreThuente + KSP_gmres_ilu_ew2` 在 `2D_pLap_40k` 反慢 **4.54×**）。
   - **待讨论**：
     - Phase 1 是否采用“**36~48 组内外联合候选 + 单模型 EPM 一次决策**”作为 MVP？
     - Phase 2 对超大规模算例（$N > 10\text{万}$）选定 `KSP` 或 `Supernodal` 后，是否通过内部委托复用 `KspPcRecommender`（AMG 细调）/ `DirectRecommender`（排序/松弛细调），以复用现有模型资产并避免候选组合爆炸？

3. **特征体系取舍与 1 次 $F$ 探针的可接受性**
   - 相比仅看 $J(x_0)$ 静态特征，增加 1 次额外 `TargetFun` 方向探针（`nl_curv`）在实测中对弱/强非线性呈现 **10 个数量级**区分度，且 48 维 `NonlinearFeatV1` 在 `27k ~ 90k` 规模总耗时仅 `2.69 ~ 7.02 ms`（占比 `0.5% ~ 3.9%`）。
   - **待讨论**：
     - 业务用户的 `TargetFun` 回调是否总是**无副作用、可重入、可接受 1 次额外试探评估**？（对于带状态/不可重入或单次评估极慢的工业仿真回调，应提供 `--ai_nls_enable_probe false` 开关及耗时自动熔断）
     - 一期是否直接采用 `NonlinearFeatV1`（48 维，与 `AI4Eigen` 的 `EigenFeatV2` 共享图/谱计算内核），而非沿用 325 维 `FeatureExtractorAmg`？

4. **“$x_0 = 0$ 退化陷阱”与 Phase-2 在线 Watchdog 的归属**
   - 典型对流-扩散（Burgers/NS）从零初值启动时，$J(x_0)$ 完全对称正定，第 1 步后 $J(x_1)$ 才暴露强非对称，导致仅凭 $J(x_0)$ 静态推荐的 `ldl`/`cg` 直接发散。
   - **待讨论**：Step-1 对称性/非零模式复核、发散自动升级全局化、`isostructure` 失效自动降级等轻量在线护栏，应归属 `AI4Nonlinear` 模块内实现，还是作为 `CNLS` 求解器通用鲁棒性增强？

5. **线程数自适应与用户并行资源的边界**
   - 实测在 `10k ~ 40k` 2D 网格上盲目使用 8 线程会导致 `Supernodal` 与 `KSP+AMG` 变慢 **1.7× ~ 3.85×**，而 3D 网格上 8 线程提速 **2.0× ~ 3.4×**。
   - **待讨论**：在用户允许的线程预算上限（`--nls_threads` / `OMP_NUM_THREADS`）内，是否允许 AI4Nonlinear 向下自动裁剪实际线程数以避免小规模线程争用？

6. **MPI 集中式与纯分布式输入的真实业务占比**
   - **待确认**：内部工业非线性客户中，单机多线程、MPI 集中式输入（`--nls_mpi_centralized_input true`）与 MPI 纯分布式输入（`SpDodMatrixMpi`）的实际使用比例如何？一期优先覆盖哪种并行形态？

---

## 三、内部大规模实验语料与验收口径（待数据与评测团队讨论）

1. **真实工业非线性回调算例的收集方式**
   - 与线性/特征值不同，非线性基准不能仅存静态 `.mtx` 文件，必须打包**可执行的残差+雅可比模型库**（动态库或驱动算例集）及配套初值 $x_0$。
   - **待讨论**：内部已有的非线性回归/性能测试模型库（如 `.rodata` 中见到的 `FemModel`、`RosenbrockModel`、`BA_LINEAR_MODEL` 等及真实客户脱敏案例）规模有多大？覆盖哪些物理领域（结构超弹性、CFD、EDA/SPICE、多物理场）与自由度量级？

2. **多解分支验证与三层门禁口径**
   - 非线性系统常存在多根或非物理分支，单纯残差达标不足以完全保证物理正确性。
   - **待讨论**：大规模离线采数时，是否统一采用 **L1（状态/无崩溃）+ L2（外部真实残差 $\|F(x^*)\|_2$）+ L3（解范数/参考分支比对）** 三层门禁？超时阈值 $T_{\max}$ 与 PAR-2 惩罚系数如何按规模分层设定？

3. **上线 Go/No-Go 指标权重**
   - 建议优先权衡：**零回归崩溃/零误判对称发散** > **收敛率提升（≥ +15 pp）** > **含 AI 开销端到端 PAR-2 加速比（vs Default ≥ 3×，vs 强 SBS ≥ 1.35×）** > **VBS–SBS 差距闭合率（≥ 50%）**。待团队确认最终业务验收门槛。
