# AI4Nonlinear 技术调研、小规模实证与开发规划

> **基准版本**：`NCSolver 3.7.3`（`libNCSolver.so.3.7.3`，x86_64 OpenMPI）  
> **测试环境**：`master` 单节点（AMD EPYC 9T24 32 核 / 64 线程，247 GiB 内存；未启动任何计费计算节点）  
> **研究范围**：采用与 `AI4Eigen` 完全一致的“二进制符号/反汇编分析 + `master` 节点多物理场小规模实证 + 正确性深审 + 框架对齐设计 + 内部大规模实验计划”方法论，对 `NCS::CNLS::NCSNonLinearSolver` 开展系统调研并制定 `AI4Nonlinear` 开发规划。

---

## 0. 执行摘要（Executive Summary）

1. **核心结论：AI4Nonlinear 的端到端加速与鲁棒性收益显著大于纯线性或特征值模块，且不存在“单一强默认配置（SBS ≈ VBS）”的尺度瓶颈。**
   - 在 `master` 节点的 21 组多物理场基准（11 组强非线性外层全局化测试 + 10 组 2D/3D 可扩展偏微分方程 `N = 10k ~ 90k` 内外层联合测试）上：
     - **性能加速**：相对默认配置（`LineSearch + Newton + FullStep + Supernodal(lu, iso=false, 1t)`），调优组合在 2D 算例上取得 **2.63× ~ 8.59×** 加速，在 3D 算例上取得 **22.82× ~ 55.13×** 加速（如 `3D_pLap4.0_27k` 从 `16,616 ms` 降至 `301.4 ms`；`3D_Bratu_64k` 从 `7,581 ms` 降至 `166.5 ms`）。即使限定在**同 8 线程 + 已开启 `isostructure`** 的强直接法基线上，最优组合仍实现 **1.59× ~ 10.67×** 加速。
     - **收敛率拯救**：在高雷诺数 `Burgers2D (nu=0.01)` 上，默认 `FullStep` 发散至 `1.49e+17`，`Backtrack` 与 `TrustRegion` 均失败，唯独 `MoreThuente` 收敛至 `4.20e-8`；在 `Diode2D (alpha=38, x0=0.2)` 上，`Backtrack(maxiter=20)` / `MoreThuente` 将 Newton 步数从 34 步压至 **6 步**（**4.8× 提速**）；在 `AllenCahn2D` 上，`TrustRegion(Dogleg)` 将步数压减 **8×**（32 → 4 步）。
     - **显著的算法互补性（VBS ≫ SBS）**：没有任何单一配置通吃——`KSP(cg+amg, ew2)` 在 `2D_Bratu_90k` 最快（`280.6 ms`），但在非对称 `2D_Burgers_40k` 超时失败；`SN(ldl+iso)` 在 `2D_pLap_40k` 与 `MoreThuente` 联用夺冠（`824 ms`），但在非对称 `Burgers` 上直接发散至 `inf`；`MoreThuente + KSP(gmres+ilu, ew2)` 在 `3D_pLap_27k` 夺冠（`301.4 ms`），但在 `2D_pLap_40k` 上因不精确步导致回溯爆炸反慢 **4.54×**（`3,739 ms`）。
2. **与 `AI4KSP` / `AI4Eigen` 的根本差异（决定 AI4Nonlinear 架构设计）**：
   - **回调驱动、求解前无矩阵**：`NCSNonLinearSolver` 仅注册 `TargetFun(x)` 与 `JacobianFun(x)` 回调，进入 `Solve()` 并计算首个 $(F(x_0), J(x_0))$ 后才产生稀疏矩阵。
   - **内外两层强耦合**：外层全局化（`FullStep` / `Backtrack` / `MoreThuente` / `TrustRegion`）与内层雅可比线性求解（`Supernodal(lu/ldl + isostructure)` vs `KSP(cg/gmres/bicgstab + amg/ilu)` + Eisenstat-Walker `ew1/ew2`）存在显著交互，**不能完全独立推荐**。
   - **轨迹演化与“$x_0 = 0$ 退化陷阱”**：雅可比矩阵 $J(x_k)$ 随迭代步演化。例如对流-扩散（Burgers/NS）从 $x_0 = 0$ 启动时，$J(0)$ 完全对称正定，但第 1 步后 $J(x_1)$ 变为强非对称——仅看 $J(x_0)$ 静态特征可能误选 `ldl`/`cg` 导致发散！因此需要**轻量探针 + 迭代期在线护栏（Watchdog）**。
3. **现有 `CNLS` 代码现状与 8 个 P0 级实证发现**：
   - 反汇编确认 `NCS::CNLS` 当前**尚未接入 `NCS::AI4SOLVER`**，无 `SetAIHelper` 接口；其内置的 `--nls_linear_intelligent_choice` 仅为 `NewtonDirection` 内部的非 ML 规则开关（实测 `N=400 ~ 62,500` 下始终停留在 `Supernodal`）。
   - 实证捕获 8 项 P0 级求解器行为/陷阱（含 `LBFGS` 0/11 全发散/停滞、`Broyden` 触发 `SIGABRT`、线搜索每试步均重算雅可比 `je ≈ fe`、默认 `Backtrack` 失败后仍接受坏步、`cholesky` 拒收完整对称 CSR 而 `ldl` 原生兼容、`Supernodal` 8 线程在小 2D 网格反慢 3.85× 等），已同步整理至内部评审清单。
4. **推荐的 `AI4Nonlinear` 开发路线**：
   - **Phase 1（MVP）**：复用现有 `NCS::AI4SOLVER` (`HelperType::NONLINEAR_RECOMMENDER = 3`, `ModelPredictorXGB`)，在首步 $(F(x_0), J(x_0))$ 计算完成后触发联合推荐（零额外主装配开销），采用 **48 维 `NonlinearFeatV1` 紧凑置换不变特征**（实测 `27k ~ 90k` 仅耗 **`2.69 ~ 7.02 ms`**，占比 `0.5% ~ 3.9%`；1 次方向探针 `nl_curv` 对弱/强非线性呈现 **10 个数量级**区分度，BFS 图维数 `d_eff` 精准分离 2D `1.77` vs 3D `2.30`）+ **36 ~ 48 组净化后的内外联合候选空间** + **安全硬掩码**。
   - **Phase 2（闭环增强）**：实现**内层零冗余委托**（复用 `KspPcRecommender` / `DirectRecommender` 调优内层 AMG/ILU/排序子参数）+ **在线轨迹 Watchdog**（第 1 步对称性/结构复核、发散自动升级全局化、`isostructure` 失效自动回退、不精确线搜索回溯过载自动收紧 KSP 容差）。

---

## 1. `NCSNonLinearSolver` 内部架构、全量选项与现有钩子映射

> 以下结论基于 `NCSolver 3.7.3` 公开头文件（`NCSNonLinearSolver*.h`）、中文手册（`nonlinear_api.md.txt`）、SDK 示例以及对 `libNCSolver.so.3.7.3` 的符号表/只读数据/反汇编核查。

### 1.1 接口模型与执行链路

- **模板与封装**：`NCS::CNLS::NCSNonLinearSolver<Scalar>` 仅实例化 `double` 与 `std::complex<double>`（`.rodata` 存在 `No implementation for complex value` 提示，表明复数路径部分能力未实现）；另提供 C SafeABI（`NCSNonLinearSolverSafeABI.hpp`）及 `NonlinearSolverWrapper<T>` 异步封装（基于 `ThreadManager<NCSInput<T>, NCSOutput<T>>`）。
- **核心回调接口**：
  - `SetTargetFun(void(*)(const Scalar* x, int n, Scalar*& residual))`（或 `SetTargetFunWrapper(std::function<...>)`）
  - `SetJacobianFun(void(*)(const Scalar* x, int n, int*& ptr, int*& ids, Scalar*& values))`（或 `SetJacobianFunWrapper`）
  - `SetInitSol(n, initSol)` → `SetOption(key, val)` → `Solve(n, sol)` 返回 `SolveStateEnum { Success=0, Unknown=1, UnConverged=2, Converged=3, Failed=4, MaxCountExceeded=5 }`。
  - **关键缺口**：当前类与 SafeABI **均无 `SetAIHelper` 接口**。
- **MPI 并行模式**：通过 `--nls_mpi_run 1` 启用，分为两种输入模式：
  - **集中式输入（`--nls_mpi_centralized_input true`）**：rank 0 负责 $F/J$ 回调评估，内部线性求解分布式执行；
  - **分布式输入（`--nls_mpi_centralized_input false`）**：各 rank 按 `--nls_begin_row_index` 与 `--nls_global_dimension` 分块提供本地 $F/J$（底层仅支持 `SpDodMatrixMpi`）。

### 1.2 从 `libNCSolver.so.3.7.3` 提取的完整选项空间（55+ 项，远超手册公开的 ~10 项）

通过对全局选项指针表（`0x78efe00 .. 0x78f0110`）及各参数校验器实测，整理完整有效参数清单如下：

| 类别 | 选项名 | 验证有效值 / 类型 | 默认值 | 备注与实测核实 |
|---|---|---|---|---|
| **外层框架** | `--nls_solver_type` | `linesearch`, `trustregion`, `nonlinearcg`, `trustregioncg` | `LineSearch` | 非法值在工作线程抛未捕获异常 → `SIGABRT` |
| **外层方向** | `--nls_direction_type` | `newton`, `steepestdescent`, `nonlinearcg`, `dogleg`, `lbfgs`, `trustregioncg`, `richardson` | `Newton` | `broyden` 未在白名单（传参崩溃）；`TrustRegion` 强制配 `Dogleg` |
| **线搜索** | `--nls_line_search_type` | `fullstep`, `backtrack`, `morethuente`, `polynomial`, `nonlinearcg` | `FullStep` | `FullStep` 步长由 `--nls_fullStep_length_value`（默认 `1`）控制 |
| **线搜索条件** | `--nls_ls_condition` | `armijo`, `strongwolfe` | `Armijo` | 实测 `Backtrack` 下两者表现完全一致（待核实） |
| **线搜索超参** | `--nls_ls_maxiter`, `--nls_ls_minstep_len`, `--nls_ls_rho`, `--nls_ls_cone`, `--nls_ls_backtrack_tol`, `--nls_line_search_step` | int / double | `step=1` | 默认 `Backtrack` 步数很短且失败后仍接收满步 |
| **信赖域超参** | `--nls_trustregion_max_radius`, `min_radius`, `min_ratio`, `contract_ratio`, `contract_factor`, `expand_ratio`, `expand_factor`, `recovery_use_internal_solution` | double / bool | 内部默认 | `TR_Dogleg` 含 Cauchy/Dogleg/Recovery 步机制 |
| **非线性 CG** | `--nls_nonlinear_cg_alg`, `--nls_nonlinear_cg_reset` | `hybrid1/2/3`, `fletcherreeves`, `polakribiere`, `hestenesstiefel`, `daiyuan`, `hagerzhang`, `conjugatedescent` | `Hybrid2`, `reset=1` | 实测仍调用内部线性求解器（疑似预处理/牛顿混合 NCG） |
| **拟牛顿内存** | `--nls_lbfgs_mem_size`, `--nls_broyden_mem_size` | int（钳制在 `[5, 50]`） | — | `LBFGS` 实测 0/11 全失败；`Broyden` 不可选 |
| **内层线性器** | `--nls_linear_solver_type` | `supernodal`, `direct`, `ksp`, `mkl`（未编入）, `mumps` | `Supernodal` | **内层性能决定性开关** |
| **直接法复用** | `--nls_isostructure` | bool (`true`/`false`) | `false` | 启用 `FactorizeSolve()` 复用符号分析，2D/3D 无损提速 **1.4×~2.74×** |
| **对称分解** | `--nls_matrix_type_symmetry` | `lu`, `ldl`, `cholesky` | `lu` | **`ldl` 兼容完整对称 CSR**；`cholesky` 仅接受上三角 CSR |
| **直接法调优** | `--nls_sn_order_type` (int), `--nls_sn_order_strategy`, `--nls_sn_relax_supernodes`, `--nls_sn_match_type`, `--nls_sn_maxiter_steps`, `--nls_sn_deterministic`, `--nls_sn_threads` | int / string / bool | 内部默认 | 控制 Supernodal 排序/线程/松弛 |
| **内层 KSP 透传** | `--ksp_type`, `--pc_type`, `--ksp_threads`, `--ksp_max_iteration`, `--ksp_relative_tol`, `--pc_amg_*` 等 | **直接透传** `NCS::Options` | 默认 KSP/PC | 实测确认 CNLS 读取 `--ksp_type`/`--pc_type`（**非** `--lsw_ksp_type`） |
| **非精确牛顿** | `--nls_direction_ksp_stop_criteria` | `default`, `ew1`, `ew2` | `default` | Eisenstat-Walker 强迫项；附 `alpha`/`gamma`/`multiplier` |
| **现有智能开关** | `--nls_linear_intelligent_choice` | bool | `false` | 见 1.3 节反汇编确认 |
| **收敛与诊断** | `--nls_tol` (`1e-6`), `--nls_rtol` (`-1`), `--nls_stol`, `--nls_max_iteration` (`10000`), `--nls_threads` (`1`), `--nls_analitical_jac`（注意拼写）, `--nls_collect_statistics`, `--nls_force_print_parameters`, `--nls_force_print_results`, `--nls_log_level` (int) | — | — | `collect_statistics` 打印线性/步长/装配三段耗时 |

### 1.3 反汇编确认：`--nls_linear_intelligent_choice` 与 `AI4SOLVER` 的真实关系

- **全量调用扫描（`0x4547000 .. 0x4605000`）**：`NCS::CNLS` 的 `@plt` 与直接调用表中**不存在任何 `NCS::AI4SOLVER`、`KspPcRecommender`、`DirectRecommender` 或 `NCSAIHelper` 调用**。
- **`--nls_linear_intelligent_choice` 精确追踪**：
  1. `SetOption` 解析该布尔选项并写入配置结构体偏移 `0x118`（指令 `0x454eade`）；
  2. 在串行方向工厂 `0x45664e4 → 0x45659e0`（及 MPI 工厂 `0x458c294 → 0x45842e0`）中，该标志作为第 3 参数传入 `NewtonDirection` 构造函数（`0x4564600`），保存至对象偏移 `0x40`（`0x456472c`）；同时 `NewtonDirection` 内部构造了 `NCS::SceneHandler` 成员（`0x45647c8`）；
  3. 在求解路径 `0x456b17a` 处检查 `cmpb $0x0, 0x40(%rbx)`：若为 `true`，则虚调用当前线性求解器获取类型字符串并与 `"Supernodal"` / `"KSP"` 比对进入切换逻辑。
  4. **实测行为**：在 `Bratu2D` 的 `N = 400 / 14,400 / 62,500` 上设置 `--nls_linear_intelligent_choice true` 后，求解器全程停留在 `Supernodal`，未触发切换至 `KSP`（具体触发阈值或失败回退条件需由内部源码最终核实）。

---

## 2. 小规模实证验证与正确性深审（`master` 节点）

为避免单一算例偏差，在 `master` 节点编译了独立 C++17 测试程序，链接 `libNCSolver.so.3.7.3`，覆盖 **9 类物理/数学机理各异的非线性系统**（每次运行均在外部独立重算真实残差 $\|F(x^*)\|_2$、$\|F(x^*)\|_\infty$ 并检查 `NaN`/`Inf` 及 `SolveStateEnum`）：
- **强非线性/病态外层算例**：`Diode2D`（SPICE 指数二极管电路网络，含 $e^{\alpha V}$ 强刚性壁垒）、`Bratu2D`（接近临界拐点 $\lambda = 6.75$ 及远初值 $A=4$）、`pLap2D`（剪切变稀 $p=1.3$ 与剪切增稠 $p=4.5$）、`Burgers2D`（高雷诺数强非对称对流-扩散 $\nu = 0.03 \to 0.005$）、`AllenCahn2D`（相变对称不定雅可比）、`Freudenstein-Roth`（经典局部极小陷阱）、`PowellSing`（根处雅可比奇异）、`BroydenTri_Far`（远初值稀疏代数系统）。
- **可扩展 2D/3D 偏微分方程算例**（`N = 10k ~ 90k`）：`2D_Bratu (40k/90k)`、`2D_pLap4.5 (10k/40k)`、`2D_Burgers (40k)`、`2D_AllenCahn (10k)`、`3D_Bratu (27k/64k)`、`3D_pLap4.0 (27k)`、`3D_Burgers (27k)`。

### 2.1 实验一：外层全局化与方向算法横向摸底（11+ 组硬算例，统一 `Supernodal + isostructure=true`, `tol=1e-6`, `max_iter=100`）

| 算例（物理挑战） | Default `FullStep` | `Backtrack (默认)` | `Backtrack (max=20)` | `Polynomial` | `MoreThuente` | `TR_Dogleg` | `TRCG` | `NCG_BT` | `LBFGS_BT` | **外层最优及相对默认收益** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `Diode2D (a=38, x0=0.0)` | 38 it / 52.0 ms | **6 it / 9.7 ms** | 6 it / 9.7 ms | — | 8 it / 12.8 ms | 10 it / 37.8 ms | — | — | 失败 | **`Backtrack` 快 5.38×（步数 6.3×↓）** |
| `Diode2D (a=38, x0=0.2)` | 34 it / 46.1 ms | 34 it / 50.9 ms | **6 it / 9.6 ms** | — | 6 it / 10.7 ms | 7 it / 23.6 ms | — | — | 失败 | **`BT_20` / `MT` 快 4.81×（步数 5.7×↓）** |
| `Diode2D (a=38, x0=3.0)` | **54 it / 60.5 ms** | 54 it / 69.4 ms | 停滞(`1.88e23`) | — | 54 it / 65.7 ms | 59 it / 170 ms | — | — | 失败 | `FullStep` 稳健，`BT_20` 步长过小停滞 |
| `Bratu2D_NearTP (6.75)` | **5 it / 15.1 ms** | 5 it / 15.6 ms | — | 5 it / 15.8 ms | 5 it / 16.9 ms | 8 it / 54.3 ms | 5 it / 41.2 ms | 5 it / 29.7 ms | 发散(`inf`) | `FullStep` 最快；`TR` 慢 3.6× |
| `Bratu2D_FarInit (A=4)` | **7 it / 19.3 ms** | 7 it / 19.9 ms | — | 7 it / 19.9 ms | 7 it / 20.4 ms | 54 it / 342 ms | 7 it / 48.5 ms | 9 it / 53.2 ms | 发散(`inf`) | `FullStep` 最快；**`TR_Dogleg` 慢 17.7×** |
| `pLap2D_Thick (p=4.5)` | 33 it / 79.0 ms | 33 it / 94.8 ms | — | 33 it / 105 ms | **8 it / 31.8 ms** | 9 it / 74.0 ms | 失败(`6e-3`) | 33 it / 208 ms | 停滞 | **`MoreThuente` 快 2.48×（步数 4.1×↓）** |
| `Burgers2D (nu=0.02)` | **10 it / 25.4 ms** | 发散(`1.6e11`) | 19 it / 49.3 ms | — | 26 it / 66.9 ms | 16 it / 141 ms | 11 it / 67.5 ms | — | 停滞 | `BT_def` 反而不如 `FullStep` 发散！ |
| `Burgers2D (nu=0.01)` | 发散(`1.5e17`) | 发散(`3.3e7`) | 停滞(`8.8e-2`) | — | **83 it / 211 ms** | 停滞(`3.9e-2`) | 发散(`1.3e9`) | — | 停滞 | **仅 `MoreThuente` 收敛（0%→100%）** |
| `AllenCahn2D (eps=0.04)` | 32 it / 70.9 ms | 21 it / 50.9 ms | — | 33 it / 77.4 ms | **9 it / 25.5 ms** | **4 it** / 31.0 ms | 40 it / 282 ms | 33 it / 190 ms | 停滞 | **`MT` 快 2.78×；`TR_Dogleg` 仅需 4 步** |
| `FreudRoth_Trap` | 42 it / 3.23 ms | 42 it / 3.83 ms | — | **19 it / 2.26 ms** | 42 it / 4.10 ms | 发散(`7.1e23`) | 停滞(`266`) | **13 it / 2.57 ms** | 发散(`inf`) | `Polynomial`/`NCG` 步数降 **2.2×~3.2×** |
| `PowellSing (iso=true)` | 失败(`st=1`) | 失败(`st=1`) | — | 失败(`st=1`) | 失败(`st=1`) | **16 it / 1.88 ms** | **14 it / 2.78 ms** | **14 it / 1.54 ms** | 发散(`inf`) | `iso=false` 下 `FullStep` 14 步收敛（见 2.3） |

**外层核心洞察**：
- **纯 `Newton + LineSearch` 是工业主力**，其中 `FullStep`（弱非线性/已在吸引域内）与 `MoreThuente` / `Backtrack(maxiter=20)`（强非线性/指数刚性/对流主导）构成最核心的互补对；
- **`TrustRegion (Dogleg)`** 在对称不定/相变（`AllenCahn2D` 4 步 vs 32 步）和奇异雅可比（`PowellSing`）上具有独特步数优势，但受限于当前实现每步未复用符号分析导致单步偏慢，且在远初值/非凸谷地（`Bratu2D_FarInit`、`FreudRoth`）可能慢 17× 或发散，适合作为高不确定性不定/奇异问题的专项备选；
- **`LBFGS`（0/11）、`SteepestDescent`、`Richardson` 与 `Broyden`（崩溃）不适合纳入一期候选空间**。

### 2.2 实验二：内外层联合扫描（10 个 2D/3D 可扩展 PDE，含 `isostructure`、对称性、`ew1/ew2` 与线程数）

所有耗时单位为 **ms**（均已通过外部真实残差 $\|F(x^*)\|_2 < 10^{-6}$ 核验；标注 `FAIL`/`INF`/`T/O` 为实测失败/发散/超时 >25s）：

| 算例 ($N$, 维数/属性) | Default `SN_lu_1t` | `SN_lu_iso_1t` | `SN_ldl_iso_1t` | `SN_lu_iso_8t` | `SN_ldl_iso_8t` | `KSP cg+amg ew2 (1t/8t)` | `KSP gmres+ilu ew2 (8t)` | `KSP bcgs+ilu ew2 (8t)` | `MT + KSP cg+amg ew2 (8t)` | `MT + KSP gmres+ilu ew2 (8t)` | `MT + SN_ldl_iso_8t` | **最优 vs Default** | **最优 vs 强8t直接法** |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `2D_Bratu_40k` (SPD) | 649.1 | 367.0 | 268.3 | 1413.1 | 905.3 | 219.5 / **157.7** | 274.6 | 348.6 | 225.0 | 278.3 | 1771.8 | **4.12×** | **5.74×** (vs 1t: 1.70×) |
| `2D_Bratu_90k` (SPD) | 1568.8 | 922.4 | 659.6 | 797.4 | 756.6 | 523.3 / **280.6** | 944.1 | 990.5 | 600.2 | 976.6 | 1395.0 | **5.59×** | **2.70×** (vs 1t: 2.35×) |
| `2D_pLap4.5_10k` (SPD 强) | 1557.6 | 567.6 | 342.1 | 893.2 | 579.9 | 421.0 / 463.7 | **214.5** | 442.0 | 330.5 | 479.5 | 545.0 | **7.26×** | **2.70×** (vs 1t: 1.59×) |
| `2D_pLap4.5_40k` (SPD 强) | 7076.6 | 2682.8 | 1771.5 | 1958.1 | 1635.3 | 1797.8 / 1109.7 | 1393.2 | 2483.1 | 1180.4 | 3739.1 | **824.0** (8it) | **8.59×** | **1.98×** |
| `2D_Burgers_40k` (非对称) | 1513.5 | 680.9 | `INF` | 914.6 | `INF` | `T/O` / `T/O` | **575.0** | 784.8 | 5384.0 | 1143.5 | `FAIL` | **2.63×** | **1.59×** |
| `2D_AllenCahn_10k` (不定) | 1265.2 | 492.4 | 266.8 | 415.7 | 326.1 | 182.5 / 698.0 | 162.8 | 261.7 | 658.3 | **159.4** (3it) | `FAIL` | **7.94×** | **2.05×** |
| `3D_Bratu_27k` ($30^3$ SPD) | 1868.9 | 1405.7 | 778.3 | 607.6 | 459.2 | 199.6 / 107.8 | **68.4** | 84.2 | 128.4 | 78.1 | 893.9 | **27.32×** | **6.71×** |
| `3D_Bratu_64k` ($40^3$ SPD) | 7581.2 | 5896.2 | 3283.5 | 1430.0 | 961.7 | 485.2 / 239.0 | **166.5** | 175.1 | 422.8 | 207.6 | 1056.5 | **45.53×** | **5.78×** |
| `3D_pLap4.0_27k` ($30^3$ 强) | 16616.3 | 12013.0 | 5416.0 | 3216.7 | 1909.8 | 1235.9 / 793.7 | 662.6 | 858.6 | 521.8 | **301.4** (8it) | 862.2 | **55.13×** | **6.34×** (vs lu: 10.67×) |
| `3D_Burgers_27k` ($30^3$ 非对称) | 3507.8 | 2357.2 | `INF` | 1577.5 | `INF` | 15013 / 5518 | 155.9 | **153.7** | 6462.1 | 176.6 | `FAIL` | **22.82×** | **10.26×** |

**内外层耦合的 4 项决定性发现**：
1. **3D 维度填充悬崖（Direct → KSP 交叉）**：在 3D 问题上仅 $30^3 \sim 40^3$ 规模，`Supernodal` 填充开销即急剧恶化，切换至 `KSP + ew2` 带来 **6× ~ 55×** 收益；且规模越大（`27k → 64k`）加速比越悬殊（`27.3× → 45.5×`）。
2. **外层 × 内层乘性协同（且存在负耦合陷阱）**：
   - 正协同：`3D_pLap4.0_27k` 中，单独调外层（`MT + SN_ldl_8t = 862.2 ms`）或单独调内层（`FullStep + KSP_gmres_ilu_ew2 = 662.6 ms`）均远不如**联合配置 `MT + KSP_gmres_ilu_ew2`（`301.4 ms`，快 2.2×~2.9×，相对默认 55.1×）**！
   - 负耦合：`2D_pLap4.5_40k` 中，`MT + KSP_gmres_ilu_ew2` 因不精确方向破坏了线搜索斜率，触发 390 次评估耗时 **3,739 ms**，而 `MT + SN_ldl_iso_8t` 仅 8 步 **824 ms**（快 **4.54×**）！类似地，`3D_pLap_27k` 上 `MoreThuente + KSP_cg_amg` 配 `KSP_default`（6 步 `433.3 ms`）反而快于 `ew1/ew2`（9 步 `582 ~ 593 ms`），而 `FullStep` 下 `ew2` 相比 `default` 提速 **1.52× ~ 6.11×**（如 `2D_pLap_40k` 从 `5,902 ms` 降至 `1,798 ms`；`2D_AllenCahn_10k` 从 `1,115 ms` 降至 `182.5 ms`）！
3. **直接法“黄金组合”（`ldl + isostructure`）的对称性前提**：在对称雅可比上，`SN_ldl_iso_1t` 仅凭符号复用与对称分解即比默认 `SN_lu_1t` 快 **2.4× ~ 4.7×**；但一旦矩阵非对称（`2D/3D Burgers`），`ldl` 会静默发散至 `inf`！
4. **线程争用悬崖（Parallel Overhead Cliff）**：在中小 2D 网格（`N = 10k ~ 40k`）上，强开 8 线程会导致 `Supernodal` 与 `KSP+AMG` 严重负加速（`2D_Bratu_40k` 上 `SN_lu_iso` 从 `367 ms` 劣化至 `1,413 ms`，**慢 3.85×**；`2D_AllenCahn_10k` 上 `KSP_cg_amg_ew2` 从 `182.5 ms` 劣化至 `698 ms`，**慢 3.82×**）；而在 3D 网格或 $N \ge 90\text{k}$ 时，8 线程带来 **2.0× ~ 3.4×** 正加速。因此**线程数自适应**也是高收益推荐维度。

### 2.3 正确性深审——实证捕获的 8 个 P0 级行为与安全红线

| 编号 | 现象与复现证据 | 对 AI4Nonlinear 的安全约束 |
|---|---|---|
| **P0-1** | `LBFGS` 在 11/11 算例上全部发散至 `inf` 或停滞；`Broyden` 未注册白名单传参即 `SIGABRT`；`--nls_log_level` 传字符串即崩溃 | **黑名单剔除** `LBFGS`/`Broyden`/`SteepestDescent`/`Richardson`；AI 写入选项前做强白名单校验 |
| **P0-2** | 线搜索（`Backtrack`/`Polynomial`/`MoreThuente`）每次试步均同步调用 `JacobianFun`（实测 `je ≈ fe`，`Burgers` 上高达 1,454 次） | 特征必须显式纳入**装配耗时比 $t_{\text{eval}(F,J)} / t_{\text{lin}}$**；当雅可比装配极贵时降低高试步线搜索优先级 |
| **P0-3** | 默认 `Backtrack` 回溯失败后仍接受坏步导致发散（`Burgers nu=0.02`: `1.59e+11`），且 `armijo` 与 `strongwolfe` 行为逐位完全相同 | 若候选包含 `Backtrack`，需显式配套 `--nls_ls_maxiter`/`--nls_ls_minstep_len`/`--nls_ls_rho`，且勿将 `strongwolfe` 当独立有效维 |
| **P0-4** | `cholesky` 对完整对称 CSR 返回 `retCode=4` 失败；`lu` 误收上三角 CSR 静默慢 **468×** 仍报 `Success`；`ldl` 兼容完整对称 CSR 但在非对称阵发散至 `inf` | **安全硬掩码**：仅当精确对称误差 `asym < 1e-10`（且第 1 步复核仍对称）才允许 `ldl`/`cg`；仅当 `nnz_lower == 0` 才允许 `cholesky` |
| **P0-5** | `--nls_isostructure true` 在奇异雅可比 `PowellSing` 上第 2 步失败（`iso=false` 14 步正常收敛）；`TR_Dogleg`/`TRCG`/`NCG` 单步慢 2.2×~3.5× 且线性计时器输出 `0` | 若检测到 $J(x_0)$ 近奇异/零对角比例高则关闭 `isostructure`，并配置求解期 `retCode != 0` 自动降级 `iso=false + lu` 回退 |
| **P0-6** | 小/中规模 2D 网格上 8 线程比 1 线程慢 **1.7× ~ 3.85×** | 候选空间或后处理规则必须结合 $N$、`nnz`、图维数 `d_eff` 动态约束推荐线程数 |
| **P0-7** | `--nls_direction_ksp_stop_gamma`/`alpha` 在 `3D_pLap` 上修改后迭代数与残差逐位一致（`9 it, 1.97e-10`），疑似未生效或被默认覆盖；且 `ew2` 与 `MoreThuente` 存在负耦合 | 一期仅把 `ksp_stop_criteria ∈ {default, ew1, ew2}` 作为离散选项，且与外层线搜索**联合建模**；`gamma`/`alpha` 待内部核实后再开放 |
| **P0-8** | 正式版 `libNCSolver.so.3.7.3` 向 stdout 打印 `[DBG rank 0] Supernodal Solve retCode=0` 调试残留 | 建议内部清理；离线采数脚本解析日志时注意过滤 |

---

## 3. 非线性专用特征工程设计（`NonlinearFeatV1`）

吸取 `AI4Eigen` 中旧 325 维特征（58.5% 置换脆弱、耗时长）的教训，并针对非线性求解独有的**“雅可比结构 + 局部非线性曲率 + 装配/求解成本比 + 轨迹演化”**需求，设计 **48 维紧凑、置换不变、分布式友好的 `NonlinearFeatV1` 特征体系**。

### 3.1 四组 48 维特征布局

| 特征组 | 维数 | 特征定义与物理含义 | 预测目标（决定哪些参数） | 复杂度 / MPI 通信 |
|---|---:|---|---|---|
| **A. 任务与硬件上下文** | 10 | `log10(N)`, `log10(nnz)`, `nnz/N`, `log10(tol)`, `rtol_enabled`, `log10(max_iter)`, `threads`, `mpi_ranks`, `est_direct_mem_ratio`, `has_analytical_jac` | Direct vs KSP 内存/并行门槛、线程数防负加速 | $O(1)$ / 零通信 |
| **B. $J(x_0)$ 结构、对称与填充拓扑**（复用 `EigenFeatV2`） | 14 | **`nnz_lower_ratio`**（识别完整 vs 上三角 CSR）；**精确数值对称度** `asym_frob = ‖J-Jᵀ‖_F/‖J‖_F`、**`asym_max_entry = max |J_ij-J_ji|/(|J_ij|+|J_ji|)`**（捕捉高 Péclet 对流！）、`pattern_asym_ratio`；**2 种子 BFS 拓扑图维数 `d_eff = log(N)/log(diam)`**、`bfs_front_max/N`、`bfs_front_growth`（预测 2D vs 3D 填充爆炸！）；度统计（`deg_mean/std/max_ratio`）、零/负对角占比、对角非零缺失率 | `lu` vs `ldl` vs `cholesky` 硬门禁；`cg` vs `gmres/bicgstab`；Direct 填充代价 vs KSP；`isostructure` 奇异风险 | $O(\text{nnz})$ 扫描 + 轻量 BFS / 仅 `Allreduce` 标量 |
| **C. $J(x_0)$ 谱包络、病态与不定性代理** | 10 | Gershgorin 归一化上下界 `gersh_min_norm` / `gersh_max_norm`、`gersh_neg_frac`（直接指示不定性如 Allen-Cahn）、对角占优行占比 `dd_frac`、M-矩阵合规占比 `m_mat_frac`（AMG 甜点区）、对角线动态范围 $\log_{10}(\max|d_i|/\min|d_i|)$、行范数变异系数、8 步融合 Krylov/幂法粗估条件数 `est_cond_log` 与最小实部符号 | `amg` vs `ilu`；`TrustRegion`（不定/近奇异）vs `LineSearch`；是否需要强预条件 | $O(\text{nnz})$ + 8 次 SpMV（可选开关） |
| **D. 非线性强度、初值与成本比探针**（**AI4Nonlinear 核心差异化**） | 14 | 初始残差与步长尺度：`log10(‖F(x0)‖_2)`, `log10(‖F(x0)‖_∞)`, `log10(‖x0‖_2 + 1)`, **`x0_is_zero_flag`**（预警 $u_0=0$ 隐藏非对称陷阱！）, `log10(‖d_0‖/(‖x0‖+1))`（Jacobi 预估步长 $d_0=-D^{-1}F(x_0)$）, 梯度对齐度 $\log_{10}(\|J^T F\|/(\|J\|_F\|F\|))$；**1 次额外 $F$ 探针**（在 $x_p = x_0 + \varepsilon d_0$）：**微扰非线性曲率 `nl_curv_rel`** $= \frac{\|F(x_0+\varepsilon d_0)-(F(x_0)+\varepsilon J(x_0)d_0)\|}{\|\varepsilon J(x_0)d_0\|}$、**大步过冲比 `merit_ratio_macro`** $= \|F(x_0+\alpha d_0)\|/\|F(x_0)\|$（含 `probe_overflow_flag` 指数爆炸标志）；**装配成本遥测**：`t_eval_F_ms`, `t_eval_J_ms`, `t_eval_J / t_eval_F`, 预估 `t_eval_FJ / t_lin_est` | **`FullStep` vs `Backtrack` vs `MoreThuente` vs `TR_Dogleg`**；`ew1/ew2` 激进程度；权衡线搜索多次 $J$ 装配代价 | 1 次额外 `TargetFun` 调用 + 1 次 SpMV（若 `t_eval_F` 超预算可自动跳过并置缺失掩码） |

### 3.2 `master` 节点原型实测：特征开销与物理区分度验证

我们在 `Batch B` 中直接编译运行了 `NonlinearFeatV1` 核心原型（单线程未并行化，含 $J(x_0)$ 扫描 + 1 次探针 + BFS 维数）：

| 算例 | 规模 $N$ / `nnz` | 单次 $F+J$ 装配 | **特征提取 `feat_ms`** | 相对最快调优求解占比 | BFS 图维数 `d_eff` | 局部非线性曲率 `nl_curv` | 对角占优 `dd` | 对应真实最优策略 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `2D_Bratu_40k` | 40k / 199k | 2.34 ms | **3.42 ms** | 2.2% (vs default 0.5%) | **1.77** (2D) | `1.35e-08` (极弱) | 0.02 | `FullStep + KSP(cg+amg, ew2)` |
| `2D_Bratu_90k` | 90k / 449k | 5.15 ms | **7.02 ms** | 2.5% (vs default 0.4%) | **1.78** (2D) | `3.29e-09` (极弱) | 0.01 | `FullStep + KSP(cg+amg, ew2)` |
| `2D_pLap4.5_40k` | 40k / 199k | 8.88 ms | **5.80 ms** | **0.7%** (vs default 0.08%) | **1.77** (2D) | **`5.46e+01` (极强!)** | 0.89 | **`MoreThuente + SN(ldl+iso)`** |
| `2D_Burgers_40k` | 40k / 199k | 2.12 ms | **2.97 ms** | **0.5%** (vs default 0.2%) | **1.77** (2D) | `3.48e-04` (中强) | 0.51 | `FullStep + KSP(gmres+ilu, ew2)` |
| `2D_AllenCahn_40k` | 40k / 199k | 2.00 ms | **2.93 ms** | ~0.5% | **1.77** (2D) | `1.03e-05` (中等) | 0.02 | `MoreThuente + KSP(gmres+ilu, ew2)` |
| `3D_Bratu_27k` | 27k / 184k | 2.21 ms | **2.69 ms** | 3.9% (vs default 0.14%) | **2.28** (3D) | `8.83e-07` (弱) | 0.19 | `FullStep + KSP(gmres+ilu, ew2)` |
| `3D_Bratu_64k` | 64k / 438k | 3.65 ms | **5.37 ms** | 3.2% (vs default 0.07%) | **2.32** (3D) | `5.12e-07` (弱) | 0.14 | `FullStep + KSP(gmres+ilu, ew2)` |
| `3D_pLap4.0_27k` | 27k / 184k | 6.23 ms | **3.97 ms** | **1.3%** (vs default 0.02%) | **2.28** (3D) | **`2.27e-01` (强!)** | 0.87 | **`MoreThuente + KSP(gmres+ilu, ew2)`** |
| `3D_Burgers_27k` | 27k / 184k | 2.32 ms | **3.24 ms** | 2.1% (vs default 0.09%) | **2.28** (3D) | `3.34e-04` (中强) | 0.59 | `FullStep + KSP(bicgstab+ilu, ew2)` |

**关键特征工程发现（来自实测的自省修正）**：
- 原型中用 2 次 Rademacher SpMV 测 `2D_Burgers_40k` 的 `asym` 得到 `0.000`（因 $x_0$ 较小且网格细，$0.5 h u \ll \nu$ 使全局范数比很小，但在局部对流单元已显著非对称且随迭代放大）。因此正式版 `NonlinearFeatV1` 必须改为：**精确 CSR 转置扫描同时计算 `asym_frob` 与局部最大非对称比 `asym_max_entry`**，并结合下节 **Step-1 轨迹复核** 彻底杜绝 $x_0 = 0$ 隐藏非对称的误判！

---

## 4. `AI4Nonlinear` 架构设计与源码集成蓝图

### 4.1 整体数据流与“延迟触发 + 在线护栏”两阶段架构

与线性/特征值求解器最大的工程区别在于：**`NCSNonLinearSolver` 在调用 `Solve()` 后由回调动态生成 $F(x_0), J(x_0)$**。因此 AI 推理必须嵌入 `Solve()` 的首步装配之后、首步线性求解之前，且**复用首步 $(F(x_0), J(x_0))$** 不产生重复计算：

```mermaid
flowchart TD
    U["用户代码: SetTargetFun / SetJacobianFun / SetInitSol / SetAIHelper"] --> S["NCSNonLinearSolver::Solve()"]
    S --> E0["第 0 步装配: 评估 F(x0), J(x0) 并记录 t_eval_F, t_eval_J"]
    E0 --> G{"是否启用 AIHelper 且未锁定全部选项?"}
    G -- "否" --> L0["按用户/默认选项进入非线性迭代循环"]
    G -- "是" --> F1["NonLinearFeatureExtractor: 48 维 NonlinearFeatV1 (复用 F0/J0 + 可选 1 次 F 探针)"]
    F1 --> M["安全硬掩码过滤 (对称性 / 上三角存储 / 内存上限 / 奇异风险)"]
    M --> X["ModelPredictorXGB 批量推理 (36~48 组内外联合候选 PAR-2 + 失败风险)"]
    X --> P["三层选项优先级合并: Default < AI 推荐 < 用户显式 SetOption"]
    P --> OPT{"Phase 1.5 可选: 若选定 KSP/Direct 且规模较大"}
    OPT -- "委托子推荐器" --> SUB["复用 KspPcRecommender / DirectRecommender 精调子参数"]
    OPT -- "直接执行" --> L1["进入非线性迭代循环 (第 0 步直接复用已算好的 F0, J0)"]
    SUB --> L1
    L1 --> W["Phase 2 轻量在线 Watchdog (零 ML 开销)"]
    W --> W1["Step 1 复核: 若 J(x1) 破坏对称/结构 -> 切 ldl->lu, cg->gmres, 关 iso"]
    W --> W2["发散护栏: FullStep 残差暴涨 >10x -> 升级 Backtrack(20)/MoreThuente"]
    W --> W3["线搜索/直接法降级: MT 回溯过载 -> 收紧 ew2->default; iso 失败 -> 关 iso 重试"]
```

### 4.2 候选参数空间设计（36 ~ 48 组净化后的内外联合配置）

严格排除实证失效/崩溃算法（`LBFGS`、`Broyden`、`SteepestDescent`、`Richardson`、`Polynomial` 病态组合），围绕 **4 个高收益正交维度** 构建紧凑覆盖集（共 **36 组核心模板**，可扩展至 48 组）：

1. **外层全局化维度（4 档）**：
   - `O1: LineSearch + Newton + FullStep (step=1.0)` — 弱/中等非线性最快，零额外 $J$ 装配；
   - `O2: LineSearch + Newton + Backtrack (armijo, maxiter=20, minstep=1e-8, rho=0.5)` — 指数刚性/中等过冲稳健提速（如 `Diode2D` 34→6 步）；
   - `O3: LineSearch + Newton + MoreThuente` — 强非线性/高雷诺数救星（`pLap` 33→8 步、`Burgers nu=0.01` 唯一收敛）；
   - `O4: TrustRegion + Dogleg` — 对称不定/相变/奇异雅可比专项救星（`AllenCahn` 32→4 步、`PowellSing` 收敛）。
2. **内层线性求解器维度（6 档）**：
   - `I1: Supernodal (lu, isostructure=true)` — 通用 2D/小规模/非对称稳健基线；
   - `I2: Supernodal (ldl, isostructure=true)` — 对称完整 CSR 2D 直接法冠军（**掩码限制：仅对称矩阵可选**）；
   - `I3: KSP (cg + amg)` — 2D/3D 大规模 SPD 椭圆/扩散冠军（**掩码限制：仅对称正定/近正定可选**）；
   - `I4: KSP (gmres + amg)` — 3D 中度非对称/不定多网格方案；
   - `I5: KSP (gmres + ilu)` — 3D/强非对称/对流主导/不定最通用高速迭代法（`3D_Bratu_64k`, `3D_pLap_27k`, `2D_Burgers_40k` 冠军）；
   - `I6: KSP (bicgstab + ilu)` — 低内存非对称 3D 对流方案（`3D_Burgers_27k` 冠军）。
3. **非精确牛顿强迫项耦合维度（仅作用于 `I3..I6`）**：
   - `ew2`（`FullStep` 与部分 `Backtrack`/`MT` 组合主力，提速 1.5×~6.1×）；
   - `default`（专配 `MoreThuente` + 强非线性防线搜索回溯爆炸，见实测 2.2 节发现 2）。
4. **并行线程挡位（后处理或动作特征）**：
   - 按规模与图维数 `d_eff` 划分 `threads ∈ {1, min(4, T_max), T_max}`（或在离线/推理中把 `eff_threads` 作为候选动作维度之一，直接消除小 2D 网格 8 线程慢 3.85× 的悬崖！）。

**安全硬掩码矩阵（候选评分前强制执行，保证零误杀、零崩溃）**：
- `asym_max_entry > 1e-10 || asym_frob > 1e-10` ⇒ **屏蔽** `I2 (ldl)` 与 `I3 (cg+amg)`；
- `nnz_lower_ratio > 0` ⇒ **屏蔽** `cholesky`；
- `diag_zero_frac > 0.01 || gersh_min_norm < -0.5` ⇒ **屏蔽** `I3 (cg+amg)`，若存在零行/结构奇异则关闭 `isostructure`；
- `est_direct_mem_ratio > 0.7`（由 `N`, `nnz`, `d_eff` 估算直接法因子内存超过节点可用内存 70%）⇒ **屏蔽** `I1/I2 (Supernodal)`，防 OOM 崩溃；
- `x0_is_zero_flag == 1` ⇒ 若启用 Phase 2 Watchdog，在 Step 1 自动复核 $J(x_1)$ 对称性与模式变化。

### 4.3 与现有 `NCS::AI4SOLVER` 框架的对齐设计（增量文件清单）

完全复用 `NCS::AI4SOLVER` 现有架构（`NCSAIHelper`、`ModelPredictorXGB`、`ResourcesSelector`），遵循核心算法与薄适配解耦、严禁复用上游 `reserved[]` 字段的工程红线：

- **枚举与接口扩展**：
  - `NCSAIHelperType.h`：新增 `HelperType::NONLINEAR_RECOMMENDER = 3`（接续 `KSP_PC=0`, `DIRECT=1`, `EIGEN=2`）。
  - `NCSNonLinearSolver.h` / `NCSNonLinearSolverSafeABI.hpp`：新增 `SetAIHelper(std::shared_ptr<NCS::AI4SOLVER::NCSAIHelper<Scalar>>)` 与对应 C SafeABI 绑定函数（全新导出符号，不触碰已有保留字段）。
- **新增核心模块（与 `AI4Eigen` 同构）**：
  - `include/nonlinear_feature_extractor.hpp`（纯 C++17 头文件，实现 48 维 `NonlinearFeatV1` + 探针控制）；
  - `include/nonlinear_candidate_policy.hpp`（36~48 组候选定义、安全硬掩码、V1/V2 风险感知选优、三层选项合并）；
  - `NonLinearRecInterface<Scalar>` & `NonLinearRecommender<Scalar>`（对接 `ModelPredictorXGB`，采用 `48 维状态特征 + 10 维候选动作特征 = 58 维` 单批 2D 矩阵推理，延迟 `< 0.5 ms`）；
  - `src/ncs/ai4solver/resources/modelcontroller_nonlinear_config.json` 及配套 XGBoost 模型文件（分别支持 `double` 串行/多线程与 MPI 场景）。
- **吸收 `AI4KSP` / `AI4Eigen` 的 5 项架构加固**：
  1. **三层选项优先级**：`默认值 < AI 推荐值 < 用户显式 SetOption`，用户锁定任意维度（如强制指定 `--nls_linear_solver_type KSP`）时，AI 仅在匹配该约束的候选子集内选优；
  2. **双头风险感知目标（V2）**：主模型预测 `log1p(t_solve)`，辅助分类模型预测失败/发散概率 $p_{\text{fail}}$，选优得分 $S(c) = \hat{t}(c) \cdot (1 + \beta \cdot \hat{p}_{\text{fail}}(c))$，避免为了追求极限速度而选到边缘发散配置；
  3. **探针预算熔断**：仅当首步装配 `t_eval_F < 50 ms`（或总预估耗时占比 < 2%）时执行 1 次方向探针；极昂贵黑盒物理回调自动跳过探针并使用 XGBoost 原生 `NaN` 缺失分支；
  4. **MPI 分布式同步**：集中式输入由 rank 0 提取特征并广播推荐结果；纯分布式输入（`SpDodMatrixMpi`）通过轻量 `MPI_Allreduce` 聚合行级统计、对称度抽样与分布式 BFS 层级宽度，保持全 rank 决策严格一致；
  5. **历史缓存键增强**：若启用 `--use_history`，缓存键必须包含 `(结构哈希, 数值摘要, x0 哈希, tol, threads, mpi_ranks)`，避免同一网格不同载荷步/不同初值串用过期推荐。

---

## 5. 分阶段开发规划与内部大规模实验计划

### 5.1 三阶段开发里程碑（Roadmap）

```mermaid
flowchart LR
    P0["M0: 内部核实与基线修复 (1-2周)"] --> P1["M1: AI4Nonlinear Phase-1 MVP (4-6周)"]
    P1 --> P2["M2: 集群大规模采数、训练与消融 (3-4周)"]
    P2 --> P3["M3: Phase-2 在线 Watchdog 与子推荐器联动 (4周)"]
```

- **M0（前置核实与基线排雷，1~2 周）**：与内部 CNLS 团队逐项确认评审清单中的 8 项 P0 行为（重点：`Backtrack` 回溯失败回退语义、线搜索是否可免重复算 `J`、`ew1/ew2` 的 `gamma/alpha` 生效性、`--nls_linear_intelligent_choice` 源码逻辑、MPI 集中/分布式输入约定）。
- **M1（Phase-1 独立纯头文件核心 + 离线工具链，4~6 周）**：
  - 在 `AI4Solver` 仓库落地 `include/nonlinear_feature_extractor.hpp`、`include/nonlinear_candidate_policy.hpp`、单元测试与离线采数/训练/评分脚本（严格遵循 C++17 `-O2 -Wall -Wextra -Werror` 与零硬编码路径规范）；
  - 内部侧完成 `NCSNonLinearSolver::SetAIHelper` 与首步装配后拦截点集成。
- **M2（内部大规模集群实验与模型交付，3~4 周）**：按 5.2 节规程在内部多物理场非线性算例库上完成采数、三层门禁清洗、`GroupKFold` 训练与 6 项必做消融，达标后冻结 Phase-1 模型入库。
- **M3（Phase-2 轨迹自适应与生态联动，4 周）**：
  - 实现零 ML 开销在线 Watchdog（Step-1 对称/结构复核 + 发散升级全局化 + `isostructure` 故障回退 + `MoreThuente` 回溯过载收紧 KSP）；
  - 对大规模 `N > 100k` 算例打通与现有 `KspPcRecommender`（AMG 细粒度参数）及 `DirectRecommender` 的两级委托，避免候选空间组合爆炸。

### 5.2 内部大规模集群实验与验收计划

#### （1）大规模非线性基准语料构建（防泄漏按“物理模型/网格家族”分组）
建议内部构建 **≥ 250 ~ 500 个真实工业与经典非线性算例**（覆盖 2D/3D、`N = 5k ~ 5M+`、不同载荷步/初值扰动与并行核数）：
- **结构力学/大变形超弹性（FEM）**：对称正定与屈曲近奇异/不定雅可比（测试 `ldl`/`cg+amg` vs `TR_Dogleg`）；
- **流体 CFD / 传热 / 对流-扩散（Navier-Stokes / Burgers / Driven Cavity）**：高雷诺数强非对称雅可比（测试 `gmres/bicgstab+ilu/amg` + `MoreThuente`/`Backtrack`）；
- **电路仿真 EDA / 半导体器件（SPICE / 漂移-扩散）**：指数刚性、超高动态范围对角、局部极陡梯度（测试 `Backtrack(maxiter=20)` / `MoreThuente` + `Direct` 符号复用）；
- **多物理场耦合 / 相场 / 反应-扩散（Allen-Cahn / Cahn-Hilliard / Bratu / 电池热-电耦合）**：多分支拐点、不定雅可比与强非线性（测试内外联合耦合与 Watchdog）。
- **防泄漏原则**：同一物理模型/几何网格的不同载荷步、不同 $\lambda/\text{Re}$ 参数或不同网格加密层级**必须归入同一 Group**，采用 **5-Fold `GroupKFold`** 评估跨算例泛化能力，严禁随机样本切分。

#### （2）离线真值采集规程与三层严苛清洗门禁
在内部集群上对每个算例跑完 36 组净化候选（单次限时 `T_max = 120s ~ 300s`，内存限额按节点设置，快算例重复 3 次取中位数），每条样本必须通过 **3 层门禁** 才标记为“成功”：
1. **L1 进程与状态门禁**：退出码 `0`、无 OOM/SIGABRT、`SolveStateEnum ∈ {Success(0), Converged(3)}`；
2. **L2 外部真实残差门禁**：独立重新调用 `TargetFun(x*)`，核验 `x*` 与 `F(x*)` 均无 `NaN`/`Inf`，且 $\|F(x^*)\|_2 \le 10 \cdot \text{tol}$ 或满足相对残差判据（杜绝局部极小假收敛或 `lu` 误收上三角等异常）；
3. **L3 物理合理性与分支一致性门禁**：对多解算例（如 Bratu/Freudenstein-Roth），记录解范数 $\|x^*\|_2$ 与目标分支参考解核对，防止错误收敛到非物理分支却被记为快速胜利。
- 失败/超时样本记为删失惩罚 **PAR-2 = $2 \cdot T_{\max}$**，同时作为辅助失败分类器的正样本。

#### （3）核心 KPI 验收指标与 6 项必做消融

| 验收维度 | 核心指标 | Phase-1 上线 Go/No-Go 建议门槛 |
|---|---|---|
| **鲁棒性（首要）** | 收敛成功率（通过 L1+L2 门禁） | ≥ 默认配置 +15 pp，且 ≥ 最强单一静态配置（SBS）；**因 AI 选错对称性/崩溃引发的回归 = 0** |
| **端到端性能** | 含 AI 开销（特征+探针+推理）的 PAR-2 几何平均加速比 | 相对默认 ≥ **3.0×**（3D 算例 ≥ **8.0×**）；相对最强同核 SBS ≥ **1.35×** |
| **智能价值** | VBS–SBS 差距闭合率 | ≥ **50%**（证明 AI 真正学会了问题自适应，而非退化为常数 SBS） |
| **尾部风险** | P90 遗憾比（`t_AI / t_VBS`） & 严重退化率（比默认慢 >2×） | P90 遗憾比 ≤ **1.5×**；严重退化率 ≤ **2%** |
| **自身开销** | 特征 + 探针 + XGBoost 推理耗时占比 | 中位数 ≤ **2%**，P95 ≤ **5%** |

**6 项必做消融实验（评审自证价值）**：
1. **外层-内层联合建模 vs 两步独立推荐**：验证联合 EPM 能否避免 `MT + KSP_gmres_ilu_ew2` 类负耦合；
2. **非线性探针特征（Group D）消融**：对比仅用 $J(x_0)$ 静态特征 vs 加入 `nl_curv`/`merit_ratio`/`t_eval` 探针后的收敛率与 PAR-2 提升；
3. **拓扑维数 `d_eff` 与精确对称特征消融**：对比 `NonlinearFeatV1 (48 维)` vs 复用旧 `FeatureExtractorAmg (325 维)` 的特征耗时与跨 2D/3D 泛化精度；
4. **安全硬掩码消融**：量化掩码对非对称 `ldl`/`cg` 发散率与上三角 `cholesky` 失败率的归零效果；
5. **风险感知目标（V2）vs 纯回归（V1）**：评估在高难度非凸算例上的尾部发散率与 PAR-2 改善；
6. **Phase-2 Watchdog 增量消融**：专门在 $x_0 = 0$ 隐藏非对称算例（Burgers/NS）与强刚性算例上验证 Step-1 对称复核与发散自动升级的兜底价值。
