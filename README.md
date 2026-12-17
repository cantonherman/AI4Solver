# AI4Solver

NCSolver AI 辅助参数推荐（AI4SOLVER / AI4Eigen / AI4Nonlinear）调研、特征工程研究、C++17 核心策略原型、集群离线采数/训练评测流水线与评审报告存档仓库。

## 目录结构

- `include/`（核心纯头文件，C++17 零外部依赖，通过 `-O2 -Wall -Wextra -Werror` 含/不含 OpenMP 双编译检查）
  - `eigen_feature_extractor.hpp`：`EigenFeatV2` 紧凑特征提取器（40 维核心 $A$ + 10 维 $B$/谱笔特征，机器精度级置换不变、比旧 325 维快 3×–35×）。
  - `eigen_candidate_policy.hpp`：48 组尺度不变 GCG 候选模板、动态比例物化与合法性钳制、Issue #1 安全硬掩码、V1/V2 风险感知选优及三层选项优先级合并。
  - `eigen_b_generator.hpp`：8 类物理机理驱动的广义质量矩阵 $B$ 生成器（`B1..B7` 边单元组装严格数学 SPD 保证 + `B8` 屈曲对称不定压测，零原子锁 OpenMP 并行且跨线程数比特级确定）。
- `datasets/`（基于官方 SuiteSparse `ssstats.csv` 2,904 矩阵全量审计筛选）
  - `suitesparse_hep_manifest.tsv`：174 个精选实对称矩阵（120 个独立物理家族、`4.8k → 4.15M` 维、108 SPD + 66 工业不定），含 `train_cv` / `ood_holdout` / `stress_kkt` 切分与分层合成 $B$ 配额。
  - `suitesparse_native_ghep_pairs.tsv`：27 对原生 SuiteSparse 真实 `(A, B)` 矩阵对（20 对严格 SPD-$B$ Sim-to-Real 黄金留出集 + 7 对半定/无质量转动 DOF 压力对）。
- `tests/`
  - `test_eigen_core.cpp`：特征置换不变性、奇异/不定数值卫生、64 位索引模板、安全掩码、三层合并，以及全部 `B1..B7` 稠密 Cholesky 严格 SPD 证明与跨线程确定性单元测试。
- `tools/`（无硬编码路径，全部支持 CLI / 环境变量与 `"名称 路径"` 矩阵清单）
  - `extract_eigen_features.cpp`：独立特征提取 CLI 工具。
  - `generate_eigen_b_matrix.cpp`：独立 C++17+OpenMP 合成 $B$ 矩阵生成与 Lanczos 审计 CLI（单次读盘多原型批量导出）。
  - `prepare_suitesparse_corpus.py`：纯标准库 SuiteSparse 语料准备脚本（下载脚本生成、Slurm 分片批量合成 $B$、以及 Sim-to-Real `EigenFeatV2` Group-D 覆盖度审计）。
  - `gcg_candidates.py`：与 C++ 严格对齐的 48 组候选定义与 `modelcontroller` JSON 导出器。
  - `collect_gcg_dataset.py`：支持 Slurm 分片与断点续跑的离线采数器，内置三层清洗门禁（状态+RSS / 原始残差 / `KrylovSchur` 或 Courant-Fischer 包络谱防漏根）与崩溃现场日志存档。
  - `train_epm_xgb.py`：矩阵家族防泄漏 `GroupKFold` 训练器（支持 `xgboost` 与零依赖 `pure_gbdt` 回退），自动导出 `NCS::AI4SOLVER` 同构 JSON/模型与多组消融结果。
  - `eval_epm_report.py`：自动生成 `Default` / `SBS` / `AI4Eigen (V1 & V2)` / `VBS` 的 Go/No-Go 指标记分卡。
- `docs/`
  - `reports/ai4eigen_design_and_experiment_plan.md`：AI4Eigen 完整技术方案、小规模实证与内部大规模实验计划（已同步 Issue #1 第一轮源码核实修正）。
  - `reports/ai4eigen_feature_engineering_study.md`：`EigenFeatV2` 特征工程研究与 21 矩阵实证报告。
  - `reports/ai4eigen_suitesparse_corpus_and_b_generation_plan.md`：SuiteSparse 精选矩阵清单、8 类物理合成 $B$ 策略、Sim-to-Real 验证协议与集群运行指南。
  - `reports/ai4eigen_internal_review_and_discussion.md`：面向内部团队的核实与讨论议题清单。
  - `reports/issue1_round1_reply_draft.md`：GitHub Issue #1 第一轮答复回执草稿。
  - `reports/ai4nonlinear_design_and_development_plan.md`：AI4Nonlinear 完整技术调研、小规模实证（21 组多物理场/2D-3D PDE）、特征工程与分阶段开发规划。
  - `reports/ai4nonlinear_internal_review_and_discussion.md`：面向内部 Nonlinear 与 AI4SOLVER 团队的待核实问题（8 项 P0 行为）与架构讨论清单。
  - `evidence/`：`parabolic_fem` 与 `rail_20209` 的 `GCG direct` 原始失败日志存档。

## 快速上手（Linux / 集群环境）

```bash
# 1. 编译 C++17 核心特征提取器、B 矩阵生成器与单元测试（严格无告警）
make strict-check

# 2. 准备 SuiteSparse 精选语料并批量生成 8 类物理合成 B 矩阵（支持 Slurm 分片与断点续跑）
python3 tools/prepare_suitesparse_corpus.py download-script --out-script download_suitesparse.sh
python3 tools/prepare_suitesparse_corpus.py generate-b \
  --suitesparse-dir /path/to/SuiteSparse \
  --gen-bin build/generate_eigen_b_matrix \
  --out-dir corpus_out --threads 16 --gzip --resume

# 3. 离线采数 + 特征提取 + 三层门禁清洗（零硬编码，支持 "name path [path_b]" 清单）
export NCS_ROOT=/path/to/NCSolver
export NCS_LICENSE_PATH=/path/to/NCS.lic
python3 tools/collect_gcg_dataset.py \
  --manifest corpus_out/manifest_ghep_synth_train.tsv \
  --feat-bin build/extract_eigen_features \
  --out-dir runs_out \
  --mode ghep_full48 \
  --nevs 10,50,100 \
  --mpi-launcher srun --mpi-extra-args "" --mpi-ranks 8 --omp-threads 8 \
  --tol 1e-6 --abs-tol 1e-12 --timeout 180 --repeats-fast 3 --resume

# 4. 矩阵家族 GroupKFold 训练 + 消融 + 导出 NCS::AI4SOLVER 配置/模型
python3 tools/train_epm_xgb.py \
  --runs runs_out/runs.jsonl \
  --features runs_out/features.tsv \
  --out-dir model_out --tag ghep --folds 5 --run-ablations

# 5. 生成 Go/No-Go 评测记分卡与 Sim-to-Real 特征包络覆盖审计
python3 tools/eval_epm_report.py \
  --predictions model_out/cv_predictions.jsonl \
  --out-md model_out/scorecard.md --out-json model_out/scorecard.json
python3 tools/prepare_suitesparse_corpus.py audit-coverage \
  --synth-features runs_out/features.tsv --real-features native_ghep_features.tsv
```
