# AI4Solver

NCSolver AI 辅助参数推荐（AI4SOLVER / AI4Eigen / AI4Nonlinear）调研、特征工程研究、C++17 核心策略原型、集群离线采数/训练评测流水线与评审报告存档仓库。

## 目录结构

- `include/`（核心纯头文件，C++17 零外部依赖，通过 `-O2 -Wall -Wextra -Werror` 含/不含 OpenMP 双编译检查）
  - `eigen_feature_extractor.hpp`：`EigenFeatV2` 紧凑特征提取器（40 维核心 $A$ + 10 维 $B$/谱笔特征，机器精度级置换不变、比旧 325 维快 3×–35×）。
  - `eigen_candidate_policy.hpp`：48 组尺度不变 GCG 候选模板、动态比例物化与合法性钳制、Issue #1 安全硬掩码、V1/V2 风险感知选优及三层选项优先级合并。
- `tests/`
  - `test_eigen_core.cpp`：特征置换不变性、奇异/不定数值卫生、64 位索引模板、安全掩码与三层合并单元测试。
- `tools/`（无硬编码路径，全部支持 CLI / 环境变量与 `"名称 路径"` 矩阵清单）
  - `extract_eigen_features.cpp`：独立特征提取 CLI 工具。
  - `gcg_candidates.py`：与 C++ 严格对齐的 48 组候选定义与 `modelcontroller` JSON 导出器。
  - `collect_gcg_dataset.py`：支持 Slurm 分片与断点续跑的离线采数器，内置三层清洗门禁（状态+RSS / 原始残差 / `KrylovSchur` 或 Courant-Fischer 包络谱防漏根）与崩溃现场日志存档。
  - `train_epm_xgb.py`：矩阵家族防泄漏 `GroupKFold` 训练器（支持 `xgboost` 与零依赖 `pure_gbdt` 回退），自动导出 `NCS::AI4SOLVER` 同构 JSON/模型与多组消融结果。
  - `eval_epm_report.py`：自动生成 `Default` / `SBS` / `AI4Eigen (V1 & V2)` / `VBS` 的 Go/No-Go 指标记分卡。
- `docs/`
  - `reports/ai4eigen_design_and_experiment_plan.md`：AI4Eigen 完整技术方案、小规模实证与内部大规模实验计划（已同步 Issue #1 第一轮源码核实修正）。
  - `reports/ai4eigen_feature_engineering_study.md`：`EigenFeatV2` 特征工程研究与 21 矩阵实证报告。
  - `reports/ai4eigen_internal_review_and_discussion.md`：面向内部团队的核实与讨论议题清单。
  - `reports/issue1_round1_reply_draft.md`：GitHub Issue #1 第一轮答复回执草稿。
  - `reports/ai4nonlinear_design_and_development_plan.md`：AI4Nonlinear 完整技术调研、小规模实证（21 组多物理场/2D-3D PDE）、特征工程与分阶段开发规划。
  - `reports/ai4nonlinear_internal_review_and_discussion.md`：面向内部 Nonlinear 与 AI4SOLVER 团队的待核实问题（8 项 P0 行为）与架构讨论清单。
  - `evidence/`：`parabolic_fem` 与 `rail_20209` 的 `GCG direct` 原始失败日志存档。

## 快速上手（Linux / 集群环境）

```bash
# 1. 编译 C++17 核心特征提取器与单元测试（严格无告警）
make strict-check

# 2. 离线采数 + 特征提取 + 三层门禁清洗（零硬编码，支持 "name path" 矩阵清单）
export NCS_ROOT=/path/to/NCSolver
export NCS_LICENSE_PATH=/path/to/NCS.lic
python3 tools/collect_gcg_dataset.py \
  --manifest matrices.txt \
  --feat-bin build/extract_eigen_features \
  --out-dir runs_out \
  --mode hep_prefix24 \
  --nevs 10,50,100 \
  --mpi-launcher srun --mpi-extra-args "" --mpi-ranks 8 --omp-threads 8 \
  --tol 1e-6 --abs-tol 1e-12 --timeout 180 --repeats-fast 3 --resume

# 3. 矩阵家族 GroupKFold 训练 + 消融 + 导出 NCS::AI4SOLVER 配置/模型
python3 tools/train_epm_xgb.py \
  --runs runs_out/runs.jsonl \
  --features runs_out/features.tsv \
  --out-dir model_out --tag hep --folds 5 --run-ablations

# 4. 生成 Go/No-Go 评测记分卡
python3 tools/eval_epm_report.py \
  --predictions model_out/cv_predictions.jsonl \
  --out-md model_out/scorecard.md --out-json model_out/scorecard.json
```
