# AI4Solver

NCSolver AI 辅助参数推荐（AI4SOLVER / AI4Eigen）调研、特征工程研究、技术方案、实验记录与评审报告存档仓库。

## 目录结构

- `docs/reports/`
  - `ai4eigen_design_and_experiment_plan.md`：AI4Eigen 完整技术方案、小规模实证验证与内部大规模实验计划（存档版）。
  - `ai4eigen_internal_review_and_discussion.md`：面向内部团队的核实事项与讨论议题清单（不含具体操作方案）。
  - `ai4eigen_feature_engineering_study.md`：面向 Eigen 参数推理的新一代紧凑特征体系（`EigenFeatV2`）研究与 21 矩阵实证报告。
- `include/`
  - `eigen_feature_extractor.hpp`：独立纯头文件 C++17+OpenMP 原型实现（40 维核心 $A$ 特征 + 10 维 $B$/谱笔特征，零第三方依赖）。
