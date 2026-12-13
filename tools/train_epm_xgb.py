#!/usr/bin/env python3
"""EPM Training, GroupKFold Cross-Validation, Ablation & NCS::AI4SOLVER Artifact Exporter.

Supports:
  - Backend 'xgboost' (recommended on internal cluster; exports NCS::AI4SOLVER-compatible
    xgb_regr_eigen_gcg_*.model, xgb_regr_eigen_gcg_*_config.json, modelcontroller_*_config.json)
  - Backend 'pure_gbdt' (zero-dependency pure-Python CART-GBDT fallback for smoke validation)
  - Strict Matrix-Family GroupKFold (zero leakage across same-family matrices or multiple nevs)
  - V1 single-head censored log10(PAR-2) regression + V2 risk-aware P_valid classifier
  - Automated ablations (Feature groups A / A+B / A+C / Full, Dirty vs 3-Tier Gated labels, V1 vs V2)
"""

import argparse
import json
import math
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gcg_candidates import build_candidates_48, export_modelcontroller_json

ACTION_FEATURES = [
    "compw_method", "diag_scale", "block_ratio", "init_mult", "max_mult", "cg_iter", "cg_shift",
]
TASK_FEATURES = [
    "is_ghep", "log10_nev", "nev_over_N", "log10_tol", "log10_abs_tol",
    "mpi_ranks", "omp_threads", "mem_limit_gb",
]


def load_features_tsv(path: str) -> Tuple[List[str], Dict[str, Dict[str, float]], Dict[str, float]]:
    feat_names: List[str] = []
    feats: Dict[str, Dict[str, float]] = {}
    extract_sec: Dict[str, float] = {}
    with open(path, "r", encoding="utf-8") as f:
        hdr = f.readline().strip().split("\t")
        feat_names = hdr[4:]
        for ln in f:
            if not ln.strip():
                continue
            cols = ln.strip().split("\t")
            nm = cols[0]
            extract_sec[nm] = float(cols[3]) / 1000.0
            feats[nm] = {feat_names[i]: float(cols[4 + i]) for i in range(len(feat_names))}
    return feat_names, feats, extract_sec


def load_runs_jsonl(paths: List[str]) -> List[Dict]:
    rows: List[Dict] = []
    for p in paths:
        with open(p, "r", encoding="utf-8") as f:
            for ln in f:
                if ln.strip():
                    rows.append(json.loads(ln))
    return rows


def build_feature_row(rec: Dict, mat_feats: Dict[str, float], mat_feat_cols: List[str], include_task: bool = True) -> List[float]:
    compw_enc = 1.0 if rec["compw_method"] == "direct" else 0.0
    row = [
        compw_enc,
        float(rec["diag_scale"]),
        float(rec["block_ratio"]),
        float(rec["init_mult"]),
        float(rec["max_mult"]),
        float(rec["cg_iter"]),
        float(rec["cg_shift"]),
    ]
    for col in mat_feat_cols:
        row.append(float(mat_feats.get(col, 0.0)))
    if include_task:
        dim = max(1, int(rec.get("dim", 1)))
        nev = max(1, int(rec.get("nev", 1)))
        row.extend([
            1.0 if rec.get("ptype") == "ghep" else 0.0,
            math.log10(nev),
            float(nev) / float(dim),
            math.log10(max(float(rec.get("tol", 1e-6)), 1e-16)),
            math.log10(max(float(rec.get("abs_tol", 1e-12)), 1e-20)),
            float(rec.get("mpi_ranks", 1)),
            float(rec.get("omp_threads", 1)),
            float(rec.get("mem_limit_gb", 64.0)),
        ])
    return row


def make_group_folds(records: List[Dict], n_folds: int) -> List[Tuple[List[int], List[int]]]:
    """Deterministic Matrix-Family GroupKFold (or Leave-One-Family-Out if families <= n_folds)."""
    fam_to_idxs: Dict[str, List[int]] = defaultdict(list)
    for i, r in enumerate(records):
        fam_to_idxs[r.get("family", r["matrix"])].append(i)
    fams = sorted(fam_to_idxs.keys())
    k = min(max(2, n_folds), len(fams))
    fold_fams: List[List[str]] = [[] for _ in range(k)]
    for idx, fm in enumerate(fams):
        fold_fams[idx % k].append(fm)
    folds = []
    for f in range(k):
        val_set = set(fold_fams[f])
        val_idx = [i for fm in val_set for i in fam_to_idxs[fm]]
        tr_idx = [i for fm in fams if fm not in val_set for i in fam_to_idxs[fm]]
        if tr_idx and val_idx:
            folds.append((tr_idx, val_idx))
    return folds


# ---------------- Pure-Python GBDT Fallback (Zero External Dependencies) ----------------
def _fit_tree_d2(X: List[List[float]], y: List[float], min_leaf: int = 3):
    def best_split(idxs):
        n = len(idxs)
        if n < 2 * min_leaf:
            return None
        tot = sum(y[i] for i in idxs)
        tot2 = sum(y[i] * y[i] for i in idxs)
        base_sse = tot2 - (tot * tot) / n
        best_gain = 1e-9
        best = None
        d = len(X[0])
        for col in range(d):
            pairs = sorted((X[i][col], y[i], i) for i in idxs)
            ls = 0.0
            lc = 0
            for k in range(n - 1):
                v, yi, _ = pairs[k]
                ls += yi
                lc += 1
                if v == pairs[k + 1][0]:
                    continue
                rc = n - lc
                if lc < min_leaf or rc < min_leaf:
                    continue
                rs = tot - ls
                sse = tot2 - (ls * ls) / lc - (rs * rs) / rc
                gain = base_sse - sse
                if gain > best_gain:
                    best_gain = gain
                    best = (col, 0.5 * (v + pairs[k + 1][0]), [p[2] for p in pairs[:lc]], [p[2] for p in pairs[lc:]])
        return best

    def build(idxs, depth):
        mean = sum(y[i] for i in idxs) / len(idxs)
        if depth == 0:
            return ("leaf", mean)
        sp = best_split(idxs)
        if sp is None:
            return ("leaf", mean)
        col, thr, li, ri = sp
        return ("node", col, thr, build(li, depth - 1), build(ri, depth - 1))

    return build(list(range(len(X))), 2)


def _pred_tree(node, x: List[float]) -> float:
    while node[0] == "node":
        node = node[3] if x[node[1]] <= node[2] else node[4]
    return node[1]


class PureGBDTRegressor:
    def __init__(self, n_trees: int = 40, lr: float = 0.12, min_leaf: int = 3):
        self.n_trees = n_trees
        self.lr = lr
        self.min_leaf = min_leaf
        self.base = 0.0
        self.trees = []

    def fit(self, X: List[List[float]], y: List[float]):
        self.base = sum(y) / max(1, len(y))
        preds = [self.base] * len(y)
        self.trees = []
        for _ in range(self.n_trees):
            resid = [y[i] - preds[i] for i in range(len(y))]
            t = _fit_tree_d2(X, resid, self.min_leaf)
            self.trees.append(t)
            for i in range(len(y)):
                preds[i] += self.lr * _pred_tree(t, X[i])
        return self

    def predict(self, X: List[List[float]]) -> List[float]:
        return [self.base + sum(self.lr * _pred_tree(t, x) for t in self.trees) for x in X]


class PureGBDTClassifier:
    """Simple log-loss GBDT binary classifier for V2 P_valid head."""
    def __init__(self, n_trees: int = 30, lr: float = 0.15, min_leaf: int = 3):
        self.n_trees = n_trees
        self.lr = lr
        self.min_leaf = min_leaf
        self.base = 0.0
        self.trees = []

    @staticmethod
    def _sig(z: float) -> float:
        z = max(-20.0, min(20.0, z))
        return 1.0 / (1.0 + math.exp(-z))

    def fit(self, X: List[List[float]], y: List[int]):
        p0 = max(1e-3, min(1.0 - 1e-3, sum(y) / max(1, len(y))))
        self.base = math.log(p0 / (1.0 - p0))
        logits = [self.base] * len(y)
        self.trees = []
        for _ in range(self.n_trees):
            grad = [y[i] - self._sig(logits[i]) for i in range(len(y))]
            t = _fit_tree_d2(X, grad, self.min_leaf)
            self.trees.append(t)
            for i in range(len(y)):
                logits[i] += self.lr * _pred_tree(t, X[i])
        return self

    def predict_proba(self, X: List[List[float]]) -> List[float]:
        return [self._sig(self.base + sum(self.lr * _pred_tree(t, x) for t in self.trees)) for x in X]


# ---------------- Unified Trainer (XGBoost or PureGBDT) ----------------
def fit_and_predict(backend: str, X_tr, y_tr, z_tr, X_val, params: Dict) -> Tuple[List[float], List[float], object, object]:
    if backend == "xgboost":
        import numpy as np
        import xgboost as xgb

        dtr = xgb.DMatrix(np.asarray(X_tr, dtype=np.float32), label=np.asarray(y_tr, dtype=np.float32))
        dva = xgb.DMatrix(np.asarray(X_val, dtype=np.float32))
        reg_params = {
            "objective": params.get("objective", "reg:squarederror"),
            "max_depth": params.get("max_depth", 6),
            "min_child_weight": params.get("min_child_weight", 5),
            "subsample": params.get("subsample", 0.8),
            "colsample_bytree": params.get("colsample_bytree", 0.7),
            "learning_rate": params.get("learning_rate", 0.05),
            "reg_lambda": params.get("reg_lambda", 5.0),
            "nthread": params.get("nthread", 8),
            "seed": 42,
        }
        bst_reg = xgb.train(reg_params, dtr, num_boost_round=params.get("num_rounds", 200))
        pred_reg = bst_reg.predict(dva).tolist()

        dtr_c = xgb.DMatrix(np.asarray(X_tr, dtype=np.float32), label=np.asarray(z_tr, dtype=np.float32))
        clf_params = dict(reg_params)
        clf_params["objective"] = "binary:logistic"
        bst_clf = xgb.train(clf_params, dtr_c, num_boost_round=params.get("num_rounds_clf", 120))
        pred_prob = bst_clf.predict(dva).tolist()
        return pred_reg, pred_prob, bst_reg, bst_clf

    reg = PureGBDTRegressor(n_trees=params.get("pure_trees", 40), lr=0.12).fit(X_tr, y_tr)
    clf = PureGBDTClassifier(n_trees=params.get("pure_trees_clf", 30), lr=0.15).fit(X_tr, z_tr)
    return reg.predict(X_val), clf.predict_proba(X_val), reg, clf


def score_cv_par2(records: List[Dict], pred_map: Dict[int, Tuple[float, float]], use_v2: bool, min_prob: float) -> Dict:
    """Compute mean PAR-2, strict convergence rate, and missed-mode rate across (matrix, ptype, nev) groups."""
    groups: Dict[Tuple, List[int]] = defaultdict(list)
    for i in pred_map:
        r = records[i]
        groups[(r["matrix"], r["ptype"], int(r["nev"]))].append(i)

    par2_list = []
    conv_cnt = 0
    miss_cnt = 0
    for gkey, idxs in groups.items():
        if not use_v2:
            pick_i = min(idxs, key=lambda i: pred_map[i][0])
        else:
            valid = [i for i in idxs if pred_map[i][1] >= min_prob]
            if valid:
                def exp_cost(i):
                    p = pred_map[i][1]
                    t_hat = 10.0 ** max(-4.0, min(6.0, pred_map[i][0]))
                    pen = 2.0 * float(records[i]["timeout_sec"])
                    return p * t_hat + (1.0 - p) * pen
                pick_i = min(valid, key=exp_cost)
            else:
                pick_i = max(idxs, key=lambda i: pred_map[i][1])
        r = records[pick_i]
        par2_list.append(float(r["par2_sec"]))
        conv_cnt += int(bool(r["strict_pass"]))
        miss_cnt += int(bool(r["gate1_status_rss"] and not r["gate3_no_missed_modes"]))
    n = max(1, len(groups))
    return {
        "n_groups": len(groups),
        "mean_par2": round(sum(par2_list) / n, 4),
        "conv_rate": round(100.0 * conv_cnt / n, 2),
        "missed_mode_rate": round(100.0 * miss_cnt / n, 2),
    }


def export_ncs_xgb_config(feature_list: List[str], cands: List[Dict], out_path: str) -> None:
    """Export exact NCS::AI4SOLVER ModelPredictorXGB JSON schema (aligned with DirectRecommender)."""
    class_maps: Dict[str, object] = {"candidate_ids": [c["id"] for c in cands]}
    for c in cands:
        class_maps[str(c["id"])] = {
            "compw_method": c["compw_method"],
            "diag_scale": int(c["diag_scale"]),
            "block_ratio": c["block_ratio"],
            "init_mult": c["init_mult"],
            "max_mult": c["max_mult"],
            "cg_iter": c["cg_iter"],
            "cg_shift": c["cg_shift"],
        }
    cfg = {
        "class": {str(c["id"]): c["name"] for c in cands},
        "featureList": feature_list,
        "model": {
            "input": {"0": [len(feature_list)]},
            "training": False,
            "type": 0,
            "iteration_begin": 0,
            "iteration_end": 0,
            "strict_shape": False,
            "class_maps": class_maps,
            "cat_encodings": {"compw_method": {"bcg": 0, "direct": 1}},
            "cat_features": ACTION_FEATURES,
        },
    }
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)


def main() -> int:
    ap = argparse.ArgumentParser(description="Train AI4Eigen EPM (XGBoost or pure GBDT) with GroupKFold CV & ablations.")
    ap.add_argument("--runs", required=True, nargs="+", help="One or more runs.jsonl files from collect_gcg_dataset.py")
    ap.add_argument("--features", required=True, help="features.tsv produced by extract_eigen_features")
    ap.add_argument("--out-dir", required=True, help="Output directory for predictions, ablations, and NCS model configs")
    ap.add_argument("--tag", default="hep", help="Artifact naming tag, e.g. 'hep' or 'ghep'")
    ap.add_argument("--backend", default="auto", choices=["auto", "xgboost", "pure_gbdt"])
    ap.add_argument("--folds", type=int, default=5, help="Number of Matrix-Family GroupKFold splits")
    ap.add_argument("--penalty-mult", type=float, default=2.0, help="Censored failure multiplier (default 2.0 = PAR-2)")
    ap.add_argument("--v2-min-prob", type=float, default=0.85, help="V2 feasibility probability floor")
    ap.add_argument("--run-ablations", action="store_true", help="Run feature-group, dirty-label, and V1-vs-V2 ablations")
    args = ap.parse_args()

    backend = args.backend
    if backend == "auto":
        try:
            import xgboost  # noqa: F401
            backend = "xgboost"
        except Exception:
            backend = "pure_gbdt"
    print(f"[INFO] Using backend: {backend}", flush=True)

    feat_names, feats_db, extract_sec = load_features_tsv(args.features)
    all_runs = load_runs_jsonl(args.runs)
    records = [r for r in all_runs if r["matrix"] in feats_db]
    if not records:
        sys.stderr.write("[ERROR] No matching records between runs.jsonl and features.tsv\n")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds = make_group_folds(records, args.folds)
    print(f"[INFO] Loaded {len(records)} runs across {len(set(r['matrix'] for r in records))} matrices ({len(folds)} GroupKFold splits)", flush=True)

    def run_cv(mat_cols: List[str], include_task: bool, dirty_labels: bool) -> Dict[int, Tuple[float, float]]:
        X_all = [build_feature_row(r, feats_db[r["matrix"]], mat_cols, include_task) for r in records]
        y_all = []
        z_all = []
        for r in records:
            ok = bool(r["gate1_status_rss"]) if dirty_labels else bool(r["strict_pass"])
            t = r["solve_time"] if (ok and r["solve_time"] is not None) else (args.penalty_mult * float(r["timeout_sec"]))
            y_all.append(math.log10(max(t, 1e-3)))
            z_all.append(1 if ok else 0)

        pred_map: Dict[int, Tuple[float, float]] = {}
        for tr_idx, val_idx in folds:
            X_tr = [X_all[i] for i in tr_idx]
            y_tr = [y_all[i] for i in tr_idx]
            z_tr = [z_all[i] for i in tr_idx]
            X_va = [X_all[i] for i in val_idx]
            pr, pp, _, _ = fit_and_predict(backend, X_tr, y_tr, z_tr, X_va, {})
            for idx, r_hat, p_hat in zip(val_idx, pr, pp):
                pred_map[idx] = (float(r_hat), float(p_hat))
        return pred_map

    # Primary Full EigenFeatV2 + Task/Hardware CV
    full_preds = run_cv(feat_names, include_task=True, dirty_labels=False)
    pred_out = out_dir / "cv_predictions.jsonl"
    with open(pred_out, "w", encoding="utf-8") as f:
        for i, (r_hat, p_hat) in sorted(full_preds.items()):
            r = records[i]
            f.write(json.dumps({
                "matrix": r["matrix"], "family": r.get("family", r["matrix"]),
                "ptype": r["ptype"], "nev": r["nev"], "dim": r["dim"],
                "cand_id": r["cand_id"], "cand_name": r["cand_name"],
                "pred_log10_time": r_hat, "pred_prob_valid": p_hat,
                "extract_sec": extract_sec.get(r["matrix"], 0.0),
                "strict_pass": r["strict_pass"], "par2_sec": r["par2_sec"],
                "solve_time": r["solve_time"], "timeout_sec": r["timeout_sec"],
                "gate1_status_rss": r["gate1_status_rss"],
                "gate3_no_missed_modes": r["gate3_no_missed_modes"],
            }) + "\n")

    # Export NCS::AI4SOLVER JSON configs (always) + full trained XGBoost binary model (when backend == xgboost)
    used_cand_ids = sorted(set(int(r["cand_id"]) for r in records))
    all48 = {c["id"]: c for c in build_candidates_48()}
    used_cands = [all48[cid] for cid in used_cand_ids if cid in all48]
    full_feat_list = ACTION_FEATURES + feat_names + TASK_FEATURES
    export_modelcontroller_json(used_cands, str(out_dir / f"modelcontroller_eigen_gcg_{args.tag}_config.json"))
    export_ncs_xgb_config(full_feat_list, used_cands, str(out_dir / f"xgb_regr_eigen_gcg_{args.tag}_config.json"))

    if backend == "xgboost":
        X_full = [build_feature_row(r, feats_db[r["matrix"]], feat_names, True) for r in records]
        y_full = [math.log10(max(r["solve_time"] if (r["strict_pass"] and r["solve_time"] is not None) else args.penalty_mult * float(r["timeout_sec"]), 1e-3)) for r in records]
        z_full = [1 if r["strict_pass"] else 0 for r in records]
        _, _, bst_reg, bst_clf = fit_and_predict("xgboost", X_full, y_full, z_full, X_full[:1], {})
        bst_reg.save_model(str(out_dir / f"xgb_regr_eigen_gcg_{args.tag}.model"))
        bst_clf.save_model(str(out_dir / f"xgb_clf_eigen_gcg_{args.tag}.model"))

    ablations = {}
    if args.run_ablations:
        grpA = feat_names[:18]
        grpAB = feat_names[:26]
        grpAC = feat_names[:18] + feat_names[26:40] + feat_names[40:]
        for label, cols, inc_t, dirty, v2 in [
            ("V1_Full_Gated", full_preds, True, False, False),
            ("V2_RiskAware_Gated", full_preds, True, False, True),
            ("Abl_GroupA_Only", grpA, True, False, False),
            ("Abl_GroupAB_BFS", grpAB, True, False, False),
            ("Abl_Tier1_AC_NoBFS", grpAC, True, False, False),
            ("Abl_NoTaskContext", feat_names, False, False, False),
            ("Abl_DirtyLabels_Gate1Only", feat_names, True, True, False),
        ]:
            pm = cols if isinstance(cols, dict) else run_cv(cols, inc_t, dirty)
            ablations[label] = score_cv_par2(records, pm, use_v2=v2, min_prob=args.v2_min_prob)
            print(f"  [ABLATION] {label:28s}: {ablations[label]}", flush=True)
        (out_dir / "ablations.json").write_text(json.dumps(ablations, indent=2), encoding="utf-8")

    print(f"[DONE] Saved CV predictions & NCS configs to {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
