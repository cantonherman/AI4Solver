#!/usr/bin/env python3
"""Automated Go/No-Go Evaluation Scorecard Generator for AI4Eigen.

Compares Default vs SBS vs AI4Eigen (V1 & V2, including measured feature-extraction AI_OH) vs VBS
across all release KPIs defined in docs/reports/ai4eigen_design_and_experiment_plan.md §4.5.
"""

import argparse
import json
import math
import statistics
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Tuple


def spearman(x: List[float], y: List[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0

    def rank(arr):
        order = sorted(range(n), key=lambda i: arr[i])
        r = [0.0] * n
        i = 0
        while i < n:
            j = i
            while j + 1 < n and arr[order[j + 1]] == arr[order[i]]:
                j += 1
            rv = 0.5 * (i + j)
            for k in range(i, j + 1):
                r[order[k]] = rv
            i = j + 1
        return r

    rx, ry = rank(x), rank(y)
    mx, my = sum(rx) / n, sum(ry) / n
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den = math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))
    return num / den if den > 1e-12 else 0.0


def evaluate_policy(groups: Dict[Tuple, List[Dict]], mode: str, sbs_cid: int, v2_min_prob: float) -> Dict:
    par2_raw = []
    par2_e2e = []
    conv_cnt = 0
    missed_cnt = 0
    crash_cnt = 0
    win_vs_def = 0
    regrets = []
    hit_105 = 0
    hit_110 = 0
    hit_125 = 0
    top3_cnt = 0
    rhos = []
    oh_ratios = []

    for gkey, rows in sorted(groups.items()):
        truth = sorted(rows, key=lambda r: float(r["par2_sec"]))
        vbs = truth[0]
        defr = next((r for r in rows if int(r["cand_id"]) == 0), truth[-1])
        sbsr = next((r for r in rows if int(r["cand_id"]) == sbs_cid), truth[-1])

        if mode == "default":
            pick = defr
        elif mode == "sbs":
            pick = sbsr
        elif mode == "vbs":
            pick = vbs
        elif mode == "v1":
            pick = min(rows, key=lambda r: float(r["pred_log10_time"]))
        elif mode == "v2":
            valid = [r for r in rows if float(r["pred_prob_valid"]) >= v2_min_prob]
            if valid:
                def ecost(r):
                    p = float(r["pred_prob_valid"])
                    t_hat = 10.0 ** max(-4.0, min(6.0, float(r["pred_log10_time"])))
                    pen = 2.0 * float(r["timeout_sec"])
                    return p * t_hat + (1.0 - p) * pen
                pick = min(valid, key=ecost)
            else:
                pick = max(rows, key=lambda r: float(r["pred_prob_valid"]))
        else:
            raise ValueError(mode)

        oh = float(pick.get("extract_sec", 0.0)) if mode in ("v1", "v2") else 0.0
        p2 = float(pick["par2_sec"])
        p2_e2e = (float(pick["solve_time"]) + oh) if (pick["strict_pass"] and pick["solve_time"] is not None) else p2
        par2_raw.append(p2)
        par2_e2e.append(p2_e2e)

        if pick["strict_pass"]:
            conv_cnt += 1
            if pick["solve_time"] and pick["solve_time"] > 0:
                oh_ratios.append(oh / float(pick["solve_time"]))
        if pick["gate1_status_rss"] and not pick["gate3_no_missed_modes"]:
            missed_cnt += 1
        if not pick["strict_pass"] and pick.get("solve_time") is None:
            crash_cnt += 1

        if p2_e2e < float(defr["par2_sec"]) - 1e-9:
            win_vs_def += 1

        regret = p2_e2e / max(float(vbs["par2_sec"]), 1e-6)
        regrets.append(regret)
        if regret <= 1.05:
            hit_105 += 1
        if regret <= 1.10:
            hit_110 += 1
        if regret <= 1.25:
            hit_125 += 1
        top3_ids = {int(r["cand_id"]) for r in truth[:3]}
        if int(pick["cand_id"]) in top3_ids:
            top3_cnt += 1

        if mode in ("v1", "v2"):
            rhos.append(spearman([float(r["pred_log10_time"]) for r in rows], [float(r["par2_sec"]) for r in rows]))

    n = max(1, len(groups))
    regrets_sorted = sorted(regrets)
    p90_idx = min(len(regrets_sorted) - 1, int(math.ceil(0.9 * len(regrets_sorted))) - 1)
    return {
        "n_groups": len(groups),
        "conv_rate_pct": round(100.0 * conv_cnt / n, 2),
        "missed_mode_pct": round(100.0 * missed_cnt / n, 2),
        "crash_or_to_pct": round(100.0 * crash_cnt / n, 2),
        "mean_par2_raw": round(sum(par2_raw) / n, 4),
        "mean_par2_e2e": round(sum(par2_e2e) / n, 4),
        "win_vs_def_pct": round(100.0 * win_vs_def / n, 2),
        "median_regret": round(statistics.median(regrets_sorted), 3),
        "p90_regret": round(regrets_sorted[p90_idx], 3),
        "success_105_pct": round(100.0 * hit_105 / n, 1),
        "success_110_pct": round(100.0 * hit_110 / n, 1),
        "success_125_pct": round(100.0 * hit_125 / n, 1),
        "top3_pct": round(100.0 * top3_cnt / n, 1),
        "mean_spearman": round(sum(rhos) / len(rhos), 3) if rhos else None,
        "median_oh_pct": round(100.0 * statistics.median(oh_ratios), 2) if oh_ratios else 0.0,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Evaluate AI4Eigen CV predictions and emit Go/No-Go scorecard.")
    ap.add_argument("--predictions", required=True, help="cv_predictions.jsonl from train_epm_xgb.py")
    ap.add_argument("--out-md", required=True, help="Output Markdown scorecard path")
    ap.add_argument("--out-json", default="", help="Optional JSON metrics path")
    ap.add_argument("--v2-min-prob", type=float, default=0.85)
    args = ap.parse_args()

    rows = [json.loads(ln) for ln in open(args.predictions, "r", encoding="utf-8") if ln.strip()]
    groups: Dict[Tuple, List[Dict]] = defaultdict(list)
    cand_par2: Dict[int, List[float]] = defaultdict(list)
    cand_names: Dict[int, str] = {}
    for r in rows:
        groups[(r["matrix"], r["ptype"], int(r["nev"]))].append(r)
        cand_par2[int(r["cand_id"])].append(float(r["par2_sec"]))
        cand_names[int(r["cand_id"])] = r["cand_name"]

    sbs_cid = min(cand_par2.keys(), key=lambda cid: sum(cand_par2[cid]) / len(cand_par2[cid]))
    res = {m: evaluate_policy(groups, m, sbs_cid, args.v2_min_prob) for m in ("default", "sbs", "v1", "v2", "vbs")}

    def gap_closure(base_val: float, ai_val: float, vbs_val: float) -> float:
        return round(100.0 * (base_val - ai_val) / (base_val - vbs_val), 1) if base_val > vbs_val + 1e-9 else 0.0

    for m in ("v1", "v2"):
        res[m]["speedup_e2e_vs_def"] = round(res["default"]["mean_par2_e2e"] / max(res[m]["mean_par2_e2e"], 1e-6), 2)
        res[m]["speedup_e2e_vs_sbs"] = round(res["sbs"]["mean_par2_e2e"] / max(res[m]["mean_par2_e2e"], 1e-6), 2)
        res[m]["gap_closed_vs_def_pct"] = gap_closure(res["default"]["mean_par2_e2e"], res[m]["mean_par2_e2e"], res["vbs"]["mean_par2_e2e"])
        res[m]["gap_closed_vs_sbs_pct"] = gap_closure(res["sbs"]["mean_par2_e2e"], res[m]["mean_par2_e2e"], res["vbs"]["mean_par2_e2e"])

    summary = {"sbs_cand_id": sbs_cid, "sbs_cand_name": cand_names[sbs_cid], "metrics": res}
    if args.out_json:
        Path(args.out_json).write_text(json.dumps(summary, indent=2), encoding="utf-8")

    md = [
        "# AI4Eigen EPM 评测与 Go/No-Go 记分卡",
        "",
        f"- 评测任务组数（`matrix × ptype × nev`）：**{res['default']['n_groups']}**",
        f"- 静态最佳基线（SBS）：`{cand_names[sbs_cid]}` (id={sbs_cid})",
        "",
        "| 策略 | 严格收敛率 | 漏根率 | 端到端 PAR-2 (s) | 相对默认加速 | 相对 SBS 加速 | Def→VBS 闭合 | SBS→VBS 闭合 | Success@1.10 | Top-3 | P90 遗憾比 | Spearman ρ | AI 开销中位占比 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for label, key in [("Default", "default"), ("SBS", "sbs"), ("AI4Eigen V1", "v1"), ("AI4Eigen V2 (Risk)", "v2"), ("VBS (Oracle)", "vbs")]:
        d = res[key]
        sp_d = f"{d.get('speedup_e2e_vs_def', round(res['default']['mean_par2_e2e']/max(d['mean_par2_e2e'],1e-6),2)):.2f}×"
        sp_s = f"{d.get('speedup_e2e_vs_sbs', round(res['sbs']['mean_par2_e2e']/max(d['mean_par2_e2e'],1e-6),2)):.2f}×"
        gd = f"{d['gap_closed_vs_def_pct']:.1f}%" if "gap_closed_vs_def_pct" in d else "—"
        gs = f"{d['gap_closed_vs_sbs_pct']:.1f}%" if "gap_closed_vs_sbs_pct" in d else "—"
        rho = f"{d['mean_spearman']:.3f}" if d["mean_spearman"] is not None else "—"
        md.append(
            f"| {label} | {d['conv_rate_pct']:.1f}% | {d['missed_mode_pct']:.1f}% | {d['mean_par2_e2e']:.3f} "
            f"| {sp_d} | {sp_s} | {gd} | {gs} | {d['success_110_pct']:.1f}% | {d['top3_pct']:.1f}% "
            f"| {d['p90_regret']:.2f} | {rho} | {d['median_oh_pct']:.2f}% |"
        )
    Path(args.out_md).write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
