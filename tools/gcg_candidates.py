"""Shared scale-invariant GCG candidate space definition (bit-exact parity with
include/eigen_candidate_policy.hpp). Zero hardcoded paths."""

import json
from typing import Dict, List


def build_candidates_48() -> List[Dict]:
    """Return the exact 48 structured scale-invariant GCG candidates (24 bcg + 24 direct).
    Candidate 0 is the exact NCSolver default."""
    cands: List[Dict] = []
    cid = 0

    bcg_subs = [
        ("auto", 0.0, 0.0, 0.0),
        ("b25", 0.25, 1.5, 2.5),
        ("b50", 0.50, 2.0, 3.0),
        ("b100", 1.00, 3.0, 4.0),
    ]
    cg_cfgs = [
        ("c20s0", 20, 0),
        ("c50s0", 50, 0),
        ("c40s1", 40, 1),
    ]
    for ds in (False, True):
        for stag, br, im, mm in bcg_subs:
            for ctag, cgi, cgs in cg_cfgs:
                cands.append({
                    "id": cid,
                    "name": f"GCG_BCG_{'ds1' if ds else 'ds0'}_{stag}_{ctag}",
                    "compw_method": "bcg",
                    "diag_scale": ds,
                    "block_ratio": br,
                    "init_mult": im,
                    "max_mult": mm,
                    "cg_iter": cgi,
                    "cg_shift": cgs,
                })
                cid += 1

    dir_ratios = [
        ("auto", 0.0),
        ("b20", 0.20),
        ("b35", 0.35),
        ("b50", 0.50),
        ("b75", 0.75),
        ("b100", 1.00),
    ]
    tiers = [("m3", 2.0, 3.0), ("m4", 2.5, 4.0)]
    for ds in (False, True):
        for ri, (rtag, br) in enumerate(dir_ratios):
            for ti, (ttag, im, mm) in enumerate(tiers):
                if ri == 0 and ti == 0:
                    eff_br, eff_im, eff_mm = 0.0, 0.0, 0.0
                    suffix = "auto_m3"
                elif ri == 0 and ti == 1:
                    eff_br, eff_im, eff_mm = 0.25, 1.5, 2.5
                    suffix = "b25_m25"
                else:
                    eff_br, eff_im, eff_mm = br, im, mm
                    suffix = f"{rtag}_{ttag}"
                cands.append({
                    "id": cid,
                    "name": f"GCG_DIR_{'ds1' if ds else 'ds0'}_{suffix}",
                    "compw_method": "direct",
                    "diag_scale": ds,
                    "block_ratio": eff_br,
                    "init_mult": eff_im,
                    "max_mult": eff_mm,
                    "cg_iter": 20,
                    "cg_shift": 0,
                })
                cid += 1
    return cands


def select_candidate_subset(mode: str) -> List[Dict]:
    """Select candidate subset by experimental mode."""
    all48 = build_candidates_48()
    if mode in ("hep_full48", "ghep_full48", "full48"):
        return all48
    if mode in ("hep_prefix24", "prefix24"):
        # Issue #1 P0-1 guard: forbid diag_scale=true on unfixed HEP
        return [c for c in all48 if not c["diag_scale"]]
    if mode == "smoke8":
        # 8 balanced diag_scale=false candidates (4 bcg + 4 direct) for fast smoke tests
        keep = {0, 1, 6, 8, 24, 25, 30, 31}
        return [c for c in all48 if c["id"] in keep]
    if mode == "smoke8_ghep":
        keep = {0, 12, 18, 20, 24, 36, 42, 43}
        return [c for c in all48 if c["id"] in keep]
    raise ValueError(f"Unsupported candidate mode: {mode}")


def materialize_cli_args(cand: Dict, nev: int, dim: int) -> List[str]:
    """Materialize scale-invariant candidate ratios into legal NCSEigenSolver CLI args.
    Mirrors include/eigen_candidate_policy.hpp::MaterializeCandidate."""
    args = [
        "--eps_gcg_compw_method", cand["compw_method"],
        "--eps_gcg_diag_scale", "true" if cand["diag_scale"] else "false",
    ]
    if cand["compw_method"] == "bcg":
        args += [
            "--eps_gcg_cg_iter", str(max(1, int(cand["cg_iter"]))),
            "--eps_gcg_cg_shift", str(1 if cand["cg_shift"] else 0),
        ]
    safe_nev = max(1, int(nev))
    safe_dim = max(safe_nev, int(dim) if dim > 0 else safe_nev * 10)
    br = float(cand["block_ratio"])
    if br > 0.0:
        bs = max(1, min(safe_nev, int(round(safe_nev * br))))
        ni = max(3 * bs, safe_nev, int(round(safe_nev * float(cand["init_mult"]))))
        ni = min(ni, safe_dim)
        if safe_dim >= 3 and bs > ni // 3:
            bs = max(1, ni // 3)
        nm = max(ni + bs, 2 * safe_nev, int(round(safe_nev * float(cand["max_mult"]))))
        nm = min(nm, safe_dim)
        if nm < ni:
            nm = ni
        args += [
            "--eps_gcg_block_size", str(bs),
            "--eps_gcg_nev_init", str(ni),
            "--eps_gcg_nev_max", str(nm),
        ]
    return args


def template_option_string(cand: Dict) -> str:
    """Format a candidate as a scale-invariant template string for modelcontroller JSON."""
    parts = [
        f"--eps_gcg_compw_method {cand['compw_method']}",
        f"--eps_gcg_diag_scale {'true' if cand['diag_scale'] else 'false'}",
    ]
    if cand["block_ratio"] > 0.0:
        parts.append(f"--eps_gcg_block_ratio {cand['block_ratio']}")
        parts.append(f"--eps_gcg_init_mult {cand['init_mult']}")
        parts.append(f"--eps_gcg_max_mult {cand['max_mult']}")
    if cand["compw_method"] == "bcg":
        parts.append(f"--eps_gcg_cg_iter {cand['cg_iter']}")
        parts.append(f"--eps_gcg_cg_shift {cand['cg_shift']}")
    return " ".join(parts)


def export_modelcontroller_json(cands: List[Dict], out_path: str) -> None:
    """Write NCS::AI4SOLVER-compatible modelcontroller_eigen_gcg_*_config.json."""
    mapping = {c["name"]: template_option_string(c) for c in cands}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(mapping, f, indent=2)
