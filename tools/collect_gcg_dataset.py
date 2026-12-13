#!/usr/bin/env python3
"""Offline Ground-Truth GCG Dataset Collector & 3-Tier Quality Gate for AI4Eigen.

Features:
  - Zero hardcoded paths: configured via CLI flags or env vars (NCS_ROOT, NCS_LICENSE_PATH).
  - Supports flexible matrix manifest formats:
      * 2-col:  "name path_a"
      * 3-col:  "name path_a path_b"  (GHEP)
      * TSV with header (name, path_a, [path_b], [family], [problem_type])
  - Transparently handles .mtx and .mtx.gz (unpacking into --tmp-dir & cleaning up per matrix).
  - Slurm job-array sharding (--shard-idx / --num-shards) & resumable JSONL checkpoints (--resume).
  - Strict 3-tier offline quality gate (aligned with GitHub Issue #1):
      * Gate 1: rc==0, solver status==0, converged>=nev, peak_rss <= 0.85 * mem_limit_gb
      * Gate 2: max_rel <= 10 * eps_tol (explicitly tracks scaled-space residual caveat)
      * Gate 3: missed_modes == 0 against high-precision KrylovSchur (dim <= ks_ref_max_dim)
                OR Courant-Fischer minimum-envelope spectrum check (dim > ks_ref_max_dim)
  - Archives verbatim stdout/stderr of crashed runs into <out-dir>/failure_logs/ for solver tickets.
"""

import argparse
import gzip
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gcg_candidates import materialize_cli_args, select_candidate_subset


def infer_family(name: str, path_a: str) -> str:
    """Infer matrix family for anti-leakage GroupKFold splitting."""
    # Common structural/PDE naming prefix (strip trailing digits/underscores)
    base = re.sub(r"[_\-]?\d+$", "", name.lower())
    if len(base) >= 3:
        return base
    parent = Path(path_a).parent.name.lower()
    return parent if parent else name.lower()


def load_manifest(manifest_path: str) -> List[Dict]:
    """Parse matrix manifest supporting 2-col 'name path', 3-col, or TSV with header."""
    entries: List[Dict] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        raw_lines = [ln.strip() for ln in f if ln.strip() and not ln.strip().startswith("#")]
    if not raw_lines:
        return entries

    first_cols = raw_lines[0].split()
    has_header = first_cols[0].lower() == "name" and len(first_cols) >= 2 and (
        first_cols[1].lower() in ("path", "path_a", "mtx_a", "stratum", "family")
    )
    if has_header:
        hdr = [c.lower() for c in raw_lines[0].split("\t")] if "\t" in raw_lines[0] else [c.lower() for c in first_cols]
        sep = "\t" if "\t" in raw_lines[0] else None
        for ln in raw_lines[1:]:
            cols = ln.split(sep) if sep else ln.split()
            row = {hdr[i]: cols[i] for i in range(min(len(hdr), len(cols)))}
            pa = row.get("path_a") or row.get("path") or row.get("mtx_a")
            if not pa:
                continue
            pb = row.get("path_b") or row.get("mtx_b") or ""
            if pb in ("-", "NONE", "none"):
                pb = ""
            name = row["name"]
            ptype = row.get("problem_type") or ("ghep" if pb else "hep")
            fam = row.get("family") or infer_family(name, pa)
            entries.append({"name": name, "path_a": pa, "path_b": pb, "family": fam, "problem_type": ptype})
    else:
        for ln in raw_lines:
            cols = ln.split()
            if len(cols) < 2:
                continue
            name, pa = cols[0], cols[1]
            pb = cols[2] if len(cols) >= 3 and cols[2] not in ("-", "NONE", "none") else ""
            fam = cols[3] if len(cols) >= 4 else infer_family(name, pa)
            ptype = "ghep" if pb else "hep"
            entries.append({"name": name, "path_a": pa, "path_b": pb, "family": fam, "problem_type": ptype})
    return entries


def prepare_mtx(src_path: str, tmp_dir: Path, tag: str) -> Tuple[str, bool]:
    """Return (plain_mtx_path, should_delete_after)."""
    if src_path.endswith(".gz"):
        dst = tmp_dir / f"{tag}.mtx"
        with gzip.open(src_path, "rb") as fi, open(dst, "wb") as fo:
            shutil.copyfileobj(fi, fo)
        return str(dst), True
    return src_path, False


def read_mtx_dim(mtx_path: str) -> Tuple[int, int]:
    """Quickly read (dim, header_nnz) from Matrix Market header."""
    with open(mtx_path, "r", encoding="utf-8", errors="ignore") as f:
        _ = f.readline()
        for ln in f:
            s = ln.strip()
            if not s or s.startswith("%"):
                continue
            parts = s.split()
            return int(parts[0]), int(parts[2])
    return 0, 0


def parse_ncs_output(txt: str) -> Dict:
    """Parse interface-eigenvalue-ncs stdout/stderr + optional /usr/bin/time RSS."""
    res = {
        "ok": False,
        "status": None,
        "solve_time": None,
        "conv": 0,
        "iters": None,
        "max_res": None,
        "max_rel": None,
        "factor_nnz": None,
        "peak_rss_gb": None,
        "eigs": [],
        "err_msg": "",
    }
    m = re.search(r"solver status:\s*(-?\d+)", txt)
    if m:
        res["status"] = int(m.group(1))
    m = re.search(r"solving time E2E:\s*([0-9.eE+-]+)", txt)
    if m:
        res["solve_time"] = float(m.group(1))
    m = re.search(r"converged eigenvalues:\s*(\d+)", txt)
    if m:
        res["conv"] = int(m.group(1))
    m = re.search(r"iterations:\s*(\d+)", txt)
    if m:
        res["iters"] = int(m.group(1))
    m = re.search(r"maximum residual:\s*([0-9.eE+-]+)", txt)
    if m:
        res["max_res"] = float(m.group(1))
    m = re.search(r"maximum relative error:\s*([0-9.eE+-]+)", txt)
    if m:
        res["max_rel"] = float(m.group(1))
    m = re.search(r"factorNnz\s*=\s*(\d+)", txt)
    if m:
        res["factor_nnz"] = int(m.group(1))
    m = re.search(r"Maximum resident set size \(kbytes\):\s*(\d+)", txt)
    if m:
        res["peak_rss_gb"] = round(int(m.group(1)) / (1024.0 * 1024.0), 4)
    for em in re.finditer(r"^\s*(\d+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)\s+([0-9.eE+-]+)", txt, re.M):
        res["eigs"].append(float(em.group(2)))
    if res["solve_time"] is not None and res["status"] == 0:
        res["ok"] = True
    else:
        errs = [ln.strip() for ln in txt.splitlines() if "ERROR" in ln or "MPI_ABORT" in ln or "Signal" in ln]
        res["err_msg"] = errs[-1][:140] if errs else ""
    return res


def run_solver_once(cmd: List[str], env: Dict[str, str], timeout: float, use_usr_time: bool) -> Tuple[Dict, str]:
    """Execute one solver run cleanly with stdin=DEVNULL and optional /usr/bin/time -v RSS capture."""
    full_cmd = (["/usr/bin/time", "-v"] + cmd) if use_usr_time else cmd
    t0 = time.perf_counter()
    try:
        p = subprocess.run(
            full_cmd,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=timeout,
        )
        wall = time.perf_counter() - t0
        parsed = parse_ncs_output(p.stdout)
        parsed["rc"] = p.returncode
        parsed["wall_time"] = round(wall, 5)
        parsed["timed_out"] = False
        if not parsed["ok"] and not parsed["err_msg"]:
            parsed["err_msg"] = f"rc={p.returncode}"
        return parsed, p.stdout
    except subprocess.TimeoutExpired as exc:
        out_txt = exc.stdout.decode("utf-8", errors="ignore") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        return {
            "ok": False, "status": None, "solve_time": None, "conv": 0, "iters": None,
            "max_res": None, "max_rel": None, "factor_nnz": None, "peak_rss_gb": None,
            "eigs": [], "rc": -9, "wall_time": timeout, "timed_out": True, "err_msg": "TIMEOUT",
        }, out_txt


def check_eigs_against_ref(ref_eigs: List[float], test_eigs: List[float], nev: int, eig_rel_tol: float = 1e-3) -> Tuple[bool, Optional[float], int]:
    """Gate 3 (direct reference): verify sorted lowest `nev` eigenvalues match within eig_rel_tol."""
    if len(ref_eigs) < nev or len(test_eigs) < nev:
        return False, None, nev
    r = sorted(ref_eigs[:nev])
    t = sorted(test_eigs[:nev])
    errs = [abs(a - b) / max(abs(a), 1e-10) for a, b in zip(r, t)]
    missed = sum(1 for e in errs if e > eig_rel_tol)
    return (missed == 0), max(errs), missed


def apply_envelope_gate_for_group(records: List[Dict], nev: int, eig_rel_tol: float = 1e-3) -> None:
    """Gate 3 (Courant-Fischer minimum-envelope fallback for dim > ks_ref_max_dim).
    Because Rayleigh-Ritz approximates lowest eigenvalues from above, any skipped mode
    manifests as lambda_i^(c) significantly exceeding min_{c'} lambda_i^(c')."""
    passing = [r for r in records if r["gate1_status_rss"] and r["gate2_res"] and len(r.get("eigs", [])) >= nev]
    if not passing:
        return
    sorted_lists = [sorted(r["eigs"][:nev]) for r in passing]
    env_min = [min(sl[i] for sl in sorted_lists) for i in range(nev)]
    for r in records:
        if not (r["gate1_status_rss"] and r["gate2_res"]):
            continue
        if len(r.get("eigs", [])) < nev:
            r["gate3_no_missed_modes"] = False
            r["missed_modes"] = nev
            continue
        t = sorted(r["eigs"][:nev])
        errs = [max(0.0, t[i] - env_min[i]) / max(abs(env_min[i]), 1e-10) for i in range(nev)]
        missed = sum(1 for e in errs if e > eig_rel_tol)
        r["gate3_source"] = "courant_fischer_envelope"
        r["missed_modes"] = missed
        r["max_eig_rel_err"] = max(errs)
        r["gate3_no_missed_modes"] = (missed == 0)
        r["strict_pass"] = bool(r["gate1_status_rss"] and r["gate2_res"] and r["gate3_no_missed_modes"])
        tcap = float(r["timeout_sec"])
        r["par2_sec"] = r["solve_time"] if r["strict_pass"] else 2.0 * tcap


def build_solver_env(ncs_root: Optional[str], license_path: Optional[str], extra_lib_dirs: List[str]) -> Dict[str, str]:
    env = os.environ.copy()
    if license_path:
        env["NCS_LICENSE_PATH"] = license_path
    lib_parts: List[str] = []
    if ncs_root:
        lib_parts.append(str(Path(ncs_root) / "lib"))
    lib_parts.extend(extra_lib_dirs)
    # Standard OpenMPI system lib path if present (NEVER add $NCS/lib/deps!)
    sys_ompi = "/usr/lib/x86_64-linux-gnu/openmpi/lib"
    if os.path.isdir(sys_ompi):
        lib_parts.append(sys_ompi)
    if env.get("LD_LIBRARY_PATH"):
        lib_parts.append(env["LD_LIBRARY_PATH"])
    env["LD_LIBRARY_PATH"] = ":".join(lib_parts)
    return env


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect 3-tier gated GCG benchmark dataset for AI4Eigen.")
    ap.add_argument("--manifest", required=True, help="Matrix list file ('name path_a [path_b]' or TSV)")
    ap.add_argument("--out-dir", required=True, help="Output directory for runs.jsonl, features.tsv, refs.json")
    ap.add_argument("--ncs-root", default=os.environ.get("NCS_ROOT", ""), help="NCSolver installation root (or $NCS_ROOT)")
    ap.add_argument("--ncs-bin", default="", help="Path to interface-eigenvalue-ncs (overrides --ncs-root/bin/...)")
    ap.add_argument("--license", default=os.environ.get("NCS_LICENSE_PATH", ""), help="NCS license path (or $NCS_LICENSE_PATH)")
    ap.add_argument("--extra-lib-dir", action="append", default=[], help="Additional LD_LIBRARY_PATH entries")
    ap.add_argument("--feat-bin", default="", help="Compiled tools/extract_eigen_features binary path")
    ap.add_argument("--feat-threads", type=int, default=8, help="OpenMP threads for feature extraction")
    ap.add_argument("--tmp-dir", default="", help="Scratch directory for decompressing .mtx.gz (cleaned per matrix)")
    ap.add_argument("--mode", default="hep_prefix24",
                    choices=["hep_prefix24", "hep_full48", "ghep_full48", "smoke8", "smoke8_ghep"],
                    help="Candidate grid mode")
    ap.add_argument("--nevs", default="20", help="Comma-separated nev list, e.g. '10,50,100'")
    ap.add_argument("--mpi-launcher", default="mpirun", help="MPI launcher command (e.g. mpirun or srun)")
    ap.add_argument("--mpi-extra-args", default="--allow-run-as-root --oversubscribe",
                    help="Extra flags passed to MPI launcher (space-separated; empty string for Slurm srun)")
    ap.add_argument("--mpi-ranks", type=int, default=4, help="MPI rank count (-np / -n)")
    ap.add_argument("--omp-threads", type=int, default=2, help="Threads per MPI rank (--eps_thread)")
    ap.add_argument("--ks-threads", type=int, default=8, help="Threads for KrylovSchur ground-truth reference")
    ap.add_argument("--tol", type=float, default=1e-6, help="--eps_tol (default 1e-6)")
    ap.add_argument("--abs-tol", type=float, default=1e-12, help="--eps_abs_tol (Issue #1 locked default 1e-12)")
    ap.add_argument("--max-it", type=int, default=300, help="--eps_max_it")
    ap.add_argument("--timeout", type=float, default=180.0, help="Per-run GCG timeout in seconds (T_cap)")
    ap.add_argument("--ks-timeout", type=float, default=240.0, help="KrylovSchur reference timeout in seconds")
    ap.add_argument("--ks-ref-max-dim", type=int, default=500000, help="Max dim for KrylovSchur reference; above uses envelope gate")
    ap.add_argument("--mem-limit-gb", type=float, default=64.0, help="Node RAM budget in GB for Gate 1 RSS check & hardware context")
    ap.add_argument("--repeats-fast", type=int, default=1, help="Median repeat count when solve_time < 5s (recommend 3 on cluster)")
    ap.add_argument("--eig-rel-tol", type=float, default=1e-3, help="Gate 3 max relative eigenvalue error tolerance")
    ap.add_argument("--resume", action="store_true", help="Skip (matrix, ptype, nev, cand_id) already recorded in runs.jsonl")
    ap.add_argument("--shard-idx", type=int, default=0, help="0-based shard index for Slurm job arrays")
    ap.add_argument("--num-shards", type=int, default=1, help="Total number of shards")
    args = ap.parse_args()

    ncs_bin = args.ncs_bin or (str(Path(args.ncs_root) / "bin" / "interface-eigenvalue-ncs") if args.ncs_root else "")
    if not ncs_bin or not os.path.isfile(ncs_bin):
        sys.stderr.write(f"[ERROR] interface-eigenvalue-ncs not found: '{ncs_bin}'. Set --ncs-bin or --ncs-root.\n")
        return 1

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fail_dir = out_dir / "failure_logs"
    fail_dir.mkdir(exist_ok=True)

    tmp_base = Path(args.tmp_dir) if args.tmp_dir else Path(tempfile.mkdtemp(prefix="ai4eigen_collect_"))
    tmp_base.mkdir(parents=True, exist_ok=True)
    own_tmp = not bool(args.tmp_dir)

    env = build_solver_env(args.ncs_root or None, args.license or None, args.extra_lib_dir)
    use_usr_time = os.path.isfile("/usr/bin/time")

    entries = load_manifest(args.manifest)
    if args.num_shards > 1:
        entries = [e for idx, e in enumerate(entries) if idx % args.num_shards == args.shard_idx]
    nevs = [int(x.strip()) for x in args.nevs.split(",") if x.strip()]
    cands = select_candidate_subset(args.mode)

    runs_path = out_dir / (f"runs_shard{args.shard_idx}.jsonl" if args.num_shards > 1 else "runs.jsonl")
    feats_path = out_dir / (f"features_shard{args.shard_idx}.tsv" if args.num_shards > 1 else "features.tsv")
    refs_path = out_dir / (f"refs_shard{args.shard_idx}.json" if args.num_shards > 1 else "refs.json")

    done_keys = set()
    if args.resume and runs_path.exists():
        with open(runs_path, "r", encoding="utf-8") as f:
            for ln in f:
                if not ln.strip():
                    continue
                r = json.loads(ln)
                done_keys.add((r["matrix"], r["ptype"], int(r["nev"]), int(r["cand_id"])))

    refs_db: Dict[str, Dict] = {}
    if args.resume and refs_path.exists():
        refs_db = json.loads(refs_path.read_text(encoding="utf-8"))

    extracted_mats = set()
    feats_header_written = feats_path.exists() and feats_path.stat().st_size > 0
    if feats_header_written:
        with open(feats_path, "r", encoding="utf-8") as ff:
            for ln in ff:
                if ln.strip() and not ln.startswith("name\t"):
                    extracted_mats.add(ln.split("\t", 1)[0])

    mpi_prefix = [args.mpi_launcher]
    if args.mpi_extra_args.strip():
        mpi_prefix.extend(args.mpi_extra_args.strip().split())
    if Path(args.mpi_launcher).name == "srun":
        mpi_prefix.extend(["-n", str(args.mpi_ranks)])
    else:
        mpi_prefix.extend(["-np", str(args.mpi_ranks)])

    print(f"[INFO] Collecting {len(entries)} matrices x {len(nevs)} nevs x {len(cands)} candidates (mode={args.mode})", flush=True)

    try:
        for ent in entries:
            mname = ent["name"]
            ptype = ent["problem_type"]
            family = ent["family"]
            mtx_a, del_a = prepare_mtx(ent["path_a"], tmp_base, f"{mname}_A")
            mtx_b, del_b = (prepare_mtx(ent["path_b"], tmp_base, f"{mname}_B") if ent["path_b"] else ("", False))
            try:
                dim, hdr_nnz = read_mtx_dim(mtx_a)

                # Step 1: Extract EigenFeatV2 features once per matrix via C++ CLI
                if args.feat_bin and os.path.isfile(args.feat_bin) and mname not in extracted_mats:
                    fcmd = [args.feat_bin, "--mtx-a", mtx_a, "--name", mname, "--threads", str(args.feat_threads)]
                    if mtx_b:
                        fcmd += ["--mtx-b", mtx_b]
                    pf = subprocess.run(fcmd, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                    if pf.returncode == 0 and pf.stdout.strip():
                        flines = [ln for ln in pf.stdout.splitlines() if ln.strip()]
                        with open(feats_path, "a", encoding="utf-8") as ff:
                            if not feats_header_written:
                                ff.write(flines[0] + "\n")
                                feats_header_written = True
                            for dl in flines[1:]:
                                ff.write(dl + "\n")
                        extracted_mats.add(mname)
                    else:
                        sys.stderr.write(f"[WARN] Feature extraction failed for {mname}: {pf.stderr}\n")

                for nev in nevs:
                    if nev >= dim:
                        continue
                    ref_key = f"{ptype}:{mname}:{nev}"

                    # Step 2: KrylovSchur reference ground truth (dim <= ks_ref_max_dim)
                    ref_eigs: List[float] = []
                    if dim <= args.ks_ref_max_dim:
                        if ref_key in refs_db and refs_db[ref_key].get("ok"):
                            ref_eigs = refs_db[ref_key]["eigs"]
                        else:
                            ks_tol = min(args.tol * 1e-2, 1e-8)
                            ks_cmd = [
                                ncs_bin, "--mtxAF", mtx_a, "--eps_problem_type", ptype,
                                "--eps_type", "krylovschur", "--eps_nev", str(nev),
                                "--eps_which", "SM", "--eps_st_type", "sinvert",
                                "--eps_st_pc_type", "ldl", "--eps_tol", f"{ks_tol:.1e}",
                                "--eps_thread", str(args.ks_threads),
                            ]
                            if mtx_b:
                                ks_cmd += ["--mtxBF", mtx_b]
                            r_ks, _ = run_solver_once(ks_cmd, env, args.ks_timeout, use_usr_time)
                            refs_db[ref_key] = {
                                "ok": bool(r_ks["ok"] and r_ks["conv"] >= nev),
                                "solve_time": r_ks["solve_time"],
                                "factor_nnz": r_ks["factor_nnz"],
                                "conv": r_ks["conv"],
                                "max_rel": r_ks["max_rel"],
                                "eigs": r_ks["eigs"][:nev],
                            }
                            ref_eigs = refs_db[ref_key]["eigs"]
                            refs_path.write_text(json.dumps(refs_db, indent=2), encoding="utf-8")

                    # Step 3: Sweep candidates for (matrix, nev)
                    group_records: List[Dict] = []
                    for cand in cands:
                        key = (mname, ptype, nev, cand["id"])
                        if key in done_keys:
                            continue
                        # Safety skip: never run diag_scale=true on HEP in prefix24 mode
                        gcg_args = materialize_cli_args(cand, nev, dim)
                        cmd = mpi_prefix + [
                            ncs_bin, "--mtxAF", mtx_a,
                            "--eps_distributed", "1", "--eps_master_input_only", "1",
                            "--eps_problem_type", ptype, "--eps_type", "gcg",
                            "--eps_nev", str(nev), "--eps_which", "SM",
                            "--eps_tol", f"{args.tol:.1e}", "--eps_abs_tol", f"{args.abs_tol:.1e}",
                            "--eps_thread", str(args.omp_threads), "--eps_max_it", str(args.max_it),
                        ] + gcg_args
                        if mtx_b:
                            cmd += ["--mtxBF", mtx_b]

                        r0, raw_out = run_solver_once(cmd, env, args.timeout, use_usr_time)
                        times = [r0["solve_time"]] if (r0["ok"] and r0["solve_time"] is not None) else []
                        if args.repeats_fast > 1 and r0["ok"] and r0["solve_time"] is not None and r0["solve_time"] < 5.0:
                            for _ in range(args.repeats_fast - 1):
                                rr, _ = run_solver_once(cmd, env, args.timeout, use_usr_time)
                                if rr["ok"] and rr["solve_time"] is not None:
                                    times.append(rr["solve_time"])
                        med_time = statistics.median(times) if times else r0["solve_time"]

                        # Save verbatim crash log for non-timeout failures
                        if r0["rc"] != 0 and not r0["timed_out"]:
                            flog = fail_dir / f"{mname}_nev{nev}_{cand['name']}.log"
                            flog.write_text(f"CMD: {' '.join(cmd)}\nEXIT_CODE: {r0['rc']}\n\n{raw_out}", encoding="utf-8")

                        # 3-Tier Quality Gate
                        rss_ok = (r0["peak_rss_gb"] is None) or (r0["peak_rss_gb"] <= 0.85 * args.mem_limit_gb)
                        gate1 = bool(r0["rc"] == 0 and r0["ok"] and r0["conv"] >= nev and rss_ok)
                        gate2 = bool(gate1 and r0["max_rel"] is not None and r0["max_rel"] <= 10.0 * args.tol)

                        if len(ref_eigs) >= nev and gate2:
                            g3_ok, max_e_err, missed = check_eigs_against_ref(ref_eigs, r0["eigs"], nev, args.eig_rel_tol)
                            g3_src = "krylovschur_ref"
                        elif len(ref_eigs) >= nev:
                            g3_ok, max_e_err, missed, g3_src = False, None, nev, "krylovschur_ref"
                        else:
                            # Deferred to Courant-Fischer minimum-envelope check after group finishes
                            g3_ok, max_e_err, missed, g3_src = gate2, None, 0, "pending_envelope"

                        strict_pass = bool(gate1 and gate2 and g3_ok)
                        rec = {
                            "matrix": mname, "family": family, "ptype": ptype,
                            "dim": dim, "hdr_nnz": hdr_nnz, "nev": nev,
                            "tol": args.tol, "abs_tol": args.abs_tol,
                            "mpi_ranks": args.mpi_ranks, "omp_threads": args.omp_threads,
                            "mem_limit_gb": args.mem_limit_gb, "timeout_sec": args.timeout,
                            "cand_id": cand["id"], "cand_name": cand["name"],
                            "compw_method": cand["compw_method"],
                            "diag_scale": int(cand["diag_scale"]),
                            "block_ratio": cand["block_ratio"],
                            "init_mult": cand["init_mult"],
                            "max_mult": cand["max_mult"],
                            "cg_iter": cand["cg_iter"],
                            "cg_shift": cand["cg_shift"],
                            "rc": r0["rc"], "status": r0["status"], "timed_out": r0["timed_out"],
                            "conv": r0["conv"], "iters": r0["iters"],
                            "solve_time": med_time, "wall_time": r0["wall_time"],
                            "max_res": r0["max_res"], "max_rel": r0["max_rel"],
                            "res_is_scaled_space": bool(cand["diag_scale"]),
                            "peak_rss_gb": r0["peak_rss_gb"],
                            "gate1_status_rss": gate1, "gate2_res": gate2,
                            "gate3_no_missed_modes": g3_ok, "gate3_source": g3_src,
                            "missed_modes": missed, "max_eig_rel_err": max_e_err,
                            "strict_pass": strict_pass,
                            "par2_sec": med_time if (strict_pass and med_time is not None) else 2.0 * args.timeout,
                            "err_msg": r0["err_msg"],
                            "eigs": r0["eigs"][:nev] if g3_src == "pending_envelope" else [],
                        }
                        group_records.append(rec)

                    if group_records and group_records[0]["gate3_source"] == "pending_envelope":
                        apply_envelope_gate_for_group(group_records, nev, args.eig_rel_tol)
                        for r in group_records:
                            r["eigs"] = []  # Strip bulky eigenvalue arrays after envelope verification

                    with open(runs_path, "a", encoding="utf-8") as rf:
                        for r in group_records:
                            rf.write(json.dumps(r) + "\n")

                    n_pass = sum(1 for r in group_records if r["strict_pass"])
                    n_fc = sum(1 for r in group_records if r["gate1_status_rss"] and not r["strict_pass"])
                    best_t = min((r["solve_time"] for r in group_records if r["strict_pass"] and r["solve_time"] is not None), default=None)
                    print(f"  [{mname:14s} {ptype} nev={nev:3d}] done={len(group_records):2d} strict_pass={n_pass:2d} caught_fc={n_fc} best={best_t}", flush=True)
            finally:
                if del_a and os.path.exists(mtx_a):
                    os.remove(mtx_a)
                if del_b and os.path.exists(mtx_b):
                    os.remove(mtx_b)
    finally:
        if own_tmp and tmp_base.exists():
            shutil.rmtree(tmp_base, ignore_errors=True)

    print(f"[DONE] Saved dataset under {out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
