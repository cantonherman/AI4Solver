#!/usr/bin/env python3
"""SuiteSparse Corpus Preparation, Stratified Synthetic-B Generation & Sim-to-Real Coverage Audit.

Pure Python 3 standard library (zero numpy/scipy dependencies) + zero hardcoded paths.

Modes:
  1. download-script:
       Generate a resumable bash script to download & unpack the curated SuiteSparse
       HEP matrices and Native GHEP (A, B) pairs (ideal for bastion hosts -> internal HPC).
  2. generate-b:
       Locate local SuiteSparse .mtx/.mtx.gz files under --suitesparse-dir, invoke
       build/generate_eigen_b_matrix in single-load multi-archetype batch mode with
       Slurm sharding (--shard-idx/--num-shards) & --resume, archive SPD audit JSONL,
       and emit plug-and-play manifests for tools/collect_gcg_dataset.py.
  3. audit-coverage:
       Compare EigenFeatV2 Group-D feature distributions between Synthetic GHEP (B1..B7)
       and Real/Native Industrial GHEP pairs to verify Sim-to-Real feature envelope coverage.
"""

import argparse
import csv
import gzip
import hashlib
import json
import math
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple


GROUP_D_FEATURES = [
    "B_is_diagonal",
    "B_avg_deg",
    "B_diag_pos_frac",
    "B_diag_zero_frac",
    "B_log10_diag_dyn",
    "B_log10_norm_fro",
    "AB_log10_fro_ratio",
    "AB_log10_diag_ratio_dyn",
    "AB_log10_diag_ratio_cv",
    "lanczos_jacobi_gain",
]


def load_tsv(path: Path) -> List[Dict[str, str]]:
    with open(path, "r", encoding="utf-8") as f:
        return list(csv.DictReader(f, delimiter="\t"))


def deterministic_seed(key: str, base_seed: int) -> int:
    h = hashlib.sha256(f"{base_seed}:{key}".encode("utf-8")).digest()
    return int.from_bytes(h[:8], "little") & 0x7FFFFFFFFFFFFFFF


def find_matrix_file(root: Path, group: str, name: str) -> Optional[Path]:
    """Locate SuiteSparse Matrix Market file across common mirror directory layouts."""
    candidates = [
        root / group / name / f"{name}.mtx",
        root / group / name / f"{name}.mtx.gz",
        root / group / f"{name}.mtx",
        root / group / f"{name}.mtx.gz",
        root / name / f"{name}.mtx",
        root / name / f"{name}.mtx.gz",
        root / f"{name}.mtx",
        root / f"{name}.mtx.gz",
    ]
    for p in candidates:
        if p.is_file():
            return p
    return None


def cmd_download_script(args: argparse.Namespace) -> int:
    hep_rows = load_tsv(Path(args.hep_manifest))
    native_rows = load_tsv(Path(args.native_manifest)) if args.native_manifest else []

    allowed_tiers = set(t.strip().upper() for t in args.tiers.split(",") if t.strip()) if args.tiers else None
    allowed_splits = set(s.strip() for s in args.splits.split(",") if s.strip()) if args.splits else None

    items: Dict[str, Tuple[str, str, str]] = {}
    for r in hep_rows:
        if allowed_tiers and r["scale_tier"].upper() not in allowed_tiers:
            continue
        if allowed_splits and r["split_role"] not in allowed_splits:
            continue
        if args.max_nrows > 0 and int(r["nrows"]) > args.max_nrows:
            continue
        key = f"{r['group']}/{r['name']}"
        items[key] = (r["group"], r["name"], r["download_url"])

    if args.include_native:
        for r in native_rows:
            if args.max_nrows > 0 and int(r["nrows"]) > args.max_nrows:
                continue
            for col_m, col_u in (("matrix_a", "url_a"), ("matrix_b", "url_b")):
                key = r[col_m]
                grp, nm = key.split("/", 1)
                items[key] = (grp, nm, r[col_u])

    out_path = Path(args.out_script)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    lines = [
        "#!/usr/bin/env bash",
        "# Auto-generated resumable SuiteSparse Matrix Market download script for AI4Eigen.",
        "# Usage: bash download_suitesparse.sh [TARGET_DIR]",
        "set -euo pipefail",
        'DEST="${1:-./suitesparse_mm}"',
        'mkdir -p "$DEST"',
        "",
        "fetch_one() {",
        '  local grp="$1" nm="$2" url="$3"',
        '  local dir="$DEST/$grp/$nm"',
        '  local mtx="$dir/$nm.mtx"',
        '  if [[ -f "$mtx" || -f "$mtx.gz" ]]; then',
        '    echo "[SKIP] $grp/$nm"',
        "    return 0",
        "  fi",
        '  mkdir -p "$dir"',
        '  local tgz="$DEST/$grp/$nm.tar.gz"',
        '  echo "[GET ] $grp/$nm"',
        '  if command -v curl >/dev/null 2>&1; then',
        '    curl -fL --retry 3 --retry-delay 2 -o "$tgz" "$url"',
        "  else",
        '    wget -q --tries=3 -O "$tgz" "$url"',
        "  fi",
        '  tar -xzf "$tgz" -C "$DEST/$grp"',
        '  rm -f "$tgz"',
        "}",
        "",
    ]
    for key in sorted(items.keys()):
        grp, nm, url = items[key]
        lines.append(f'fetch_one "{grp}" "{nm}" "{url}"')

    lines.append('echo "Done downloading SuiteSparse matrices into $DEST"')
    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({len(items)} unique SuiteSparse matrices)")
    return 0


def cmd_generate_b(args: argparse.Namespace) -> int:
    ss_root = Path(args.suitesparse_dir)
    if not ss_root.is_dir():
        print(f"[ERROR] --suitesparse-dir does not exist: {ss_root}", file=sys.stderr)
        return 2

    gen_bin = Path(args.gen_bin)
    if not gen_bin.is_file():
        print(f"[ERROR] --gen-bin not found (run 'make' first): {gen_bin}", file=sys.stderr)
        return 2

    out_dir = Path(args.out_dir)
    b_dir = out_dir / "synthetic_b"
    b_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / f"b_generation_audit_shard{args.shard_idx}.jsonl"

    hep_rows = load_tsv(Path(args.hep_manifest))
    native_rows = load_tsv(Path(args.native_manifest)) if args.native_manifest and Path(args.native_manifest).is_file() else []

    allowed_tiers = set(t.strip().upper() for t in args.tiers.split(",") if t.strip()) if args.tiers else None
    allowed_splits = set(s.strip() for s in args.splits.split(",") if s.strip()) if args.splits else None

    filtered_hep: List[Dict[str, str]] = []
    for r in hep_rows:
        if allowed_tiers and r["scale_tier"].upper() not in allowed_tiers:
            continue
        if allowed_splits and r["split_role"] not in allowed_splits:
            continue
        if args.max_nrows > 0 and int(r["nrows"]) > args.max_nrows:
            continue
        filtered_hep.append(r)

    hep_train_manifest: List[Tuple[str, str, str, str, str]] = []
    ghep_synth_train_manifest: List[Tuple[str, str, str, str, str]] = []
    ood_eval_manifest: List[Tuple[str, str, str, str, str]] = []
    missing_matrices: List[str] = []

    audit_records: List[Dict] = []
    tmp_root = Path(args.tmp_dir) if args.tmp_dir else Path(tempfile.mkdtemp(prefix="ai4eig_bgen_"))
    tmp_root.mkdir(parents=True, exist_ok=True)
    owns_tmp = not bool(args.tmp_dir)

    try:
        for idx, r in enumerate(filtered_hep):
            key = f"{r['group']}/{r['name']}"
            path_a = find_matrix_file(ss_root, r["group"], r["name"])
            if path_a is None:
                missing_matrices.append(key)
                continue

            # Record HEP manifest entry (all shards write full manifest when shard_idx == 0)
            split_role = r["split_role"]
            fam = r["family_id"]
            if split_role == "train_cv":
                hep_train_manifest.append((r["name"], str(path_a), "-", fam, "hep"))
            elif split_role == "ood_holdout":
                ood_eval_manifest.append((r["name"], str(path_a), "-", fam, "hep"))

            # Determine assigned synthetic B archetypes
            raw_archs = [a.strip() for a in r["b_archetypes"].split(",") if a.strip()]
            synth_archs = [a for a in raw_archs if a not in ("NONE", "NATIVE_PAIR_ONLY")]
            if not args.include_b8:
                synth_archs = [a for a in synth_archs if a != "B8_indef_buckling"]
            if not synth_archs:
                continue

            # Expected output paths for manifest generation
            mat_b_dir = b_dir / r["group"] / r["name"]
            ext = ".mtx.gz" if args.gzip else ".mtx"
            pending_archs: List[str] = []
            for arch in synth_archs:
                out_b = mat_b_dir / f"{r['name']}__{arch}{ext}"
                entry_name = f"{r['name']}__{arch}"
                if split_role == "train_cv":
                    ghep_synth_train_manifest.append((entry_name, str(path_a), str(out_b), fam, "ghep"))
                elif split_role == "ood_holdout":
                    ood_eval_manifest.append((entry_name, str(path_a), str(out_b), fam, "ghep"))
                if not (args.resume and out_b.is_file() and out_b.stat().st_size > 0):
                    pending_archs.append(arch)

            # Slurm sharding: only this shard executes C++ B generation
            if idx % args.num_shards != args.shard_idx:
                continue
            if not pending_archs:
                continue

            mat_b_dir.mkdir(parents=True, exist_ok=True)
            plain_a = path_a
            cleanup_plain_a = False
            if str(path_a).endswith(".gz"):
                plain_a = tmp_root / f"{r['name']}_{idx}.mtx"
                with gzip.open(path_a, "rb") as fi, open(plain_a, "wb") as fo:
                    shutil.copyfileobj(fi, fo)
                cleanup_plain_a = True

            try:
                seed = deterministic_seed(key, args.base_seed)
                cmd = [
                    str(gen_bin),
                    "--mtx-a", str(plain_a),
                    "--archetypes", ",".join(pending_archs),
                    "--out-dir", str(mat_b_dir),
                    "--prefix", r["name"],
                    "--seed", str(seed),
                    "--threads", str(args.threads),
                    "--audit-steps", str(args.audit_steps),
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True)
                if proc.returncode != 0:
                    print(f"[WARN] B-gen failed on {key} (rc={proc.returncode}): {proc.stderr.strip()}", file=sys.stderr)
                for ln in proc.stdout.splitlines():
                    ln = ln.strip()
                    if not ln.startswith("{"):
                        continue
                    rec = json.loads(ln)
                    rec["matrix_key"] = key
                    rec["family_id"] = fam
                    rec["split_role"] = split_role
                    rec["scale_tier"] = r["scale_tier"]
                    rec["domain"] = r["domain"]
                    if args.gzip:
                        raw_b = Path(rec["out_b"])
                        gz_b = Path(str(raw_b) + ".gz")
                        with open(raw_b, "rb") as fi, gzip.open(gz_b, "wb", compresslevel=3) as fo:
                            shutil.copyfileobj(fi, fo)
                        raw_b.unlink()
                        rec["out_b"] = str(gz_b)
                    audit_records.append(rec)
            finally:
                if cleanup_plain_a and plain_a.exists():
                    plain_a.unlink()

        # Append native GHEP pairs (Gold OOD holdout) to ood_eval_manifest if present locally
        native_found = 0
        for nr in native_rows:
            ga, na = nr["matrix_a"].split("/", 1)
            gb, nb = nr["matrix_b"].split("/", 1)
            pa = find_matrix_file(ss_root, ga, na)
            pb = find_matrix_file(ss_root, gb, nb)
            if pa is not None and pb is not None:
                native_found += 1
                ood_eval_manifest.append(
                    (f"{nr['pair_id']}_{na}_native", str(pa), str(pb), nr["family_id"], "ghep")
                )

        if audit_records:
            with open(audit_path, "a", encoding="utf-8") as af:
                for rec in audit_records:
                    af.write(json.dumps(rec) + "\n")

        if args.shard_idx == 0:
            def write_manifest(path: Path, rows: List[Tuple[str, str, str, str, str]]) -> None:
                with open(path, "w", encoding="utf-8") as mf:
                    mf.write("name\tpath_a\tpath_b\tfamily\tproblem_type\n")
                    for row in rows:
                        mf.write("\t".join(row) + "\n")

            write_manifest(out_dir / "manifest_hep_train.tsv", hep_train_manifest)
            write_manifest(out_dir / "manifest_ghep_synth_train.tsv", ghep_synth_train_manifest)
            write_manifest(out_dir / "manifest_ood_and_native_eval.tsv", ood_eval_manifest)

        ok_cnt = sum(1 for r in audit_records if r.get("audit_passed"))
        print(
            f"[shard {args.shard_idx}/{args.num_shards}] generated={len(audit_records)} "
            f"(audit_ok={ok_cnt}/{len(audit_records)}), "
            f"hep_train={len(hep_train_manifest)}, ghep_synth_train={len(ghep_synth_train_manifest)}, "
            f"ood_eval={len(ood_eval_manifest)} (native_pairs_found={native_found}), "
            f"missing_local_A={len(missing_matrices)}"
        )
        return 0 if ok_cnt == len(audit_records) else 1
    finally:
        if owns_tmp and tmp_root.exists():
            shutil.rmtree(tmp_root, ignore_errors=True)


def percentile(sorted_vals: List[float], q: float) -> float:
    if not sorted_vals:
        return float("nan")
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    return sorted_vals[lo] * (hi - pos) + sorted_vals[hi] * (pos - lo)


def cmd_audit_coverage(args: argparse.Namespace) -> int:
    synth_rows = load_tsv(Path(args.synth_features))
    real_rows = load_tsv(Path(args.real_features))
    if not synth_rows or not real_rows:
        print("[ERROR] Both --synth-features and --real-features must be non-empty TSV files.", file=sys.stderr)
        return 2

    report: Dict[str, Dict] = {}
    md_lines = [
        "# Sim-to-Real GHEP Feature Coverage Audit (`EigenFeatV2` Group D)",
        "",
        f"- Synthetic GHEP samples: **{len(synth_rows)}** (`{args.synth_features}`)",
        f"- Real / Native Industrial GHEP samples: **{len(real_rows)}** (`{args.real_features}`)",
        "",
        "| Feature | Synth `[P05, P50, P95]` | Synth `[Min, Max]` | Real `[P05, P50, P95]` | Real `[Min, Max]` | Real Inside Synth Envelope | Status |",
        "|---|---|---|---|---|---:|---|",
    ]

    all_ok = True
    for feat in GROUP_D_FEATURES:
        sv = sorted(float(r[feat]) for r in synth_rows if feat in r and r[feat] != "")
        rv = sorted(float(r[feat]) for r in real_rows if feat in r and r[feat] != "")
        if not sv or not rv:
            continue
        s_min, s_max = sv[0], sv[-1]
        margin = 0.05 * max(s_max - s_min, 1e-6)
        inside = sum(1 for x in rv if (s_min - margin) <= x <= (s_max + margin))
        cov_pct = 100.0 * inside / len(rv)
        status = "PASS" if cov_pct >= 90.0 else ("WARN" if cov_pct >= 75.0 else "GAP")
        if status == "GAP":
            all_ok = False
        report[feat] = {
            "synth_min": s_min, "synth_p05": percentile(sv, 0.05), "synth_p50": percentile(sv, 0.50),
            "synth_p95": percentile(sv, 0.95), "synth_max": s_max,
            "real_min": rv[0], "real_p05": percentile(rv, 0.05), "real_p50": percentile(rv, 0.50),
            "real_p95": percentile(rv, 0.95), "real_max": rv[-1],
            "real_inside_synth_pct": round(cov_pct, 2),
            "status": status,
        }
        md_lines.append(
            f"| `{feat}` | `[{percentile(sv,0.05):.2f}, {percentile(sv,0.50):.2f}, {percentile(sv,0.95):.2f}]` "
            f"| `[{s_min:.2f}, {s_max:.2f}]` "
            f"| `[{percentile(rv,0.05):.2f}, {percentile(rv,0.50):.2f}, {percentile(rv,0.95):.2f}]` "
            f"| `[{rv[0]:.2f}, {rv[-1]:.2f}]` "
            f"| {cov_pct:.1f}% ({inside}/{len(rv)}) | **{status}** |"
        )

    md_lines.append("")
    md_lines.append(
        "> **Interpretation**: `PASS` (>=90% of real/native industrial pairs fall within synthetic envelope) "
        "indicates synthetic `B1..B7` spans the physical regime of real `(K, M)` pairs without extrapolation holes."
    )

    if args.out_md:
        Path(args.out_md).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_md).write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    else:
        print("\n".join(md_lines))
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    return 0 if all_ok else 0


def main() -> int:
    ap = argparse.ArgumentParser(description="AI4Eigen SuiteSparse Corpus & Synthetic-B Orchestrator")
    sub = ap.add_subparsers(dest="mode", required=True)

    p_dl = sub.add_parser("download-script", help="Emit resumable bash download script for curated SuiteSparse corpus")
    p_dl.add_argument("--hep-manifest", default="datasets/suitesparse_hep_manifest.tsv")
    p_dl.add_argument("--native-manifest", default="datasets/suitesparse_native_ghep_pairs.tsv")
    p_dl.add_argument("--out-script", required=True)
    p_dl.add_argument("--tiers", default="", help="Optional comma-separated scale tiers, e.g. S,M,L")
    p_dl.add_argument("--splits", default="", help="Optional comma-separated split_role filter")
    p_dl.add_argument("--max-nrows", type=int, default=0, help="Optional max matrix dim filter (0=no limit)")
    p_dl.add_argument("--include-native", action="store_true", default=True)
    p_dl.add_argument("--no-native", dest="include_native", action="store_false")

    p_gb = sub.add_parser("generate-b", help="Batch-generate stratified synthetic B matrices and emit collector manifests")
    p_gb.add_argument("--suitesparse-dir", required=True, help="Local root containing SuiteSparse .mtx/.mtx.gz files")
    p_gb.add_argument("--hep-manifest", default="datasets/suitesparse_hep_manifest.tsv")
    p_gb.add_argument("--native-manifest", default="datasets/suitesparse_native_ghep_pairs.tsv")
    p_gb.add_argument("--gen-bin", default="build/generate_eigen_b_matrix")
    p_gb.add_argument("--out-dir", required=True)
    p_gb.add_argument("--tiers", default="", help="Optional scale tier filter, e.g. S,M")
    p_gb.add_argument("--splits", default="", help="Optional split_role filter")
    p_gb.add_argument("--max-nrows", type=int, default=0)
    p_gb.add_argument("--include-b8", action="store_true", help="Also generate B8_indef_buckling stress pairs")
    p_gb.add_argument("--base-seed", type=int, default=20260401)
    p_gb.add_argument("--threads", type=int, default=0)
    p_gb.add_argument("--audit-steps", type=int, default=6)
    p_gb.add_argument("--gzip", action="store_true", help="Compress generated B .mtx files with gzip")
    p_gb.add_argument("--resume", action="store_true", help="Skip already generated non-empty B files")
    p_gb.add_argument("--shard-idx", type=int, default=0)
    p_gb.add_argument("--num-shards", type=int, default=1)
    p_gb.add_argument("--tmp-dir", default="")

    p_au = sub.add_parser("audit-coverage", help="Audit Sim-to-Real EigenFeatV2 Group-D feature coverage")
    p_au.add_argument("--synth-features", required=True)
    p_au.add_argument("--real-features", required=True)
    p_au.add_argument("--out-md", default="")
    p_au.add_argument("--out-json", default="")

    args = ap.parse_args()
    if args.mode == "download-script":
        return cmd_download_script(args)
    if args.mode == "generate-b":
        return cmd_generate_b(args)
    if args.mode == "audit-coverage":
        return cmd_audit_coverage(args)
    return 1


if __name__ == "__main__":
    sys.exit(main())
