#pragma once

// AI4Eigen Core Candidate Policy, Scale-Invariant Materialization, Safety Masking,
// Risk-Aware Selection (V1 & V2), and 3-Layer Option Precedence Merger.
//
// Design principles:
//   - Decoupled pure C++17 header (zero external solver or ABI dependencies; never touches reserved[]).
//   - Encodes all Issue #1 verified NCSolver 3.7.3+ guardrails:
//       * P0-1: Hard-mask diag_scale=true on HEP until Gcg.h (B' = D -> D^2) fix lands.
//       * P0-3: Never emit --eps_gcg_shift_mat (transforms problem spectrum without back-transform).
//       * Q5:   Hard-mask compw_method=direct on singular/non-SPD/OOM-risk matrices (uncaught throw).
//       * Precedence: NCS defaults < AI recommended < user explicit (separate fallback on AI failure).

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace ai4eigen {

using OptionMap = std::map<std::string, std::string>;

struct EigenTaskContext {
    int dim = 0;
    int nev = 10;
    bool isGhep = false;
    double tol = 1e-6;
    double absTol = 1e-12;
    int mpiRanks = 1;
    int ompThreads = 1;
    double memPerNodeGb = 64.0;
};

struct MatrixSafetySignals {
    double diagPosFrac = 1.0;        // Fraction of rows with a_ii > 0
    double diagZeroFrac = 0.0;       // Fraction of rows with |a_ii| <= zero_thr
    double estFillMemRatio = 0.0;    // Estimated LDL factor memory / node memory budget
    double lanczosRawLminRatio = 0.0;// r_min / |r_max| from Group C (detects negative/near-zero spectrum)
    double bDiagPosFrac = 1.0;       // GHEP only: fraction of rows with b_ii > 0
};

struct GcgCandidateTemplate {
    int id = 0;
    std::string name;
    std::string compwMethod = "bcg"; // "bcg" or "direct"
    bool diagScale = false;
    double blockRatio = 0.0;         // 0.0 => let GCG auto-compute block_size/nev_init/nev_max
    double initMult = 0.0;
    double maxMult = 0.0;
    int cgIter = 20;                 // Active only when compwMethod == "bcg"
    int cgShift = 0;                 // Active only when compwMethod == "bcg"
};

struct MaterializedGcgOptions {
    int candidateId = 0;
    std::string candidateName;
    OptionMap options;
    int resolvedBlockSize = 0; // 0 means auto (unset)
    int resolvedNevInit = 0;
    int resolvedNevMax = 0;
};

struct SafetyMaskConfig {
    bool hepDiagScaleFixed = false;       // Flip to true ONLY after Gcg.h B'=D^2 fix is verified
    bool blockDirectOnNonPosDiag = true;  // Conservative guard against singular/semi-definite LDL crash
    bool blockDirectOnZeroDiag = true;
    double maxDirectMemRatio = 0.65;      // Block direct if estimated factor RAM exceeds 65% of budget
    bool enableIndefiniteBOrth = true;    // Auto-select a_orth / l2_orth when GHEP has indefinite B
};

struct SafetyMaskReport {
    int totalCandidates = 0;
    int allowedCount = 0;
    int maskedHepDiagScale = 0;
    int maskedDirectSafety = 0;
    int maskedUserLocked = 0;
    bool usedEmergencyFallback = false;
};

struct RiskSelectionConfig {
    bool useTwoHeadRisk = false; // V1: false (single-head log10 PAR-2); V2: true (P_valid * T_hat + (1-P)*pen)
    double minProbValid = 0.85;  // Hard feasibility floor in V2 mode
    double penaltySec = 600.0;   // Failure penalty T_penalty in seconds
};

struct SelectionResult {
    int selectedIndex = -1; // Index into candidates vector
    double bestScore = std::numeric_limits<double>::infinity();
    bool relaxedProbFloor = false;
};

// Build the exact 48 structured scale-invariant GCG candidate templates (24 bcg + 24 direct).
// Candidate 0 is always the exact NCSolver default (bcg, diag_scale=false, auto subspace, cg_iter=20, cg_shift=0).
inline std::vector<GcgCandidateTemplate> BuildDefaultGcgCandidates48() {
    std::vector<GcgCandidateTemplate> cands;
    cands.reserve(48);
    int id = 0;

    // 1) bcg subspace: 24 candidates = diag_scale(2) x subspace(4) x cg_cfg(3)
    struct SubCfg { const char* tag; double br; double im; double mm; };
    const SubCfg bcgSubs[4] = {
        {"auto", 0.0,  0.0, 0.0},
        {"b25",  0.25, 1.5, 2.5},
        {"b50",  0.50, 2.0, 3.0},
        {"b100", 1.00, 3.0, 4.0},
    };
    struct CgCfg { const char* tag; int it; int sh; };
    const CgCfg cgCfgs[3] = {
        {"c20s0", 20, 0},
        {"c50s0", 50, 0},
        {"c40s1", 40, 1},
    };

    for (int dsIdx = 0; dsIdx < 2; ++dsIdx) {
        const bool ds = (dsIdx == 1);
        for (const auto& sub : bcgSubs) {
            for (const auto& cg : cgCfgs) {
                GcgCandidateTemplate t;
                t.id = id++;
                t.compwMethod = "bcg";
                t.diagScale = ds;
                t.blockRatio = sub.br;
                t.initMult = sub.im;
                t.maxMult = sub.mm;
                t.cgIter = cg.it;
                t.cgShift = cg.sh;
                std::ostringstream oss;
                oss << "GCG_BCG_" << (ds ? "ds1_" : "ds0_") << sub.tag << "_" << cg.tag;
                t.name = oss.str();
                cands.push_back(t);
            }
        }
    }

    // 2) direct subspace: 24 candidates = diag_scale(2) x block_ratio(6) x width_tier(2)
    const double dirRatios[6] = {0.0, 0.20, 0.35, 0.50, 0.75, 1.00};
    const char* dirRatioTags[6] = {"auto", "b20", "b35", "b50", "b75", "b100"};
    struct WidthTier { const char* tag; double im; double mm; };
    const WidthTier tiers[2] = {
        {"m3", 2.0, 3.0},
        {"m4", 2.5, 4.0},
    };

    for (int dsIdx = 0; dsIdx < 2; ++dsIdx) {
        const bool ds = (dsIdx == 1);
        for (int ri = 0; ri < 6; ++ri) {
            for (int ti = 0; ti < 2; ++ti) {
                GcgCandidateTemplate t;
                t.id = id++;
                t.compwMethod = "direct";
                t.diagScale = ds;
                if (ri == 0) {
                    // For auto block_ratio, tier 0 leaves all subspace params auto;
                    // tier 1 uses explicit compact 2*nev/3*nev cap with auto-like block 0.25.
                    t.blockRatio = (ti == 0) ? 0.0 : 0.25;
                    t.initMult = (ti == 0) ? 0.0 : 1.5;
                    t.maxMult = (ti == 0) ? 0.0 : 2.5;
                } else {
                    t.blockRatio = dirRatios[ri];
                    t.initMult = tiers[ti].im;
                    t.maxMult = tiers[ti].mm;
                }
                t.cgIter = 20;
                t.cgShift = 0; // Mutually exclusive with direct
                std::ostringstream oss;
                oss << "GCG_DIR_" << (ds ? "ds1_" : "ds0_")
                    << (ri == 0 && ti == 1 ? "b25_m25" : (std::string(dirRatioTags[ri]) + "_" + tiers[ti].tag));
                t.name = oss.str();
                cands.push_back(t);
            }
        }
    }
    return cands;
}

// Materialize a scale-invariant template into legal NCSEigenSolver options for (ctx.nev, ctx.dim).
inline MaterializedGcgOptions MaterializeCandidate(const GcgCandidateTemplate& tmpl,
                                                   const EigenTaskContext& ctx,
                                                   const MatrixSafetySignals& safety = MatrixSafetySignals{},
                                                   const SafetyMaskConfig& maskCfg = SafetyMaskConfig{}) {
    MaterializedGcgOptions out;
    out.candidateId = tmpl.id;
    out.candidateName = tmpl.name;

    out.options["--eps_gcg_compw_method"] = tmpl.compwMethod;
    out.options["--eps_gcg_diag_scale"] = tmpl.diagScale ? "true" : "false";

    if (tmpl.compwMethod == "bcg") {
        out.options["--eps_gcg_cg_iter"] = std::to_string(std::max(1, tmpl.cgIter));
        out.options["--eps_gcg_cg_shift"] = std::to_string(tmpl.cgShift != 0 ? 1 : 0);
    }

    const int safeNev = std::max(1, ctx.nev);
    const int safeDim = std::max(safeNev, ctx.dim > 0 ? ctx.dim : safeNev * 10);

    if (tmpl.blockRatio > 0.0) {
        int bs = static_cast<int>(std::lround(static_cast<double>(safeNev) * tmpl.blockRatio));
        bs = std::clamp(bs, 1, safeNev);

        int ni = static_cast<int>(std::lround(static_cast<double>(safeNev) * tmpl.initMult));
        ni = std::max({3 * bs, safeNev, ni});
        ni = std::min(ni, safeDim);
        // Ensure invariant bs <= ni / 3 if dim severely constrains ni
        if (safeDim >= 3 && bs > ni / 3) {
            bs = std::max(1, ni / 3);
        }

        int nm = static_cast<int>(std::lround(static_cast<double>(safeNev) * tmpl.maxMult));
        nm = std::max({ni + bs, 2 * safeNev, nm});
        nm = std::min(nm, safeDim);
        if (nm < ni) {
            nm = ni;
        }

        out.resolvedBlockSize = bs;
        out.resolvedNevInit = ni;
        out.resolvedNevMax = nm;
        out.options["--eps_gcg_block_size"] = std::to_string(bs);
        out.options["--eps_gcg_nev_init"] = std::to_string(ni);
        out.options["--eps_gcg_nev_max"] = std::to_string(nm);
    }

    // Optional indefinite-B orthogonalization guidance for GHEP
    if (maskCfg.enableIndefiniteBOrth && ctx.isGhep && safety.bDiagPosFrac < 1.0) {
        if (safety.diagPosFrac >= 1.0 && safety.diagZeroFrac <= 0.0) {
            out.options["--eps_gcg_a_orth"] = "true";
        } else {
            out.options["--eps_gcg_l2_orth"] = "true";
        }
    }
    return out;
}

inline bool MatchesUserLocks(const GcgCandidateTemplate& tmpl, const OptionMap& userExplicit) {
    auto itCompw = userExplicit.find("--eps_gcg_compw_method");
    if (itCompw != userExplicit.end() && itCompw->second != tmpl.compwMethod) {
        return false;
    }
    auto itDs = userExplicit.find("--eps_gcg_diag_scale");
    if (itDs != userExplicit.end()) {
        const bool wantDs = (itDs->second == "true" || itDs->second == "1");
        if (wantDs != tmpl.diagScale) {
            return false;
        }
    }
    if (tmpl.compwMethod == "bcg") {
        auto itShift = userExplicit.find("--eps_gcg_cg_shift");
        if (itShift != userExplicit.end()) {
            const int wantSh = (itShift->second == "1" || itShift->second == "true") ? 1 : 0;
            if (wantSh != tmpl.cgShift) {
                return false;
            }
        }
    }
    return true;
}

// Apply safety masks + user-locked filtering BEFORE EPM candidate ranking.
inline std::vector<int> FilterAndMaskCandidates(const std::vector<GcgCandidateTemplate>& candidates,
                                                const EigenTaskContext& ctx,
                                                const MatrixSafetySignals& safety,
                                                const OptionMap& userExplicit,
                                                const SafetyMaskConfig& cfg,
                                                SafetyMaskReport* reportOut = nullptr) {
    SafetyMaskReport rep;
    rep.totalCandidates = static_cast<int>(candidates.size());

    const bool blockDirect =
        (cfg.blockDirectOnNonPosDiag && safety.diagPosFrac < 1.0) ||
        (cfg.blockDirectOnZeroDiag && safety.diagZeroFrac > 0.0) ||
        (safety.estFillMemRatio > cfg.maxDirectMemRatio);

    std::vector<int> allowed;
    allowed.reserve(candidates.size());
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        const auto& c = candidates[static_cast<std::size_t>(i)];

        // Hard Mask 1 (Issue #1 P0-1): forbid diag_scale=true on HEP until Gcg.h fix lands
        if (!ctx.isGhep && !cfg.hepDiagScaleFixed && c.diagScale) {
            rep.maskedHepDiagScale++;
            continue;
        }
        // Hard Mask 2 (Issue #1 Q5): protect against uncaught direct LDL crash / OOM
        if (blockDirect && c.compwMethod == "direct") {
            rep.maskedDirectSafety++;
            continue;
        }
        // Respect user-explicit sub-parameter locks
        if (!MatchesUserLocks(c, userExplicit)) {
            rep.maskedUserLocked++;
            continue;
        }
        allowed.push_back(i);
    }

    // Emergency fallback if user locks conflict with safety masks:
    // Still strictly preserve Hard Mask 1 (never produce silently wrong HEP eigenvalues!),
    // relax user lock / direct mask only to guarantee at least one safe bcg candidate.
    if (allowed.empty() && !candidates.empty()) {
        rep.usedEmergencyFallback = true;
        for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
            const auto& c = candidates[static_cast<std::size_t>(i)];
            if (!ctx.isGhep && !cfg.hepDiagScaleFixed && c.diagScale) {
                continue;
            }
            if (c.compwMethod == "bcg") {
                allowed.push_back(i);
                break;
            }
        }
        if (allowed.empty()) {
            allowed.push_back(0);
        }
    }

    rep.allowedCount = static_cast<int>(allowed.size());
    if (reportOut != nullptr) {
        *reportOut = rep;
    }
    return allowed;
}

// Rank allowed candidates using either V1 (single-head log10 PAR-2) or V2 (risk-adjusted PAR-2).
inline SelectionResult SelectBestCandidate(const std::vector<int>& allowedIndices,
                                           const std::vector<double>& predLog10Time,
                                           const std::vector<double>& predProbValid,
                                           const RiskSelectionConfig& cfg = RiskSelectionConfig{}) {
    SelectionResult res;
    if (allowedIndices.empty()) {
        return res;
    }

    if (!cfg.useTwoHeadRisk || predProbValid.size() != predLog10Time.size()) {
        for (int idx : allowedIndices) {
            if (idx < 0 || idx >= static_cast<int>(predLog10Time.size())) {
                continue;
            }
            const double sc = predLog10Time[static_cast<std::size_t>(idx)];
            if (sc < res.bestScore) {
                res.bestScore = sc;
                res.selectedIndex = idx;
            }
        }
        return res;
    }

    // V2 Risk-Aware Selection: enforce P_valid >= minProbValid, score by expected PAR-2
    for (int idx : allowedIndices) {
        if (idx < 0 || idx >= static_cast<int>(predLog10Time.size())) {
            continue;
        }
        const double p = std::clamp(predProbValid[static_cast<std::size_t>(idx)], 0.0, 1.0);
        if (p < cfg.minProbValid) {
            continue;
        }
        const double tHat = std::pow(10.0, std::clamp(predLog10Time[static_cast<std::size_t>(idx)], -4.0, 6.0));
        const double expectedCost = p * tHat + (1.0 - p) * cfg.penaltySec;
        if (expectedCost < res.bestScore) {
            res.bestScore = expectedCost;
            res.selectedIndex = idx;
        }
    }

    // If no candidate meets the probability floor, pick the safest (highest P_valid) candidate
    if (res.selectedIndex < 0) {
        res.relaxedProbFloor = true;
        double bestP = -1.0;
        for (int idx : allowedIndices) {
            if (idx < 0 || idx >= static_cast<int>(predProbValid.size())) {
                continue;
            }
            const double p = std::clamp(predProbValid[static_cast<std::size_t>(idx)], 0.0, 1.0);
            if (p > bestP) {
                bestP = p;
                res.selectedIndex = idx;
                res.bestScore = 1.0 - p;
            }
        }
    }
    return res;
}

// 3-Layer Option Precedence Merger (resolves the KSP-PC Fallback-vs-Override Catch-22):
//   aiSucceeded == true : ncsDefaults < aiRecommended < userExplicit
//   aiSucceeded == false: ncsDefaults < aiFallback    < userExplicit
// Also strips forbidden problem-transforming keys (--eps_gcg_shift_mat) from AI output.
inline OptionMap MergeThreeLayerOptions(const OptionMap& ncsDefaults,
                                        const OptionMap& aiRecommended,
                                        const OptionMap& userExplicit,
                                        const OptionMap& aiFallback,
                                        bool aiSucceeded) {
    OptionMap merged = ncsDefaults;
    const OptionMap& middle = aiSucceeded ? aiRecommended : aiFallback;
    for (const auto& kv : middle) {
        if (aiSucceeded && kv.first == "--eps_gcg_shift_mat") {
            continue; // Hard guard: AI must never alter problem shift
        }
        merged[kv.first] = kv.second;
    }
    for (const auto& kv : userExplicit) {
        merged[kv.first] = kv.second;
    }
    return merged;
}

} // namespace ai4eigen
