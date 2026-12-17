// Unit tests for AI4Eigen C++17 core headers:
//   - include/eigen_feature_extractor.hpp
//   - include/eigen_candidate_policy.hpp
// Zero external dependencies; compiled with -O2 -std=c++17 -Wall -Wextra -Werror.

#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "eigen_b_generator.hpp"
#include "eigen_candidate_policy.hpp"
#include "eigen_feature_extractor.hpp"

namespace {

int gFailures = 0;

void Check(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "[FAIL] " << msg << "\n";
        gFailures++;
    }
}

struct SimpleCsr {
    int n = 0;
    std::vector<int> rp;
    std::vector<int> ci;
    std::vector<double> val;
};

// Build a 2D anisotropic weighted Laplacian (m x m grid) with varying diagonal scale
SimpleCsr Build2DGrid(int m, double anisoScale) {
    const int n = m * m;
    SimpleCsr g;
    g.n = n;
    g.rp.assign(static_cast<std::size_t>(n + 1), 0);
    std::vector<std::vector<std::pair<int, double>>> rows(static_cast<std::size_t>(n));
    for (int y = 0; y < m; ++y) {
        for (int x = 0; x < m; ++x) {
            const int u = y * m + x;
            const double w = 1.0 + anisoScale * static_cast<double>(x) / static_cast<double>(m);
            double diag = 0.0;
            auto addEdge = [&](int nx, int ny, double c) {
                if (nx >= 0 && nx < m && ny >= 0 && ny < m) {
                    const int v = ny * m + nx;
                    rows[static_cast<std::size_t>(u)].push_back({v, -c});
                    diag += c;
                }
            };
            addEdge(x - 1, y, w);
            addEdge(x + 1, y, w);
            addEdge(x, y - 1, 1.0);
            addEdge(x, y + 1, 1.0);
            rows[static_cast<std::size_t>(u)].push_back({u, diag + 0.01 * w});
        }
    }
    for (int i = 0; i < n; ++i) {
        auto& r = rows[static_cast<std::size_t>(i)];
        std::sort(r.begin(), r.end());
        g.rp[static_cast<std::size_t>(i + 1)] = g.rp[static_cast<std::size_t>(i)] + static_cast<int>(r.size());
        for (const auto& kv : r) {
            g.ci.push_back(kv.first);
            g.val.push_back(kv.second);
        }
    }
    return g;
}

SimpleCsr PermuteCsr(const SimpleCsr& in, unsigned seed) {
    const int n = in.n;
    std::vector<int> p(static_cast<std::size_t>(n)), invp(static_cast<std::size_t>(n));
    std::iota(p.begin(), p.end(), 0);
    std::mt19937 rng(seed);
    std::shuffle(p.begin(), p.end(), rng);
    for (int i = 0; i < n; ++i) {
        invp[static_cast<std::size_t>(p[static_cast<std::size_t>(i)])] = i;
    }
    SimpleCsr out;
    out.n = n;
    out.rp.assign(static_cast<std::size_t>(n + 1), 0);
    for (int ni = 0; ni < n; ++ni) {
        const int oi = p[static_cast<std::size_t>(ni)];
        std::vector<std::pair<int, double>> row;
        for (int k = in.rp[static_cast<std::size_t>(oi)]; k < in.rp[static_cast<std::size_t>(oi + 1)]; ++k) {
            row.push_back({invp[static_cast<std::size_t>(in.ci[static_cast<std::size_t>(k)])],
                           in.val[static_cast<std::size_t>(k)]});
        }
        std::sort(row.begin(), row.end());
        out.rp[static_cast<std::size_t>(ni + 1)] = out.rp[static_cast<std::size_t>(ni)] + static_cast<int>(row.size());
        for (const auto& kv : row) {
            out.ci.push_back(kv.first);
            out.val.push_back(kv.second);
        }
    }
    return out;
}

void TestFeatureExtractorBasicAndInvariance() {
    const SimpleCsr g = Build2DGrid(20, 100.0); // 400 x 400
    const SimpleCsr gp = PermuteCsr(g, 12345);

    const auto f1 = ai4eigen::ExtractEigenFeatures<int>(g.n, g.rp.data(), g.ci.data(), g.val.data());
    const auto f2 = ai4eigen::ExtractEigenFeatures<int>(gp.n, gp.rp.data(), gp.ci.data(), gp.val.data());

    Check(f1.names.size() == 50 && f1.values.size() == 50, "Expected 50 features (40 A + 10 B)");
    for (std::size_t i = 0; i < f1.values.size(); ++i) {
        Check(std::isfinite(f1.values[i]), "Feature must be finite: " + f1.names[i]);
    }

    // Group A (0..17) and Group C (26..39) must be machine-precision permutation-invariant
    for (std::size_t i = 0; i < 40; ++i) {
        if (i >= 18 && i < 26) continue; // Group B BFS may have tiny tie-break tolerance
        const double rel = std::abs(f1.values[i] - f2.values[i]) / std::max(std::abs(f1.values[i]), 1e-9);
        Check(rel < 1e-8, "Permutation drift too large on " + f1.names[i] + ": " + std::to_string(rel));
    }

    // Verify long long NzIdx instantiation + GHEP B-matrix extraction
    std::vector<long long> rp64(g.rp.begin(), g.rp.end());
    std::vector<long long> brp64(static_cast<std::size_t>(g.n + 1));
    std::vector<int> bci(static_cast<std::size_t>(g.n));
    std::vector<double> bval(static_cast<std::size_t>(g.n));
    for (int i = 0; i < g.n; ++i) {
        brp64[static_cast<std::size_t>(i)] = i;
        bci[static_cast<std::size_t>(i)] = i;
        bval[static_cast<std::size_t>(i)] = 1.0 + 0.1 * (i % 10);
    }
    brp64[static_cast<std::size_t>(g.n)] = g.n;
    const auto fg = ai4eigen::ExtractEigenFeatures<long long>(
        g.n, rp64.data(), g.ci.data(), g.val.data(), brp64.data(), bci.data(), bval.data());
    Check(fg.values[40] == 1.0, "B_is_present must be 1.0 for GHEP");
    Check(fg.values[41] == 1.0, "B_is_diagonal must be 1.0 for diagonal B");

    // Verify numerical hygiene on zero-diagonal & negative-definite indefinite matrix (rail_20209 class)
    SimpleCsr bad = g;
    for (int i = 0; i < bad.n; ++i) {
        for (int k = bad.rp[static_cast<std::size_t>(i)]; k < bad.rp[static_cast<std::size_t>(i + 1)]; ++k) {
            if (bad.ci[static_cast<std::size_t>(k)] == i) {
                bad.val[static_cast<std::size_t>(k)] = (i % 5 == 0) ? 0.0 : -1e-6 * bad.val[static_cast<std::size_t>(k)];
            }
        }
    }
    const auto fb = ai4eigen::ExtractEigenFeatures<int>(bad.n, bad.rp.data(), bad.ci.data(), bad.val.data());
    for (std::size_t i = 0; i < fb.values.size(); ++i) {
        Check(std::isfinite(fb.values[i]) && fb.values[i] >= -30.0 && fb.values[i] <= 30.0,
              "Outlier/NaN on singular-indefinite matrix: " + fb.names[i]);
    }
}

void TestCandidatePolicyAndGuards() {
    const auto cands = ai4eigen::BuildDefaultGcgCandidates48();
    Check(cands.size() == 48, "Expected exact 48 GCG candidates");
    Check(cands[0].compwMethod == "bcg" && !cands[0].diagScale && cands[0].blockRatio == 0.0 &&
              cands[0].cgIter == 20 && cands[0].cgShift == 0,
          "Candidate 0 must match exact NCSolver default");

    // Test legality of materialization across wide nev and tight dim
    const int nevs[6] = {1, 2, 5, 20, 50, 200};
    for (int nev : nevs) {
        ai4eigen::EigenTaskContext ctx;
        ctx.nev = nev;
        ctx.dim = std::max(nev * 2, 10);
        for (const auto& c : cands) {
            const auto mat = ai4eigen::MaterializeCandidate(c, ctx);
            if (c.blockRatio > 0.0) {
                Check(mat.resolvedBlockSize >= 1 && mat.resolvedBlockSize <= nev,
                      "block_size legality failed for " + c.name);
                Check(mat.resolvedNevInit >= nev && mat.resolvedNevInit <= ctx.dim,
                      "nev_init legality failed for " + c.name);
                Check(mat.resolvedNevMax >= mat.resolvedNevInit && mat.resolvedNevMax <= ctx.dim,
                      "nev_max legality failed for " + c.name);
            }
            Check(mat.options.find("--eps_gcg_shift_mat") == mat.options.end(),
                  "Candidate must NEVER emit --eps_gcg_shift_mat");
        }
    }

    // Test Issue #1 P0-1 HEP diag_scale hard mask
    ai4eigen::EigenTaskContext hepCtx;
    hepCtx.dim = 50000;
    hepCtx.nev = 20;
    hepCtx.isGhep = false;
    ai4eigen::MatrixSafetySignals cleanSig;
    ai4eigen::SafetyMaskConfig preFixCfg;
    preFixCfg.hepDiagScaleFixed = false;
    ai4eigen::SafetyMaskReport rep;

    const auto allowedHepPre = ai4eigen::FilterAndMaskCandidates(cands, hepCtx, cleanSig, {}, preFixCfg, &rep);
    Check(allowedHepPre.size() == 24 && rep.maskedHepDiagScale == 24,
          "HEP pre-fix must allow exactly 24 candidates (masking all 24 diag_scale=true)");
    for (int idx : allowedHepPre) {
        Check(!cands[static_cast<std::size_t>(idx)].diagScale, "HEP pre-fix allowed a diag_scale=true candidate!");
    }

    // GHEP allows all 48
    ai4eigen::EigenTaskContext ghepCtx = hepCtx;
    ghepCtx.isGhep = true;
    const auto allowedGhep = ai4eigen::FilterAndMaskCandidates(cands, ghepCtx, cleanSig, {}, preFixCfg, &rep);
    Check(allowedGhep.size() == 48 && rep.maskedHepDiagScale == 0, "GHEP must allow all 48 candidates");

    // Issue #1 Q5: direct safety mask on non-SPD / OOM
    ai4eigen::MatrixSafetySignals oomSig;
    oomSig.estFillMemRatio = 0.85;
    const auto allowedOom = ai4eigen::FilterAndMaskCandidates(cands, ghepCtx, oomSig, {}, preFixCfg, &rep);
    Check(allowedOom.size() == 24 && rep.maskedDirectSafety == 24, "OOM risk must mask all 24 direct candidates");
    for (int idx : allowedOom) {
        Check(cands[static_cast<std::size_t>(idx)].compwMethod == "bcg", "OOM risk allowed direct!");
    }

    // User-locked option filter
    ai4eigen::OptionMap userLocks = {{"--eps_gcg_compw_method", "bcg"}, {"--eps_gcg_diag_scale", "true"}};
    const auto allowedLocked = ai4eigen::FilterAndMaskCandidates(cands, ghepCtx, cleanSig, userLocks, preFixCfg, &rep);
    Check(allowedLocked.size() == 12, "User lock bcg+ds=true on GHEP must leave exactly 12 candidates");

    // Emergency fallback when user forces diag_scale=true on unfixed HEP
    const auto allowedConflict = ai4eigen::FilterAndMaskCandidates(cands, hepCtx, cleanSig, userLocks, preFixCfg, &rep);
    Check(!allowedConflict.empty() && rep.usedEmergencyFallback && !cands[static_cast<std::size_t>(allowedConflict[0])].diagScale,
          "Conflicting lock on unfixed HEP must trigger safe emergency fallback without diag_scale=true");

    // V2 risk-aware selection: rejects fast-but-risky candidate (p=0.50) in favor of safe candidate (p=0.95)
    std::vector<double> predLogT(48, 1.0);
    std::vector<double> predProb(48, 0.90);
    predLogT[0] = 0.0;  predProb[0] = 0.50; // Fast (1s) but 50% crash/skip risk -> must reject!
    predLogT[1] = 0.3;  predProb[1] = 0.96; // 2s, 96% valid -> must win!
    ai4eigen::RiskSelectionConfig v2Cfg;
    v2Cfg.useTwoHeadRisk = true;
    v2Cfg.minProbValid = 0.85;
    v2Cfg.penaltySec = 300.0;
    const auto sel = ai4eigen::SelectBestCandidate({0, 1, 2}, predLogT, predProb, v2Cfg);
    Check(sel.selectedIndex == 1 && !sel.relaxedProbFloor, "V2 risk selection must reject low-P_valid candidate");

    // 3-layer option precedence merge (fixing KSP-PC Catch-22)
    ai4eigen::OptionMap defs = {{"--eps_gcg_compw_method", "bcg"}, {"--eps_gcg_cg_iter", "20"}};
    ai4eigen::OptionMap aiRec = {{"--eps_gcg_compw_method", "direct"}, {"--eps_gcg_cg_iter", "40"}, {"--eps_gcg_shift_mat", "0.5"}};
    ai4eigen::OptionMap userExp = {{"--eps_gcg_cg_iter", "60"}};
    ai4eigen::OptionMap fallback = {{"--eps_gcg_compw_method", "bcg"}, {"--eps_gcg_cg_iter", "30"}};

    const auto mOk = ai4eigen::MergeThreeLayerOptions(defs, aiRec, userExp, fallback, true);
    Check(mOk.at("--eps_gcg_compw_method") == "direct", "AI option must override NCS default");
    Check(mOk.at("--eps_gcg_cg_iter") == "60", "User explicit option must override AI");
    Check(mOk.find("--eps_gcg_shift_mat") == mOk.end(), "3-layer merge must strip forbidden shift_mat from AI");

    const auto mFail = ai4eigen::MergeThreeLayerOptions(defs, aiRec, userExp, fallback, false);
    Check(mFail.at("--eps_gcg_compw_method") == "bcg", "AI failure must use fallback, not AI recommendation");
    Check(mFail.at("--eps_gcg_cg_iter") == "60", "User explicit must still override fallback");
}

bool DenseCholeskyIsSpd(const ai4eigen::GeneratedCsrMatrix& b) {
    const int n = b.n;
    std::vector<double> a(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (long long p = b.rp[static_cast<std::size_t>(i)]; p < b.rp[static_cast<std::size_t>(i + 1)]; ++p) {
            a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) +
              static_cast<std::size_t>(b.ci[static_cast<std::size_t>(p)])] = b.val[static_cast<std::size_t>(p)];
        }
    }
    // Check exact symmetry first
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const double bij = a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)];
            const double bji = a[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)];
            if (std::abs(bij - bji) > 1e-13 * std::max(1.0, std::abs(bij))) {
                return false;
            }
        }
    }
    // In-place Cholesky factorization
    std::vector<double> l(static_cast<std::size_t>(n) * static_cast<std::size_t>(n), 0.0);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j <= i; ++j) {
            double sum = a[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)];
            for (int k = 0; k < j; ++k) {
                sum -= l[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(k)] *
                       l[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(k)];
            }
            if (i == j) {
                if (!(sum > 0.0) || !std::isfinite(sum)) {
                    return false;
                }
                l[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(i)] =
                    std::sqrt(sum);
            } else {
                l[static_cast<std::size_t>(i) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)] =
                    sum / l[static_cast<std::size_t>(j) * static_cast<std::size_t>(n) + static_cast<std::size_t>(j)];
            }
        }
    }
    return true;
}

void TestSyntheticBMatrixGenerator() {
    const SimpleCsr g = Build2DGrid(10, 50.0); // 100 x 100 anisotropic SPD grid
    const ai4eigen::BArchetype allArchs[8] = {
        ai4eigen::BArchetype::B1_LumpSmooth,
        ai4eigen::BArchetype::B2_LumpMultimat,
        ai4eigen::BArchetype::B3_LumpRotational,
        ai4eigen::BArchetype::B4_ConsistGalerkin,
        ai4eigen::BArchetype::B5_ConsistIllcond,
        ai4eigen::BArchetype::B6_ConsistSubset,
        ai4eigen::BArchetype::B7_CoupledAniso,
        ai4eigen::BArchetype::B8_IndefBuckling,
    };

    for (ai4eigen::BArchetype arch : allArchs) {
        ai4eigen::BGenConfig cfg;
        cfg.archetype = arch;
        cfg.seed = 424242ULL;
        cfg.scaleRatioExp = 2.0;

        ai4eigen::BGenAuditReport rep;
        const auto b = ai4eigen::GenerateSyntheticBMatrix<int>(g.n, g.rp.data(), g.ci.data(), g.val.data(), cfg, &rep);
        const std::string tag = ai4eigen::BArchetypeName(arch);

        Check(b.n == g.n && b.nnz >= g.n, "Invalid generated B dims for " + tag);
        Check(rep.auditPassed, "Built-in audit failed for " + tag + ": " + rep.message);
        Check(std::abs(rep.abLog10FroRatio - 2.0) < 1e-6, "Target AB Frobenius ratio mismatch for " + tag);

        // Determinism check
        const auto b2 = ai4eigen::GenerateSyntheticBMatrix<int>(g.n, g.rp.data(), g.ci.data(), g.val.data(), cfg);
        Check(b.nnz == b2.nnz && b.ci == b2.ci && b.val == b2.val, "Non-deterministic generation for " + tag);

        if (arch != ai4eigen::BArchetype::B8_IndefBuckling) {
            Check(DenseCholeskyIsSpd(b), "Exact dense Cholesky SPD proof FAILED for " + tag);
        } else {
            Check(!DenseCholeskyIsSpd(b), "B8_indef_buckling should be indefinite, not SPD");
            Check(rep.diagPosFrac > 0.1 && rep.diagPosFrac < 0.9, "B8_indef_buckling must have mixed diagonal signs");
        }

        if (arch == ai4eigen::BArchetype::B6_ConsistSubset) {
            Check(rep.nnzRatioBA > 0.15 && rep.nnzRatioBA < 0.95,
                  "B6_consist_subset must have proper subset sparsity ratio");
        }

        // Verify EigenFeatV2 Group D extraction seamlessly reads generated B (64-bit rp)
        std::vector<long long> rpA64(g.rp.begin(), g.rp.end());
        const auto feat = ai4eigen::ExtractEigenFeatures<long long>(
            g.n, rpA64.data(), g.ci.data(), g.val.data(), b.rp.data(), b.ci.data(), b.val.data());
        Check(feat.values.size() == 50 && feat.values[40] == 1.0, "Group D feature extraction failed on " + tag);
        for (std::size_t i = 0; i < feat.values.size(); ++i) {
            Check(std::isfinite(feat.values[i]), "Non-finite Group D feature on " + tag + ": " + feat.names[i]);
        }
    }
}

} // namespace

int main() {
    TestFeatureExtractorBasicAndInvariance();
    TestCandidatePolicyAndGuards();
    TestSyntheticBMatrixGenerator();
    if (gFailures == 0) {
        std::cout << "ALL_TESTS_PASSED\n";
        return 0;
    }
    std::cerr << "TESTS_FAILED: " << gFailures << "\n";
    return 1;
}
