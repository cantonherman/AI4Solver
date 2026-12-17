#pragma once

// Physics-Grounded Synthetic B-Matrix Generator for Generalized Symmetric Eigenvalue Problems
// (GHEP: A x = lambda B x) in AI4Eigen.
//
// Designed to complement SuiteSparse single-matrix benchmarks (which typically lack mass matrix B)
// so offline EPM training covers diverse, industrial-extrapolatable CAE / FEM / physics regimes:
//   1. B1_lump_smooth      - Smoothly varying lumped diagonal mass (explicit FEM / uniform mesh)
//   2. B2_lump_multimat    - Multi-material Voronoi subdomain + h-refinement lumped diagonal mass
//   3. B3_lump_rotational  - Translational + near-massless rotational/MPC DOF lumped mass
//   4. B4_consist_galerkin - Provably SPD Galerkin consistent mass (same pattern, positive off-diag)
//   5. B5_consist_illcond  - Provably SPD high-order / ill-conditioned / signed consistent mass
//   6. B6_consist_subset   - Provably SPD partial-domain / subset-pattern consistent+lumped mass
//   7. B7_coupled_aniso    - Provably SPD anti-correlated stiffness-mass pencil (hard GCG scaling)
//   8. B8_indef_buckling   - Symmetric indefinite B (linear buckling / a_orth & l2_orth stress track)
//
// Properties:
//   - B1..B7 are mathematically guaranteed Symmetric Positive Definite (SPD) via edge-element
//     local SPD assembly M_e = m_e * [[alpha, s_e], [s_e, alpha]] (alpha > 1, s_e in {-1, +1}).
//   - Row-independent symmetric edge evaluation => zero atomics, exact bit-for-bit symmetry,
//     O(nnz) time/memory, OpenMP-parallelizable up to multi-million DOF matrices.
//   - Baseline: C++17, zero external dependencies beyond standard library + optional OpenMP.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ai4eigen {

enum class BArchetype {
    B1_LumpSmooth,
    B2_LumpMultimat,
    B3_LumpRotational,
    B4_ConsistGalerkin,
    B5_ConsistIllcond,
    B6_ConsistSubset,
    B7_CoupledAniso,
    B8_IndefBuckling
};

inline std::string BArchetypeName(BArchetype arch) {
    switch (arch) {
        case BArchetype::B1_LumpSmooth:      return "B1_lump_smooth";
        case BArchetype::B2_LumpMultimat:    return "B2_lump_multimat";
        case BArchetype::B3_LumpRotational:  return "B3_lump_rotational";
        case BArchetype::B4_ConsistGalerkin: return "B4_consist_galerkin";
        case BArchetype::B5_ConsistIllcond:  return "B5_consist_illcond";
        case BArchetype::B6_ConsistSubset:   return "B6_consist_subset";
        case BArchetype::B7_CoupledAniso:    return "B7_coupled_aniso";
        case BArchetype::B8_IndefBuckling:   return "B8_indef_buckling";
    }
    return "B1_lump_smooth";
}

inline bool ParseBArchetype(const std::string& s, BArchetype& out) {
    if (s == "B1" || s == "B1_lump_smooth" || s == "lump_smooth") {
        out = BArchetype::B1_LumpSmooth;
        return true;
    }
    if (s == "B2" || s == "B2_lump_multimat" || s == "lump_multimat") {
        out = BArchetype::B2_LumpMultimat;
        return true;
    }
    if (s == "B3" || s == "B3_lump_rotational" || s == "lump_rotational") {
        out = BArchetype::B3_LumpRotational;
        return true;
    }
    if (s == "B4" || s == "B4_consist_galerkin" || s == "consist_galerkin") {
        out = BArchetype::B4_ConsistGalerkin;
        return true;
    }
    if (s == "B5" || s == "B5_consist_illcond" || s == "consist_illcond") {
        out = BArchetype::B5_ConsistIllcond;
        return true;
    }
    if (s == "B6" || s == "B6_consist_subset" || s == "consist_subset") {
        out = BArchetype::B6_ConsistSubset;
        return true;
    }
    if (s == "B7" || s == "B7_coupled_aniso" || s == "coupled_aniso") {
        out = BArchetype::B7_CoupledAniso;
        return true;
    }
    if (s == "B8" || s == "B8_indef_buckling" || s == "indef_buckling") {
        out = BArchetype::B8_IndefBuckling;
        return true;
    }
    return false;
}

struct BGenConfig {
    BArchetype archetype = BArchetype::B4_ConsistGalerkin;
    std::uint64_t seed = 20260401ULL;

    // Target log10(||A||_F / ||B||_F). NaN => auto physical nodal-mass scaling (geoDiag(B) in [10^-1.5, 10^+1.5])
    double scaleRatioExp = std::numeric_limits<double>::quiet_NaN();

    // Spatial subdomain / contrast parameters
    int numRegions = 6;            // Voronoi material subdomains (clamped to [2, 16])
    double contrastExp = 5.0;      // Max material density jump 10^contrastExp (for B2/B5/B7)
    double smoothSigma = 1.8;      // Smooth spatial variation strength (for B1)
    double invStiffGamma = 0.25;   // Inverse stiffness coupling exponent for B2 (0.50 for B7)

    // Rotational / MPC massless DOF parameters (for B3)
    int dofStride = 6;             // Typical 3D shell/beam 6-DOF block
    int rotDofsPerBlock = 2;       // Number of low-inertia rotational DOFs per stride
    double rotEps = 1e-5;          // Relative inertia floor for rotational DOFs (> 0 => SPD)

    // Consistent mass element parameters (for B4/B5/B6/B7/B8)
    double galerkinAlpha = 2.0;    // Local M_e = [[alpha, 1], [1, alpha]] for B4 (> 1.0 => SPD)
    double illcondDelta = 0.015;   // Local M_e = [[1+delta, s_e], [s_e, 1+delta]] for B5
    double signedEdgeFrac = 0.30;  // Fraction of negative off-diagonal edges in B5
    double subsetFrac = 0.35;      // Target edge retention fraction in B6 (in [0.10, 0.80])
    bool anisoConsistent = true;   // Whether B7 includes consistent off-diagonal coupling

    // Diagnostic & threading controls
    int lanczosAuditSteps = 6;     // Fast Lanczos audit steps on generated B (0 disables)
    int numThreads = 0;            // 0 => keep OpenMP default
};

struct GeneratedCsrMatrix {
    int n = 0;
    long long nnz = 0;
    std::vector<long long> rp;
    std::vector<int> ci;
    std::vector<double> val;
};

struct BGenAuditReport {
    std::string archetype;
    int n = 0;
    long long nnzA = 0;
    long long nnzB = 0;
    double nnzRatioBA = 0.0;
    bool isDiagonal = false;
    bool expectedSpd = true;
    bool auditPassed = false;
    double diagMin = 0.0;
    double diagMax = 0.0;
    double diagPosFrac = 0.0;
    double diagLogSpan = 0.0;
    double froNormA = 0.0;
    double froNormB = 0.0;
    double abLog10FroRatio = 0.0;
    double estMinEigB = 0.0;
    double estMaxEigB = 0.0;
    double estCondB = 0.0;
    double scaleRatioExpUsed = 0.0;
    std::string message;
};

namespace bgen_detail {

inline std::uint64_t SplitMix64(std::uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline double HashToUnit01(std::uint64_t h) {
    // 53-bit uniform double in [0, 1)
    return static_cast<double>(SplitMix64(h) >> 11) * (1.0 / 9007199254740992.0);
}

inline std::uint64_t EdgeHash(int u, int v, std::uint64_t seed) {
    const std::uint64_t a = static_cast<std::uint64_t>(u);
    const std::uint64_t b = static_cast<std::uint64_t>(v);
    return SplitMix64((a * 0x9e3779b185ebca87ULL) ^ (b * 0xc2b2ae3d27d4eb4fULL) ^ seed);
}

struct GraphSpatialFields {
    std::vector<int> region;
    std::vector<double> distNorm;
    std::vector<double> smoothField;
    int maxDist = 1;
};

template <typename NzIdx>
inline GraphSpatialFields BuildSpatialFields(int n,
                                             const NzIdx* rp,
                                             const int* ci,
                                             int numRegions,
                                             std::uint64_t seed) {
    GraphSpatialFields out;
    out.region.assign(static_cast<std::size_t>(n), -1);
    out.distNorm.assign(static_cast<std::size_t>(n), 0.0);
    out.smoothField.assign(static_cast<std::size_t>(n), 0.0);
    if (n <= 0) {
        return out;
    }

    const int R = std::clamp(numRegions, 2, std::max(2, std::min(16, n)));

    // Pass 1: Single BFS from deterministic start vertex to get geodesic coordinate dist1[]
    std::vector<int> dist1(static_cast<std::size_t>(n), -1);
    std::vector<int> bfsOrder;
    bfsOrder.reserve(static_cast<std::size_t>(n));

    const int start0 = static_cast<int>(SplitMix64(seed ^ 0x12345ULL) % static_cast<std::uint64_t>(n));
    int maxD = 0;

    auto runBfsFrom = [&](int s) {
        std::queue<int> q;
        dist1[static_cast<std::size_t>(s)] = 0;
        q.push(s);
        while (!q.empty()) {
            const int u = q.front();
            q.pop();
            bfsOrder.push_back(u);
            const int du = dist1[static_cast<std::size_t>(u)];
            if (du > maxD) {
                maxD = du;
            }
            const NzIdx rs = rp[u];
            const NzIdx re = rp[u + 1];
            for (NzIdx k = rs; k < re; ++k) {
                const int v = ci[k];
                if (v >= 0 && v < n && dist1[static_cast<std::size_t>(v)] < 0) {
                    dist1[static_cast<std::size_t>(v)] = du + 1;
                    q.push(v);
                }
            }
        }
    };

    runBfsFrom(start0);
    // Cover disconnected components deterministically
    for (int i = 0; i < n; ++i) {
        if (dist1[static_cast<std::size_t>(i)] < 0) {
            runBfsFrom(i);
        }
    }
    out.maxDist = std::max(1, maxD);

    for (int i = 0; i < n; ++i) {
        out.distNorm[static_cast<std::size_t>(i)] =
            static_cast<double>(std::max(0, dist1[static_cast<std::size_t>(i)])) /
            static_cast<double>(out.maxDist);
    }

    // Pass 2: Pick R well-spaced seeds from bfsOrder quantiles, then 1 multi-source BFS for Voronoi regions
    std::queue<int> mq;
    for (int r = 0; r < R; ++r) {
        const std::size_t pos = std::min<std::size_t>(
            bfsOrder.size() - 1,
            static_cast<std::size_t>((static_cast<double>(r) + 0.5) * static_cast<double>(bfsOrder.size()) /
                                     static_cast<double>(R)));
        const int sv = bfsOrder[pos];
        if (out.region[static_cast<std::size_t>(sv)] < 0) {
            out.region[static_cast<std::size_t>(sv)] = r;
            mq.push(sv);
        }
    }
    // Guarantee at least one seed queued
    if (mq.empty()) {
        out.region[0] = 0;
        mq.push(0);
    }
    while (!mq.empty()) {
        const int u = mq.front();
        mq.pop();
        const int ru = out.region[static_cast<std::size_t>(u)];
        const NzIdx rs = rp[u];
        const NzIdx re = rp[u + 1];
        for (NzIdx k = rs; k < re; ++k) {
            const int v = ci[k];
            if (v >= 0 && v < n && out.region[static_cast<std::size_t>(v)] < 0) {
                out.region[static_cast<std::size_t>(v)] = ru;
                mq.push(v);
            }
        }
    }
    for (int i = 0; i < n; ++i) {
        if (out.region[static_cast<std::size_t>(i)] < 0) {
            out.region[static_cast<std::size_t>(i)] =
                static_cast<int>(SplitMix64(static_cast<std::uint64_t>(i) ^ seed) % static_cast<std::uint64_t>(R));
        }
    }

    // Pass 3: Smooth spatial scalar field via 4 graph-Laplacian averaging steps on deterministic wave
    std::vector<double> cur(static_cast<std::size_t>(n), 0.0);
    std::vector<double> nxt(static_cast<std::size_t>(n), 0.0);
    constexpr double kPi = 3.14159265358979323846;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const double d = out.distNorm[static_cast<std::size_t>(i)];
        const double rNorm = static_cast<double>(out.region[static_cast<std::size_t>(i)]) / static_cast<double>(R);
        const double jitter = 2.0 * HashToUnit01(static_cast<std::uint64_t>(i) ^ (seed + 777ULL)) - 1.0;
        cur[static_cast<std::size_t>(i)] =
            0.55 * std::cos(2.0 * kPi * d + 1.3 * rNorm) + 0.30 * std::sin(3.0 * kPi * rNorm) + 0.15 * jitter;
    }

    for (int step = 0; step < 4; ++step) {
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const NzIdx rs = rp[i];
            const NzIdx re = rp[i + 1];
            double sum = 0.0;
            int cnt = 0;
            for (NzIdx k = rs; k < re; ++k) {
                const int j = ci[k];
                if (j >= 0 && j < n && j != i) {
                    sum += cur[static_cast<std::size_t>(j)];
                    cnt++;
                }
            }
            if (cnt > 0) {
                nxt[static_cast<std::size_t>(i)] =
                    0.45 * cur[static_cast<std::size_t>(i)] + 0.55 * (sum / static_cast<double>(cnt));
            } else {
                nxt[static_cast<std::size_t>(i)] = cur[static_cast<std::size_t>(i)];
            }
        }
        cur.swap(nxt);
    }

    // Normalize smoothField to approximately [-1, +1]
    double maxAbs = 1e-12;
#ifdef _OPENMP
#pragma omp parallel for reduction(max : maxAbs) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const double a = std::abs(cur[static_cast<std::size_t>(i)]);
        if (a > maxAbs) {
            maxAbs = a;
        }
    }
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        out.smoothField[static_cast<std::size_t>(i)] = cur[static_cast<std::size_t>(i)] / maxAbs;
    }

    return out;
}

inline void SymmetricTridiagMinMaxEig(const std::vector<double>& alpha,
                                      const std::vector<double>& beta,
                                      double& minEig,
                                      double& maxEig) {
    const int m = static_cast<int>(alpha.size());
    minEig = 0.0;
    maxEig = 0.0;
    if (m <= 0) {
        return;
    }
    std::vector<double> mat(static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
    for (int i = 0; i < m; ++i) {
        mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(i)] =
            alpha[static_cast<std::size_t>(i)];
        if (i + 1 < m && i < static_cast<int>(beta.size())) {
            const double b = beta[static_cast<std::size_t>(i)];
            mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(i + 1)] = b;
            mat[static_cast<std::size_t>(i + 1) * static_cast<std::size_t>(m) + static_cast<std::size_t>(i)] = b;
        }
    }
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                const double aij =
                    mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(j)];
                off += aij * aij;
            }
        }
        if (off < 1e-28) {
            break;
        }
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                const std::size_t idxPQ =
                    static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + static_cast<std::size_t>(q);
                const double apq = mat[idxPQ];
                if (std::abs(apq) < 1e-18) {
                    continue;
                }
                const std::size_t idxPP =
                    static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + static_cast<std::size_t>(p);
                const std::size_t idxQQ =
                    static_cast<std::size_t>(q) * static_cast<std::size_t>(m) + static_cast<std::size_t>(q);
                const double app = mat[idxPP];
                const double aqq = mat[idxQQ];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0) ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                              : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                mat[idxPP] = app - t * apq;
                mat[idxQQ] = aqq + t * apq;
                mat[idxPQ] = 0.0;
                mat[static_cast<std::size_t>(q) * static_cast<std::size_t>(m) + static_cast<std::size_t>(p)] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const std::size_t rpIdx =
                        static_cast<std::size_t>(r) * static_cast<std::size_t>(m) + static_cast<std::size_t>(p);
                    const std::size_t rqIdx =
                        static_cast<std::size_t>(r) * static_cast<std::size_t>(m) + static_cast<std::size_t>(q);
                    const double arp = mat[rpIdx];
                    const double arq = mat[rqIdx];
                    mat[rpIdx] = c * arp - s * arq;
                    mat[static_cast<std::size_t>(p) * static_cast<std::size_t>(m) + static_cast<std::size_t>(r)] =
                        mat[rpIdx];
                    mat[rqIdx] = s * arp + c * arq;
                    mat[static_cast<std::size_t>(q) * static_cast<std::size_t>(m) + static_cast<std::size_t>(r)] =
                        mat[rqIdx];
                }
            }
        }
    }
    minEig = mat[0];
    maxEig = mat[0];
    for (int i = 1; i < m; ++i) {
        const double ev =
            mat[static_cast<std::size_t>(i) * static_cast<std::size_t>(m) + static_cast<std::size_t>(i)];
        if (ev < minEig) {
            minEig = ev;
        }
        if (ev > maxEig) {
            maxEig = ev;
        }
    }
}

inline void LanczosMinMaxProbe(const GeneratedCsrMatrix& b,
                               int steps,
                               std::uint64_t seed,
                               double& minEig,
                               double& maxEig) {
    const int n = b.n;
    if (n <= 0 || steps <= 0) {
        minEig = 0.0;
        maxEig = 0.0;
        return;
    }
    const int m = std::min(steps, n);
    std::vector<double> vPrev(static_cast<std::size_t>(n), 0.0);
    std::vector<double> vCurr(static_cast<std::size_t>(n), 0.0);
    std::vector<double> w(static_cast<std::size_t>(n), 0.0);

    double nrmSq = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : nrmSq) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const double x = 2.0 * HashToUnit01(static_cast<std::uint64_t>(i) ^ (seed + 99991ULL)) - 1.0;
        vCurr[static_cast<std::size_t>(i)] = x;
        nrmSq += x * x;
    }
    const double invNrm = 1.0 / std::sqrt(std::max(nrmSq, 1e-30));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        vCurr[static_cast<std::size_t>(i)] *= invNrm;
    }

    std::vector<double> alpha;
    std::vector<double> beta;
    alpha.reserve(static_cast<std::size_t>(m));
    beta.reserve(static_cast<std::size_t>(m));
    double betaPrev = 0.0;

    for (int k = 0; k < m; ++k) {
        double aK = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : aK) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const long long rs = b.rp[static_cast<std::size_t>(i)];
            const long long re = b.rp[static_cast<std::size_t>(i + 1)];
            double s = 0.0;
            for (long long p = rs; p < re; ++p) {
                s += b.val[static_cast<std::size_t>(p)] * vCurr[static_cast<std::size_t>(b.ci[static_cast<std::size_t>(p)])];
            }
            w[static_cast<std::size_t>(i)] = s;
            aK += vCurr[static_cast<std::size_t>(i)] * s;
        }
        alpha.push_back(aK);

        double bSq = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : bSq) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const double wi = w[static_cast<std::size_t>(i)] - aK * vCurr[static_cast<std::size_t>(i)] -
                              betaPrev * vPrev[static_cast<std::size_t>(i)];
            w[static_cast<std::size_t>(i)] = wi;
            bSq += wi * wi;
        }
        const double bK = std::sqrt(std::max(bSq, 0.0));
        if (bK < 1e-14 || k + 1 == m) {
            break;
        }
        beta.push_back(bK);
        betaPrev = bK;
        const double invB = 1.0 / bK;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            vPrev[static_cast<std::size_t>(i)] = vCurr[static_cast<std::size_t>(i)];
            vCurr[static_cast<std::size_t>(i)] = w[static_cast<std::size_t>(i)] * invB;
        }
    }

    SymmetricTridiagMinMaxEig(alpha, beta, minEig, maxEig);
}

} // namespace bgen_detail

// Generate synthetic mass matrix B from symmetric CSR matrix A.
// Prerequisite: A must be symmetric CSR with unique column indices per row.
template <typename NzIdx>
inline GeneratedCsrMatrix GenerateSyntheticBMatrix(int n,
                                                   const NzIdx* aRowPtr,
                                                   const int* aColIdx,
                                                   const double* aVal,
                                                   const BGenConfig& cfg,
                                                   BGenAuditReport* auditOut = nullptr) {
    GeneratedCsrMatrix b;
    b.n = n;
    if (n <= 0 || aRowPtr == nullptr || aColIdx == nullptr || aVal == nullptr) {
        if (auditOut != nullptr) {
            *auditOut = BGenAuditReport{};
            auditOut->message = "Empty or null input matrix A";
        }
        return b;
    }

#ifdef _OPENMP
    int prevThreads = omp_get_max_threads();
    if (cfg.numThreads > 0) {
        omp_set_num_threads(cfg.numThreads);
    }
#endif

    const long long nnzA = static_cast<long long>(aRowPtr[n]);
    const int R = std::clamp(cfg.numRegions, 2, std::max(2, std::min(16, n)));

    // 1. Inspect A diagonal magnitudes, off-diagonal degrees, and Frobenius norm
    // Use fixed 64-chunk OpenMP summation so froNormA/geoDiagA are bit-exact deterministic across thread counts.
    std::vector<double> absDiagA(static_cast<std::size_t>(n), 0.0);
    std::vector<int> offDegA(static_cast<std::size_t>(n), 0);
    constexpr int kDetChunks = 64;
    double chunkFroA[kDetChunks] = {0.0};
    double chunkLogD[kDetChunks] = {0.0};
    long long chunkNzD[kDetChunks] = {0};

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < kDetChunks; ++c) {
        const int iBegin = static_cast<int>((static_cast<long long>(c) * n) / kDetChunks);
        const int iEnd = static_cast<int>((static_cast<long long>(c + 1) * n) / kDetChunks);
        double locFro = 0.0;
        double locLog = 0.0;
        long long locCnt = 0;
        for (int i = iBegin; i < iEnd; ++i) {
            const NzIdx rs = aRowPtr[i];
            const NzIdx re = aRowPtr[i + 1];
            double rf2 = 0.0;
            double di = 0.0;
            int od = 0;
            for (NzIdx k = rs; k < re; ++k) {
                const double v = aVal[k];
                rf2 += v * v;
                if (aColIdx[k] == i) {
                    di = std::abs(v);
                } else if (aColIdx[k] >= 0 && aColIdx[k] < n) {
                    od++;
                }
            }
            locFro += rf2;
            absDiagA[static_cast<std::size_t>(i)] = di;
            offDegA[static_cast<std::size_t>(i)] = od;
            if (di > 1e-30) {
                locLog += std::log10(di);
                locCnt++;
            }
        }
        chunkFroA[c] = locFro;
        chunkLogD[c] = locLog;
        chunkNzD[c] = locCnt;
    }
    double froSqA = 0.0;
    double logDiagSum = 0.0;
    long long nzDiagCnt = 0;
    for (int c = 0; c < kDetChunks; ++c) {
        froSqA += chunkFroA[c];
        logDiagSum += chunkLogD[c];
        nzDiagCnt += chunkNzD[c];
    }
    const double froNormA = std::sqrt(std::max(froSqA, 1e-30));
    const double geoDiagA =
        (nzDiagCnt > 0) ? std::pow(10.0, logDiagSum / static_cast<double>(nzDiagCnt)) : 1.0;

    // 2. Build spatially coherent Voronoi regions & smooth graph field
    const std::uint64_t archSalt = static_cast<std::uint64_t>(cfg.archetype) * 0x517cc1b727220a95ULL;
    const std::uint64_t effSeed = bgen_detail::SplitMix64(cfg.seed ^ archSalt);
    const auto spatial = bgen_detail::BuildSpatialFields(n, aRowPtr, aColIdx, R, effSeed);

    // Log-spaced region material densities in [1, 10^contrastExp], shuffled deterministically
    std::vector<double> regionRho(static_cast<std::size_t>(R), 1.0);
    std::vector<int> permR(static_cast<std::size_t>(R));
    for (int r = 0; r < R; ++r) {
        permR[static_cast<std::size_t>(r)] = r;
    }
    for (int r = R - 1; r > 0; --r) {
        const int j = static_cast<int>(
            bgen_detail::SplitMix64(effSeed + static_cast<std::uint64_t>(r) * 31ULL) %
            static_cast<std::uint64_t>(r + 1));
        std::swap(permR[static_cast<std::size_t>(r)], permR[static_cast<std::size_t>(j)]);
    }
    const double cExp = std::clamp(cfg.contrastExp, 0.5, 8.0);
    for (int r = 0; r < R; ++r) {
        const double frac = (R > 1) ? (static_cast<double>(permR[static_cast<std::size_t>(r)]) /
                                       static_cast<double>(R - 1))
                                    : 0.5;
        regionRho[static_cast<std::size_t>(r)] = std::pow(10.0, frac * cExp);
    }

    // 3. Build nodal physical mass weights rho[i] > 0 according to archetype
    std::vector<double> rho(static_cast<std::size_t>(n), 1.0);
    std::vector<double> nodeSign(static_cast<std::size_t>(n), 1.0); // Only non-trivial for B8
    const bool isDiagArch = (cfg.archetype == BArchetype::B1_LumpSmooth ||
                             cfg.archetype == BArchetype::B2_LumpMultimat ||
                             cfg.archetype == BArchetype::B3_LumpRotational ||
                             (cfg.archetype == BArchetype::B7_CoupledAniso && !cfg.anisoConsistent));

    const double sigma = std::clamp(cfg.smoothSigma, 0.2, 4.0);
    const double gammaB2 = std::clamp(cfg.invStiffGamma, 0.0, 0.6);
    const double gammaB7 = std::clamp(cfg.invStiffGamma > 0.35 ? cfg.invStiffGamma : 0.50, 0.3, 0.75);
    const int dofStride = std::max(2, cfg.dofStride);
    const int rotCount = std::clamp(cfg.rotDofsPerBlock, 1, dofStride - 1);
    const double rotEps = std::clamp(cfg.rotEps, 1e-8, 1e-2);

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const int reg = spatial.region[static_cast<std::size_t>(i)];
        const double sm = spatial.smoothField[static_cast<std::size_t>(i)];
        const double dn = spatial.distNorm[static_cast<std::size_t>(i)];
        const double diagRatio =
            std::clamp((absDiagA[static_cast<std::size_t>(i)] > 1e-30 ? absDiagA[static_cast<std::size_t>(i)]
                                                                      : geoDiagA) /
                           std::max(geoDiagA, 1e-30),
                       1e-4, 1e4);

        double wi = 1.0;
        switch (cfg.archetype) {
            case BArchetype::B1_LumpSmooth: {
                wi = std::exp(sigma * sm) * (1.0 + 0.25 * std::cos(3.14159265358979323846 * dn));
                break;
            }
            case BArchetype::B2_LumpMultimat: {
                wi = regionRho[static_cast<std::size_t>(reg)] * std::pow(diagRatio, -gammaB2) *
                     std::exp(0.45 * sm);
                break;
            }
            case BArchetype::B3_LumpRotational: {
                const double baseM =
                    std::pow(10.0, 1.5 * static_cast<double>(permR[static_cast<std::size_t>(reg)]) /
                                       static_cast<double>(std::max(1, R - 1))) *
                    std::exp(0.5 * sm);
                const bool isRot = ((i % dofStride) >= (dofStride - rotCount));
                wi = isRot ? (baseM * rotEps) : baseM;
                break;
            }
            case BArchetype::B4_ConsistGalerkin: {
                // Mild physically coherent variation (~10^1.5) for standard consistent mass
                const double mildReg =
                    std::pow(10.0, 1.2 * static_cast<double>(permR[static_cast<std::size_t>(reg)]) /
                                       static_cast<double>(std::max(1, R - 1)));
                wi = mildReg * std::exp(0.5 * sm);
                break;
            }
            case BArchetype::B5_ConsistIllcond: {
                // Strong multi-material contrast + smooth variation
                wi = regionRho[static_cast<std::size_t>(reg)] * std::exp(0.6 * sm);
                break;
            }
            case BArchetype::B6_ConsistSubset: {
                const double subReg =
                    std::pow(10.0, 2.5 * static_cast<double>(permR[static_cast<std::size_t>(reg)]) /
                                       static_cast<double>(std::max(1, R - 1)));
                wi = subReg * std::exp(0.4 * sm);
                break;
            }
            case BArchetype::B7_CoupledAniso: {
                // Anti-correlated with stiffness diagonal + moderate zone jumps
                const double zoneAniso =
                    std::pow(10.0, 3.0 * static_cast<double>(permR[static_cast<std::size_t>(reg)]) /
                                       static_cast<double>(std::max(1, R - 1)));
                const double dofMod = ((i % 3) == 2) ? 0.05 : 1.0;
                wi = zoneAniso * std::pow(diagRatio, -gammaB7) * dofMod * std::exp(0.5 * sm);
                break;
            }
            case BArchetype::B8_IndefBuckling: {
                const double mildReg =
                    std::pow(10.0, 1.5 * static_cast<double>(permR[static_cast<std::size_t>(reg)]) /
                                       static_cast<double>(std::max(1, R - 1)));
                wi = mildReg * std::exp(0.35 * sm);
                // ~40% of subdomains under compressive load (negative geometric stiffness)
                const int posRegions = std::clamp((R * 3) / 5, 1, std::max(1, R - 1));
                nodeSign[static_cast<std::size_t>(i)] =
                    (permR[static_cast<std::size_t>(reg)] < posRegions) ? 1.0 : -0.75;
                break;
            }
        }
        rho[static_cast<std::size_t>(i)] = std::max(wi, 1e-18);
    }

    // 4. Assemble symmetric CSR matrix B
    if (isDiagArch) {
        b.rp.resize(static_cast<std::size_t>(n + 1));
        b.ci.resize(static_cast<std::size_t>(n));
        b.val.resize(static_cast<std::size_t>(n));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            b.rp[static_cast<std::size_t>(i)] = static_cast<long long>(i);
            b.ci[static_cast<std::size_t>(i)] = i;
            b.val[static_cast<std::size_t>(i)] = rho[static_cast<std::size_t>(i)];
        }
        b.rp[static_cast<std::size_t>(n)] = static_cast<long long>(n);
        b.nnz = static_cast<long long>(n);
    } else {
        // Row-independent symmetric edge-element assembly => exact symmetry, zero atomics!
        const double alpha = (cfg.archetype == BArchetype::B5_ConsistIllcond)
                                 ? (1.0 + std::clamp(cfg.illcondDelta, 1e-4, 0.5))
                                 : (cfg.archetype == BArchetype::B4_ConsistGalerkin
                                        ? std::clamp(cfg.galerkinAlpha, 1.05, 6.0)
                                        : (cfg.archetype == BArchetype::B6_ConsistSubset ? 1.8 : 1.5));
        const double signedFrac = std::clamp(cfg.signedEdgeFrac, 0.0, 0.6);
        const double subFrac = std::clamp(cfg.subsetFrac, 0.10, 0.80);
        const int activeRegions = std::max(1, static_cast<int>(std::lround(subFrac * static_cast<double>(R))));

        auto keepEdge = [&](int u, int v) -> bool {
            if (cfg.archetype == BArchetype::B6_ConsistSubset) {
                const int ru = spatial.region[static_cast<std::size_t>(u)];
                const int rv = spatial.region[static_cast<std::size_t>(v)];
                if (ru == rv && permR[static_cast<std::size_t>(ru)] < activeRegions) {
                    return true;
                }
                if (std::abs(u - v) <= 2) {
                    return bgen_detail::HashToUnit01(bgen_detail::EdgeHash(u, v, effSeed + 17ULL)) < 0.6;
                }
                return bgen_detail::HashToUnit01(bgen_detail::EdgeHash(u, v, effSeed + 19ULL)) < (0.15 * subFrac);
            }
            if (cfg.archetype == BArchetype::B7_CoupledAniso) {
                return bgen_detail::HashToUnit01(bgen_detail::EdgeHash(u, v, effSeed + 23ULL)) < 0.50;
            }
            return true;
        };

        auto edgeMass = [&](int u, int v) -> double {
            const double du = static_cast<double>(std::max(1, offDegA[static_cast<std::size_t>(u)]));
            const double dv = static_cast<double>(std::max(1, offDegA[static_cast<std::size_t>(v)]));
            const double jMod =
                0.75 + 0.50 * bgen_detail::HashToUnit01(bgen_detail::EdgeHash(u, v, effSeed + 31ULL));
            return std::sqrt(rho[static_cast<std::size_t>(u)] * rho[static_cast<std::size_t>(v)]) * jMod /
                   std::sqrt(du * dv);
        };

        // Pass 4a: Count nonzeros per row (always includes explicit diagonal)
        std::vector<int> rowCounts(static_cast<std::size_t>(n), 1);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const NzIdx rs = aRowPtr[i];
            const NzIdx re = aRowPtr[i + 1];
            int cnt = 1; // diagonal always present
            for (NzIdx k = rs; k < re; ++k) {
                const int j = aColIdx[k];
                if (j == i || j < 0 || j >= n) {
                    continue;
                }
                const int u = std::min(i, j);
                const int v = std::max(i, j);
                if (keepEdge(u, v)) {
                    cnt++;
                }
            }
            rowCounts[static_cast<std::size_t>(i)] = cnt;
        }

        b.rp.assign(static_cast<std::size_t>(n + 1), 0);
        for (int i = 0; i < n; ++i) {
            b.rp[static_cast<std::size_t>(i + 1)] =
                b.rp[static_cast<std::size_t>(i)] + static_cast<long long>(rowCounts[static_cast<std::size_t>(i)]);
        }
        b.nnz = b.rp[static_cast<std::size_t>(n)];
        b.ci.resize(static_cast<std::size_t>(b.nnz));
        b.val.resize(static_cast<std::size_t>(b.nnz));

        // Pass 4b: Fill each row independently, sorted by column index
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const NzIdx rs = aRowPtr[i];
            const NzIdx re = aRowPtr[i + 1];
            long long pos = b.rp[static_cast<std::size_t>(i)];

            double diagVal = 0.0;
            if (cfg.archetype == BArchetype::B5_ConsistIllcond) {
                diagVal = 1e-4 * rho[static_cast<std::size_t>(i)];
            } else if (cfg.archetype == BArchetype::B6_ConsistSubset) {
                diagVal = 0.35 * rho[static_cast<std::size_t>(i)];
            } else if (cfg.archetype == BArchetype::B8_IndefBuckling) {
                diagVal = 0.20 * nodeSign[static_cast<std::size_t>(i)] * rho[static_cast<std::size_t>(i)];
            } else {
                diagVal = 0.05 * rho[static_cast<std::size_t>(i)];
            }

            const long long diagSlot = pos++;
            b.ci[static_cast<std::size_t>(diagSlot)] = i;

            for (NzIdx k = rs; k < re; ++k) {
                const int j = aColIdx[k];
                if (j == i || j < 0 || j >= n) {
                    continue;
                }
                const int u = std::min(i, j);
                const int v = std::max(i, j);
                if (!keepEdge(u, v)) {
                    continue;
                }
                const double me = edgeMass(u, v);
                double offVal = me;
                double dAdd = alpha * me;

                if (cfg.archetype == BArchetype::B5_ConsistIllcond) {
                    const bool negSign =
                        bgen_detail::HashToUnit01(bgen_detail::EdgeHash(u, v, effSeed + 41ULL)) < signedFrac;
                    offVal = negSign ? -me : me;
                    dAdd = alpha * me;
                } else if (cfg.archetype == BArchetype::B8_IndefBuckling) {
                    const double su = nodeSign[static_cast<std::size_t>(u)];
                    const double sv = nodeSign[static_cast<std::size_t>(v)];
                    if (su * sv > 0.0) {
                        offVal = su * me;
                        dAdd = su * alpha * me;
                    } else {
                        offVal = 0.25 * me;
                        dAdd = 0.50 * nodeSign[static_cast<std::size_t>(i)] * alpha * me;
                    }
                }

                b.ci[static_cast<std::size_t>(pos)] = j;
                b.val[static_cast<std::size_t>(pos)] = offVal;
                pos++;
                diagVal += dAdd;
            }
            b.val[static_cast<std::size_t>(diagSlot)] = diagVal;

            // Keep each row sorted by column index for clean CSR / Matrix Market emission
            const long long rowBegin = b.rp[static_cast<std::size_t>(i)];
            const long long rowEnd = b.rp[static_cast<std::size_t>(i + 1)];
            // Insertion sort is optimal here because A rows are typically nearly sorted
            for (long long p = rowBegin + 1; p < rowEnd; ++p) {
                const int keyC = b.ci[static_cast<std::size_t>(p)];
                const double keyV = b.val[static_cast<std::size_t>(p)];
                long long q = p - 1;
                while (q >= rowBegin && b.ci[static_cast<std::size_t>(q)] > keyC) {
                    b.ci[static_cast<std::size_t>(q + 1)] = b.ci[static_cast<std::size_t>(q)];
                    b.val[static_cast<std::size_t>(q + 1)] = b.val[static_cast<std::size_t>(q)];
                    --q;
                }
                b.ci[static_cast<std::size_t>(q + 1)] = keyC;
                b.val[static_cast<std::size_t>(q + 1)] = keyV;
            }
        }
    }

    // 5. Global physical unit rescaling:
    //    - If cfg.scaleRatioExp is explicitly finite, enforce exact log10(||A||_F / ||B||_F) = scaleRatioExp.
    //    - Otherwise (auto mode), normalize B to physically realistic industrial nodal-mass units
    //      (geometric mean |B_ii| sampled deterministically in [10^-2, 10^+1.5], capped so ||B||_F <= 0.5*||A||_F).
    //      This matches real CAE physics (stiffness K ~ 10^8..10^11, mass M ~ 10^-2..10^2) and avoids
    //      unphysical ||B|| >> 10^6 regimes that trigger LAPACK subspace scaling failures in GCG.
    // Fixed 64-chunk parallel sum for bit-exact OpenMP determinism.
    double chunkFroB[kDetChunks] = {0.0};
    double chunkLogDiagB[kDetChunks] = {0.0};
    long long chunkNzDiagB[kDetChunks] = {0};
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int c = 0; c < kDetChunks; ++c) {
        const int iBegin = static_cast<int>((static_cast<long long>(c) * n) / kDetChunks);
        const int iEnd = static_cast<int>((static_cast<long long>(c + 1) * n) / kDetChunks);
        double locFro = 0.0;
        double locLogD = 0.0;
        long long locCnt = 0;
        for (int i = iBegin; i < iEnd; ++i) {
            const long long rs = b.rp[static_cast<std::size_t>(i)];
            const long long re = b.rp[static_cast<std::size_t>(i + 1)];
            for (long long p = rs; p < re; ++p) {
                const double v = b.val[static_cast<std::size_t>(p)];
                locFro += v * v;
                if (b.ci[static_cast<std::size_t>(p)] == i) {
                    const double ad = std::abs(v);
                    if (ad > 1e-30) {
                        locLogD += std::log10(ad);
                        locCnt++;
                    }
                }
            }
        }
        chunkFroB[c] = locFro;
        chunkLogDiagB[c] = locLogD;
        chunkNzDiagB[c] = locCnt;
    }
    double froSqBRaw = 0.0;
    double logDiagBSum = 0.0;
    long long nzDiagBCnt = 0;
    for (int c = 0; c < kDetChunks; ++c) {
        froSqBRaw += chunkFroB[c];
        logDiagBSum += chunkLogDiagB[c];
        nzDiagBCnt += chunkNzDiagB[c];
    }
    const double froNormBRaw = std::sqrt(std::max(froSqBRaw, 1e-30));
    const double geoDiagBRaw =
        (nzDiagBCnt > 0) ? std::pow(10.0, logDiagBSum / static_cast<double>(nzDiagBCnt)) : 1.0;

    double globalScale = 1.0;
    double scaleExp = cfg.scaleRatioExp;
    if (std::isfinite(scaleExp)) {
        const double targetFroB = std::max(froNormA / std::pow(10.0, scaleExp), 1e-18);
        globalScale = targetFroB / froNormBRaw;
    } else {
        // Deterministically sample realistic nodal mass magnitude in [10^-1.5, 10^+1.5]
        const double u = bgen_detail::HashToUnit01(effSeed ^ 0xabcdef0123456789ULL);
        const double targetGeoDiagB = std::pow(10.0, -1.5 + 3.0 * u);
        globalScale = targetGeoDiagB / std::max(geoDiagBRaw, 1e-30);
        // Ensure ||B||_F <= 0.5 * ||A||_F and ||B||_F <= 1e4 (well-scaled physical mass units)
        const double maxFroB = std::min(0.5 * froNormA, 1e4);
        if (froNormBRaw * globalScale > maxFroB) {
            globalScale = std::max(maxFroB, 1e-18) / froNormBRaw;
        }
        scaleExp = std::log10(std::max(froNormA, 1e-30) / std::max(froNormBRaw * globalScale, 1e-30));
    }

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (long long p = 0; p < b.nnz; ++p) {
        b.val[static_cast<std::size_t>(p)] *= globalScale;
    }

    // 6. Audit generated B matrix
    if (auditOut != nullptr) {
        BGenAuditReport rep;
        rep.archetype = BArchetypeName(cfg.archetype);
        rep.n = n;
        rep.nnzA = nnzA;
        rep.nnzB = b.nnz;
        rep.nnzRatioBA = static_cast<double>(b.nnz) / static_cast<double>(std::max(1LL, nnzA));
        rep.isDiagonal = (b.nnz == static_cast<long long>(n));
        rep.expectedSpd = (cfg.archetype != BArchetype::B8_IndefBuckling);
        rep.froNormA = froNormA;
        rep.scaleRatioExpUsed = scaleExp;

        double dMin = std::numeric_limits<double>::infinity();
        double dMax = -std::numeric_limits<double>::infinity();
        double minAbsNz = std::numeric_limits<double>::infinity();
        double maxAbsD = 0.0;
        double froSqB = 0.0;
        long long posCnt = 0;
        bool allFinite = true;

#ifdef _OPENMP
#pragma omp parallel for reduction(min : dMin, minAbsNz) reduction(max : dMax, maxAbsD) \
    reduction(+ : froSqB, posCnt) reduction(&& : allFinite) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const long long rs = b.rp[static_cast<std::size_t>(i)];
            const long long re = b.rp[static_cast<std::size_t>(i + 1)];
            double di = 0.0;
            for (long long p = rs; p < re; ++p) {
                const double v = b.val[static_cast<std::size_t>(p)];
                if (!std::isfinite(v)) {
                    allFinite = false;
                }
                froSqB += v * v;
                if (b.ci[static_cast<std::size_t>(p)] == i) {
                    di = v;
                }
            }
            if (di < dMin) dMin = di;
            if (di > dMax) dMax = di;
            if (di > 0.0) posCnt++;
            const double ad = std::abs(di);
            if (ad > maxAbsD) maxAbsD = ad;
            if (ad > 1e-30 && ad < minAbsNz) minAbsNz = ad;
        }
        rep.diagMin = dMin;
        rep.diagMax = dMax;
        rep.diagPosFrac = static_cast<double>(posCnt) / static_cast<double>(n);
        rep.diagLogSpan = std::log10(std::max(maxAbsD, 1e-30) / std::max(minAbsNz, 1e-30));
        rep.froNormB = std::sqrt(std::max(froSqB, 1e-30));
        rep.abLog10FroRatio = std::log10(std::max(froNormA, 1e-30) / std::max(rep.froNormB, 1e-30));

        if (cfg.lanczosAuditSteps > 0) {
            bgen_detail::LanczosMinMaxProbe(b, cfg.lanczosAuditSteps, effSeed, rep.estMinEigB, rep.estMaxEigB);
            rep.estCondB = std::abs(rep.estMaxEigB) / std::max(std::abs(rep.estMinEigB), 1e-30);
        }

        if (!allFinite) {
            rep.auditPassed = false;
            rep.message = "Non-finite value detected in generated B";
        } else if (rep.expectedSpd) {
            const bool spdOk = (rep.diagMin > 0.0) && (cfg.lanczosAuditSteps <= 0 || rep.estMinEigB > 0.0);
            rep.auditPassed = spdOk;
            rep.message = spdOk ? "OK (provably SPD element-assembled + audit passed)"
                                : "FAILED SPD audit (non-positive diagonal or Ritz eigenvalue)";
        } else {
            const bool indefOk = (rep.diagPosFrac > 0.05 && rep.diagPosFrac < 0.95);
            rep.auditPassed = indefOk;
            rep.message = indefOk ? "OK (symmetric indefinite buckling B verified)"
                                  : "WARNING: indefinite B did not achieve mixed inertia";
        }
        *auditOut = rep;
    }

#ifdef _OPENMP
    if (cfg.numThreads > 0) {
        omp_set_num_threads(prevThreads);
    }
#endif
    return b;
}

// Write symmetric CSR matrix B in standard Matrix Market lower-triangle symmetric format (1-based).
inline bool WriteMatrixMarketSymmetricLower(const std::string& path,
                                            const GeneratedCsrMatrix& b,
                                            const std::string& comment,
                                            std::string& err) {
    std::ofstream out(path);
    if (!out) {
        err = "Failed to open output Matrix Market file: " + path;
        return false;
    }
    long long lowerNnz = 0;
    for (int i = 0; i < b.n; ++i) {
        const long long rs = b.rp[static_cast<std::size_t>(i)];
        const long long re = b.rp[static_cast<std::size_t>(i + 1)];
        for (long long p = rs; p < re; ++p) {
            if (b.ci[static_cast<std::size_t>(p)] <= i) {
                lowerNnz++;
            }
        }
    }

    out << "%%MatrixMarket matrix coordinate real symmetric\n";
    out << "% Generated by AI4Eigen eigen_b_generator.hpp\n";
    if (!comment.empty()) {
        out << "% " << comment << "\n";
    }
    out << b.n << " " << b.n << " " << lowerNnz << "\n";

    // Buffered string formatting for high throughput on multi-million NNZ matrices
    std::ostringstream oss;
    oss << std::setprecision(15);

    for (int i = 0; i < b.n; ++i) {
        const long long rs = b.rp[static_cast<std::size_t>(i)];
        const long long re = b.rp[static_cast<std::size_t>(i + 1)];
        for (long long p = rs; p < re; ++p) {
            const int j = b.ci[static_cast<std::size_t>(p)];
            if (j <= i) {
                oss << (i + 1) << ' ' << (j + 1) << ' ' << b.val[static_cast<std::size_t>(p)] << '\n';
                if (oss.tellp() >= (1 << 19)) {
                    out << oss.str();
                    oss.str("");
                    oss.clear();
                }
            }
        }
    }
    const std::string tail = oss.str();
    if (!tail.empty()) {
        out << tail;
    }
    if (!out.good()) {
        err = "I/O write error on: " + path;
        return false;
    }
    return true;
}

} // namespace ai4eigen
