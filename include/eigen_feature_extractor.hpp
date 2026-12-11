#pragma once

// EigenFeatV2: Fast, Permutation-Invariant, Physics-Grounded Feature Extractor
// for Symmetric / Generalized Symmetric Eigenvalue Parameter Recommendation (AI4Eigen).
//
// Core design:
//   - Group A (18): Single/two-pass CSR structural, O(N) log-histogram quantiles (zero sort),
//                   Gershgorin bounds, Jacobi-scaled Gershgorin radius, coupling & SPD risk.
//   - Group B ( 8): Intrinsic-seed BFS level-set profile (effective dimension d_eff, separator
//                   width proxy W_max/W_rms, sparse LDL fill-in & flop surrogates).
//   - Group C (14): Fused 8-step Raw + Jacobi-preconditioned Lanczos (single CSR read per step)
//                   with intrinsic permutation-invariant start vector + zero-extra-SpMV Givens QR
//                   MINRES residual decay & log-compressed spectral condition / Jacobi gain.
//   - Group D (10): Optional B-matrix & coupled (A, B) pencil summary features for GHEP.
//
// Baseline: C++17, zero external dependencies beyond standard library + optional OpenMP.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace ai4eigen {

struct EigenFeatureConfig {
    int lanczosSteps = 8;          // Fused raw + Jacobi Lanczos steps (8 SpMVs total)
    bool enableBfs = true;         // Enable Group B (BFS topology & fill-in surrogates)
    int bfsTwoPassMaxDim = 200000; // Use 2-pass pseudo-peripheral BFS up to this dim, 1-pass above
    int numThreads = 0;            // 0 => keep current OpenMP thread setting
};

struct EigenFeatureResult {
    std::vector<std::string> names;
    std::vector<double> values;
};

namespace detail {

inline double LogHistQuantile(const std::vector<double>& v, double vmin, double vmax, double q) {
    const int n = static_cast<int>(v.size());
    if (n <= 0 || vmax <= vmin * (1.0 + 1e-12)) {
        return vmin;
    }
    constexpr int kBins = 256;
    const double lmin = std::log10(std::max(vmin, 1e-30));
    const double lmax = std::log10(std::max(vmax, 1e-30));
    const double invSpan = (lmax > lmin) ? (static_cast<double>(kBins - 1) / (lmax - lmin)) : 0.0;

    long long hist[kBins] = {0};
#ifdef _OPENMP
#pragma omp parallel
#endif
    {
        long long local[kBins] = {0};
#ifdef _OPENMP
#pragma omp for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const double lv = std::log10(std::max(v[i], 1e-30));
            const int b = std::clamp(static_cast<int>((lv - lmin) * invSpan), 0, kBins - 1);
            local[b]++;
        }
#ifdef _OPENMP
#pragma omp critical
#endif
        for (int b = 0; b < kBins; ++b) {
            hist[b] += local[b];
        }
    }

    const long long target = static_cast<long long>(q * static_cast<double>(n));
    long long acc = 0;
    for (int b = 0; b < kBins; ++b) {
        acc += hist[b];
        if (acc >= target) {
            const double lv = lmin + (static_cast<double>(b) + 0.5) / std::max(invSpan, 1e-30);
            return std::pow(10.0, lv);
        }
    }
    return vmax;
}

inline void SymmetricTridiagEigenvalues(const std::vector<double>& alpha,
                                        const std::vector<double>& beta,
                                        std::vector<double>& eigs) {
    const int m = static_cast<int>(alpha.size());
    eigs.clear();
    if (m <= 0) {
        return;
    }
    std::vector<double> mat(static_cast<std::size_t>(m) * static_cast<std::size_t>(m), 0.0);
    for (int i = 0; i < m; ++i) {
        mat[static_cast<std::size_t>(i) * m + i] = alpha[i];
        if (i + 1 < m && i < static_cast<int>(beta.size())) {
            mat[static_cast<std::size_t>(i) * m + (i + 1)] = beta[i];
            mat[static_cast<std::size_t>(i + 1) * m + i] = beta[i];
        }
    }
    for (int sweep = 0; sweep < 50; ++sweep) {
        double off = 0.0;
        for (int i = 0; i < m; ++i) {
            for (int j = i + 1; j < m; ++j) {
                const double aij = mat[static_cast<std::size_t>(i) * m + j];
                off += aij * aij;
            }
        }
        if (off < 1e-28) {
            break;
        }
        for (int p = 0; p < m; ++p) {
            for (int q = p + 1; q < m; ++q) {
                const double apq = mat[static_cast<std::size_t>(p) * m + q];
                if (std::abs(apq) < 1e-18) {
                    continue;
                }
                const double app = mat[static_cast<std::size_t>(p) * m + p];
                const double aqq = mat[static_cast<std::size_t>(q) * m + q];
                const double tau = (aqq - app) / (2.0 * apq);
                const double t = (tau >= 0.0)
                                     ? (1.0 / (tau + std::sqrt(1.0 + tau * tau)))
                                     : (-1.0 / (-tau + std::sqrt(1.0 + tau * tau)));
                const double c = 1.0 / std::sqrt(1.0 + t * t);
                const double s = t * c;
                mat[static_cast<std::size_t>(p) * m + p] = app - t * apq;
                mat[static_cast<std::size_t>(q) * m + q] = aqq + t * apq;
                mat[static_cast<std::size_t>(p) * m + q] = 0.0;
                mat[static_cast<std::size_t>(q) * m + p] = 0.0;
                for (int r = 0; r < m; ++r) {
                    if (r == p || r == q) {
                        continue;
                    }
                    const double arp = mat[static_cast<std::size_t>(r) * m + p];
                    const double arq = mat[static_cast<std::size_t>(r) * m + q];
                    const double nrp = c * arp - s * arq;
                    const double nrq = s * arp + c * arq;
                    mat[static_cast<std::size_t>(r) * m + p] = nrp;
                    mat[static_cast<std::size_t>(p) * m + r] = nrp;
                    mat[static_cast<std::size_t>(r) * m + q] = nrq;
                    mat[static_cast<std::size_t>(q) * m + r] = nrq;
                }
            }
        }
    }
    eigs.resize(static_cast<std::size_t>(m));
    for (int i = 0; i < m; ++i) {
        eigs[i] = mat[static_cast<std::size_t>(i) * m + i];
    }
    std::sort(eigs.begin(), eigs.end());
}

inline double MinresResidualFromLanczos(const std::vector<double>& alpha,
                                        const std::vector<double>& beta,
                                        int k) {
    if (k <= 0 || k > static_cast<int>(alpha.size())) {
        return 1.0;
    }
    std::vector<std::vector<double>> H(static_cast<std::size_t>(k + 1),
                                       std::vector<double>(static_cast<std::size_t>(k), 0.0));
    for (int i = 0; i < k; ++i) {
        H[i][i] = alpha[i];
        if (i + 1 < k && i < static_cast<int>(beta.size())) {
            H[i][i + 1] = beta[i];
            H[i + 1][i] = beta[i];
        }
    }
    H[k][k - 1] = (k - 1 < static_cast<int>(beta.size())) ? beta[k - 1] : 0.0;

    std::vector<double> g(static_cast<std::size_t>(k + 1), 0.0);
    g[0] = 1.0;
    for (int i = 0; i < k; ++i) {
        const double a = H[i][i];
        const double b = H[i + 1][i];
        const double r = std::hypot(a, b);
        if (r < 1e-30) {
            continue;
        }
        const double c = a / r;
        const double s = b / r;
        for (int j = i; j < k; ++j) {
            const double t1 = c * H[i][j] + s * H[i + 1][j];
            const double t2 = -s * H[i][j] + c * H[i + 1][j];
            H[i][j] = t1;
            H[i + 1][j] = t2;
        }
        const double g1 = c * g[i] + s * g[i + 1];
        const double g2 = -s * g[i] + c * g[i + 1];
        g[i] = g1;
        g[i + 1] = g2;
    }
    return std::clamp(std::abs(g[k]), 1e-16, 1.0);
}

inline double ClampSafe(double x, double lo = -30.0, double hi = 30.0) {
    if (!std::isfinite(x)) {
        return 0.0;
    }
    return std::clamp(x, lo, hi);
}

} // namespace detail

// Extract 40 core A-matrix features (+ 10 B-matrix/pencil features if bRowPtr != nullptr).
// Expects full symmetric CSR representation for A (and optional B).
template <typename NzIdx = int>
EigenFeatureResult ExtractEigenFeatures(int n,
                                        const NzIdx* aRowPtr,
                                        const int* aColIdx,
                                        const double* aVal,
                                        const NzIdx* bRowPtr = nullptr,
                                        const int* bColIdx = nullptr,
                                        const double* bVal = nullptr,
                                        const EigenFeatureConfig& cfg = EigenFeatureConfig{}) {
    EigenFeatureResult out;
    if (n <= 0 || aRowPtr == nullptr || aColIdx == nullptr || aVal == nullptr) {
        return out;
    }

#ifdef _OPENMP
    int prevThreads = omp_get_max_threads();
    if (cfg.numThreads > 0) {
        omp_set_num_threads(cfg.numThreads);
    }
#endif

    const long long nnz = static_cast<long long>(aRowPtr[n]);
    std::vector<double> diag(static_cast<std::size_t>(n), 0.0);
    std::vector<double> absDiag(static_cast<std::size_t>(n), 0.0);
    std::vector<double> invSqrtD(static_cast<std::size_t>(n), 1.0);
    std::vector<double> rowR(static_cast<std::size_t>(n), 0.0);
    std::vector<double> degD(static_cast<std::size_t>(n), 0.0);

    // === GROUP A (18 features) ===
    double maxAbsDiag = 0.0;
    int maxDeg = 0;
    int minDegGt1 = 1000000000;
    double degSum = 0.0;
    double degSq = 0.0;
    double froSqA = 0.0;
    long long diagPosCnt = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(max : maxAbsDiag, maxDeg) reduction(min : minDegGt1) \
    reduction(+ : degSum, degSq, froSqA, diagPosCnt) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const NzIdx s = aRowPtr[i];
        const NzIdx e = aRowPtr[i + 1];
        const int d = static_cast<int>(e - s);
        degD[i] = static_cast<double>(d);
        degSum += static_cast<double>(d);
        degSq += static_cast<double>(d) * static_cast<double>(d);
        if (d > maxDeg) {
            maxDeg = d;
        }
        if (d > 1 && d < minDegGt1) {
            minDegGt1 = d;
        }
        double di = 0.0;
        double R = 0.0;
        double rowF2 = 0.0;
        for (NzIdx k = s; k < e; ++k) {
            const double v = aVal[k];
            rowF2 += v * v;
            if (aColIdx[k] == i) {
                di = v;
            } else {
                R += std::abs(v);
            }
        }
        froSqA += rowF2;
        diag[i] = di;
        const double ad = std::abs(di);
        absDiag[i] = ad;
        rowR[i] = R;
        if (ad > maxAbsDiag) {
            maxAbsDiag = ad;
        }
        if (di > 0.0) {
            diagPosCnt++;
        }
    }

    // Numerical hygiene clamp: prevent near-zero pivots (e.g. rail_20209) from blowing up invSqrtD
    const double zeroThr = 1e-15 * std::max(maxAbsDiag, 1e-30);
    const double scaleFloor = 1e-12 * std::max(maxAbsDiag, 1e-30);
    double minNzDiag = 1e300;
    double absDSum = 0.0;
    double absDSq = 0.0;
    long long diagZeroCnt = 0;
    long long ddCnt = 0;
    long long gershNegCnt = 0;
    double gershMax = -1e300;
    double gershMin = 1e300;

#ifdef _OPENMP
#pragma omp parallel for reduction(min : minNzDiag, gershMin) reduction(max : gershMax) \
    reduction(+ : absDSum, absDSq, diagZeroCnt, ddCnt, gershNegCnt) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const double di = diag[i];
        const double ad = absDiag[i];
        const double R = rowR[i];
        absDSum += ad;
        absDSq += ad * ad;
        if (ad <= zeroThr) {
            diagZeroCnt++;
            invSqrtD[i] = 1.0 / std::sqrt(std::max(maxAbsDiag, 1.0));
        } else {
            if (ad < minNzDiag) {
                minNzDiag = ad;
            }
            invSqrtD[i] = 1.0 / std::sqrt(std::max(ad, scaleFloor));
        }
        if (ad >= R) {
            ddCnt++;
        }
        if (di - R < 0.0) {
            gershNegCnt++;
        }
        if (di + R > gershMax) {
            gershMax = di + R;
        }
        if (di - R < gershMin) {
            gershMin = di - R;
        }
    }
    if (minNzDiag > 1e299) {
        minNzDiag = 1e-30;
    }

    double jacRMax = 0.0;
    double jacRSum = 0.0;
    long long negOff = 0;
    long long strongOff = 0;
    long long totOff = 0;

#ifdef _OPENMP
#pragma omp parallel for reduction(max : jacRMax) reduction(+ : jacRSum, negOff, strongOff, totOff) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const NzIdx s = aRowPtr[i];
        const NzIdx e = aRowPtr[i + 1];
        const double si = invSqrtD[i];
        double jR = 0.0;
        for (NzIdx k = s; k < e; ++k) {
            const int j = aColIdx[k];
            if (j == i) {
                continue;
            }
            const double v = aVal[k];
            totOff++;
            if (v < 0.0) {
                negOff++;
            }
            const double sv = std::abs(v) * si * invSqrtD[j];
            jR += sv;
            if (sv > 0.25) {
                strongOff++;
            }
        }
        jacRSum += jR;
        if (jR > jacRMax) {
            jacRMax = jR;
        }
    }

    const double avgDeg = static_cast<double>(nnz) / static_cast<double>(n);
    const double degCv = std::sqrt(std::max(0.0, degSq / n - avgDeg * avgDeg)) / std::max(avgDeg, 1e-12);
    const double degP50 = detail::LogHistQuantile(degD, 1.0, static_cast<double>(std::max(1, maxDeg)), 0.50);
    const double degP90 = detail::LogHistQuantile(degD, 1.0, static_cast<double>(std::max(1, maxDeg)), 0.90);
    const double diagMinPos = std::min(minNzDiag, maxAbsDiag);
    const double diagP10 = detail::LogHistQuantile(absDiag, diagMinPos, maxAbsDiag, 0.10);
    const double diagP50 = detail::LogHistQuantile(absDiag, diagMinPos, maxAbsDiag, 0.50);
    const double diagP90 = detail::LogHistQuantile(absDiag, diagMinPos, maxAbsDiag, 0.90);
    const double absDMean = absDSum / static_cast<double>(n);
    const double absDCv = std::sqrt(std::max(0.0, absDSq / n - absDMean * absDMean)) / std::max(absDMean, 1e-30);

    // === GROUP B (8 features): Permutation-invariant intrinsic-seed BFS topology ===
    int bfsD = 0;
    double wMax = 0.0;
    double wRms = 1.0;
    double effDim = 2.0;
    long long lccNodes = n;
    if (cfg.enableBfs) {
        int start0 = 0;
        double bestKey = -1e300;
        for (int i = 0; i < n; ++i) {
            const int d = static_cast<int>(aRowPtr[i + 1] - aRowPtr[i]);
            if (d == minDegGt1) {
                const double key = absDiag[i] * 1.000001 + rowR[i] * 0.314159;
                if (key > bestKey) {
                    bestKey = key;
                    start0 = i;
                }
            }
        }
        std::vector<std::uint8_t> vis(static_cast<std::size_t>(n), 0);
        std::vector<int> frontier;
        std::vector<int> nextF;
        frontier.reserve(static_cast<std::size_t>(n / 8 + 64));
        nextF.reserve(static_cast<std::size_t>(n / 8 + 64));

        auto runBfs = [&](int src, std::uint8_t mark, std::vector<int>& levels, int& farNode) {
            levels.clear();
            frontier.clear();
            frontier.push_back(src);
            vis[src] = mark;
            farNode = src;
            while (!frontier.empty()) {
                levels.push_back(static_cast<int>(frontier.size()));
                nextF.clear();
                int bestD = 1000000000;
                double bestK = -1e300;
                for (int u : frontier) {
                    const NzIdx s = aRowPtr[u];
                    const NzIdx e = aRowPtr[u + 1];
                    const int du = static_cast<int>(e - s);
                    const double ku = absDiag[u] * 1.000001 + rowR[u] * 0.314159;
                    if (du < bestD || (du == bestD && ku > bestK)) {
                        bestD = du;
                        bestK = ku;
                        farNode = u;
                    }
                    for (NzIdx k = s; k < e; ++k) {
                        const int v = aColIdx[k];
                        if (vis[v] != mark) {
                            vis[v] = mark;
                            nextF.push_back(v);
                        }
                    }
                }
                frontier.swap(nextF);
            }
        };

        std::vector<int> lv;
        int far1 = start0;
        runBfs(start0, 1, lv, far1);
        if (n <= cfg.bfsTwoPassMaxDim) {
            int far2 = far1;
            runBfs(far1, 2, lv, far2);
        }

        bfsD = static_cast<int>(lv.size());
        lccNodes = 0;
        wMax = 0.0;
        double wSq = 0.0;
        std::vector<double> cumV(static_cast<std::size_t>(bfsD), 0.0);
        for (int l = 0; l < bfsD; ++l) {
            lccNodes += lv[l];
            cumV[l] = static_cast<double>(lccNodes);
            if (static_cast<double>(lv[l]) > wMax) {
                wMax = static_cast<double>(lv[l]);
            }
            wSq += static_cast<double>(lv[l]) * static_cast<double>(lv[l]);
        }
        wRms = std::sqrt(wSq / static_cast<double>(std::max(1, bfsD)));

        const int r1 = std::max(1, static_cast<int>(0.15 * bfsD));
        const int r2 = std::min(bfsD - 1, std::max(r1 + 1, static_cast<int>(0.55 * bfsD)));
        if (bfsD >= 4 && r2 > r1 && cumV[r2] > cumV[r1]) {
            double sx = 0.0, sy = 0.0, sxx = 0.0, sxy = 0.0;
            int cnt = 0;
            for (int r = r1; r <= r2; ++r) {
                const double lx = std::log(static_cast<double>(r + 1));
                const double ly = std::log(cumV[r]);
                sx += lx;
                sy += ly;
                sxx += lx * lx;
                sxy += lx * ly;
                cnt++;
            }
            const double denom = static_cast<double>(cnt) * sxx - sx * sx;
            if (denom > 1e-12) {
                effDim = (static_cast<double>(cnt) * sxy - sx * sy) / denom;
            }
        } else if (bfsD <= 3) {
            effDim = 5.0;
        }
    }
    const double estBandFill = static_cast<double>(n) * std::max(1.0, wRms);
    const double estLdlFlops = static_cast<double>(n) * std::max(1.0, wRms) * std::max(1.0, wRms);

    // === GROUP C (14 features): Fused Raw + Jacobi Lanczos + MINRES Residual Decay ===
    const int mSteps = std::clamp(cfg.lanczosSteps, 4, 16);
    std::vector<double> vrPrev(static_cast<std::size_t>(n), 0.0);
    std::vector<double> vrCurr(static_cast<std::size_t>(n), 0.0);
    std::vector<double> wr(static_cast<std::size_t>(n), 0.0);
    std::vector<double> vjPrev(static_cast<std::size_t>(n), 0.0);
    std::vector<double> vjCurr(static_cast<std::size_t>(n), 0.0);
    std::vector<double> wj(static_cast<std::size_t>(n), 0.0);

    double n0Sq = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : n0Sq) schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const double d = static_cast<double>(aRowPtr[i + 1] - aRowPtr[i]);
        const double x = 1.0 + 0.37 * std::sin(d * 1.6180339887) +
                         0.29 * std::cos(std::log10(absDiag[i] / std::max(absDMean, 1e-30) + 1e-6) * 3.14159265);
        vrCurr[i] = x;
        n0Sq += x * x;
    }
    const double invN0 = 1.0 / std::sqrt(std::max(n0Sq, 1e-30));
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < n; ++i) {
        const double v = vrCurr[i] * invN0;
        vrCurr[i] = v;
        vjCurr[i] = v;
    }

    std::vector<double> aRaw, bRaw, aJac, bJac;
    aRaw.reserve(static_cast<std::size_t>(mSteps));
    bRaw.reserve(static_cast<std::size_t>(mSteps));
    aJac.reserve(static_cast<std::size_t>(mSteps));
    bJac.reserve(static_cast<std::size_t>(mSteps));

    double brPrev = 0.0;
    double bjPrev = 0.0;
    bool rawAlive = true;
    bool jacAlive = true;

    for (int s = 0; s < mSteps && (rawAlive || jacAlive); ++s) {
        double ar = 0.0;
        double aj = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : ar, aj) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const NzIdx rs = aRowPtr[i];
            const NzIdx re = aRowPtr[i + 1];
            double sr = 0.0;
            double sj = 0.0;
            for (NzIdx k = rs; k < re; ++k) {
                const int j = aColIdx[k];
                const double v = aVal[k];
                sr += v * vrCurr[j];
                sj += v * (invSqrtD[j] * vjCurr[j]);
            }
            if (rawAlive) {
                const double wri = sr - brPrev * vrPrev[i];
                wr[i] = wri;
                ar += vrCurr[i] * wri;
            }
            if (jacAlive) {
                const double wji = invSqrtD[i] * sj - bjPrev * vjPrev[i];
                wj[i] = wji;
                aj += vjCurr[i] * wji;
            }
        }
        if (rawAlive) {
            aRaw.push_back(ar);
        }
        if (jacAlive) {
            aJac.push_back(aj);
        }

        double brSq = 0.0;
        double bjSq = 0.0;
#ifdef _OPENMP
#pragma omp parallel for reduction(+ : brSq, bjSq) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            if (rawAlive) {
                const double wri = wr[i] - ar * vrCurr[i];
                wr[i] = wri;
                brSq += wri * wri;
            }
            if (jacAlive) {
                const double wji = wj[i] - aj * vjCurr[i];
                wj[i] = wji;
                bjSq += wji * wji;
            }
        }
        const double br = std::sqrt(brSq);
        const double bj = std::sqrt(bjSq);
        if (rawAlive) {
            bRaw.push_back(br);
            if (br < 1e-14) {
                rawAlive = false;
            }
        }
        if (jacAlive) {
            bJac.push_back(bj);
            if (bj < 1e-14) {
                jacAlive = false;
            }
        }
        const double ibr = rawAlive ? (1.0 / br) : 0.0;
        const double ibj = jacAlive ? (1.0 / bj) : 0.0;
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            if (rawAlive) {
                vrPrev[i] = vrCurr[i];
                vrCurr[i] = wr[i] * ibr;
            }
            if (jacAlive) {
                vjPrev[i] = vjCurr[i];
                vjCurr[i] = wj[i] * ibj;
            }
        }
        brPrev = br;
        bjPrev = bj;
    }

    std::vector<double> eRaw, eJac;
    detail::SymmetricTridiagEigenvalues(aRaw, bRaw, eRaw);
    detail::SymmetricTridiagEigenvalues(aJac, bJac, eJac);

    auto getEig = [](const std::vector<double>& e, int idx) {
        if (e.empty()) {
            return 0.0;
        }
        return e[static_cast<std::size_t>(std::clamp(idx, 0, static_cast<int>(e.size()) - 1))];
    };
    const double rMin = getEig(eRaw, 0);
    const double r2 = getEig(eRaw, 1);
    const double r4 = getEig(eRaw, 3);
    const double rMid = getEig(eRaw, static_cast<int>(eRaw.size()) / 2);
    const double rMax = getEig(eRaw, static_cast<int>(eRaw.size()) - 1);
    const double rSpan = std::max(rMax - rMin, 1e-30);
    const double rKappa = std::log10(std::max(std::abs(rMax), 1e-30) /
                                     std::max(std::abs(rMin), 1e-15 * std::max(std::abs(rMax), 1e-30)));

    const double jMin = getEig(eJac, 0);
    const double j2 = getEig(eJac, 1);
    const double jMax = getEig(eJac, static_cast<int>(eJac.size()) - 1);
    const double jSpan = std::max(jMax - jMin, 1e-30);
    const double jKappa = std::log10(std::max(std::abs(jMax), 1e-30) /
                                     std::max(std::abs(jMin), 1e-15 * std::max(std::abs(jMax), 1e-30)));

    const double mrRawHalf = std::log10(detail::MinresResidualFromLanczos(aRaw, bRaw, std::min(mSteps / 2, static_cast<int>(aRaw.size()))));
    const double mrRawFull = std::log10(detail::MinresResidualFromLanczos(aRaw, bRaw, static_cast<int>(aRaw.size())));
    const double mrJacFull = std::log10(detail::MinresResidualFromLanczos(aJac, bJac, static_cast<int>(aJac.size())));

    auto push = [&](const char* name, double val) {
        out.names.emplace_back(name);
        out.values.push_back(detail::ClampSafe(val, -30.0, 30.0));
    };

    // Emit Group A (18)
    push("log10_N", std::log10(static_cast<double>(n)));
    push("log10_NNZ", std::log10(static_cast<double>(std::max(1LL, nnz))));
    push("avg_deg", avgDeg);
    push("max_deg_ratio", static_cast<double>(maxDeg) / std::max(avgDeg, 1e-12));
    push("deg_cv", degCv);
    push("deg_p90_p50", degP90 / std::max(degP50, 1.0));
    push("log10_diag_dyn", std::log10(std::max(maxAbsDiag, 1e-30) / std::max(minNzDiag, 1e-30)));
    push("log10_diag_cv", std::log10(absDCv + 1e-12));
    push("diag_p90_p10_log", std::log10(std::max(diagP90, 1e-30) / std::max(diagP10, 1e-30)));
    push("diag_pos_frac", static_cast<double>(diagPosCnt) / static_cast<double>(n));
    push("diag_zero_frac", static_cast<double>(diagZeroCnt) / static_cast<double>(n));
    push("diag_dom_frac", static_cast<double>(ddCnt) / static_cast<double>(n));
    push("gersh_neg_frac", static_cast<double>(gershNegCnt) / static_cast<double>(n));
    push("log10_gersh_spread_raw", std::log10(std::max(gershMax - gershMin, 1e-30) / std::max(diagP50, 1e-30)));
    push("log10_jacobi_gersh_max_R", std::log10(jacRMax + 1e-12));
    push("log10_jacobi_gersh_mean_R", std::log10(jacRSum / static_cast<double>(n) + 1e-12));
    push("neg_offdiag_frac", static_cast<double>(negOff) / static_cast<double>(std::max(1LL, totOff)));
    push("strong_coupling_frac", static_cast<double>(strongOff) / static_cast<double>(std::max(1LL, totOff)));

    // Emit Group B (8)
    push("bfs_depth_log", std::log10(static_cast<double>(bfsD) + 1.0));
    push("bfs_wmax_log", std::log10(wMax + 1.0));
    push("bfs_wrms_log", std::log10(wRms + 1.0));
    push("bfs_wmax_over_N", wMax / static_cast<double>(n));
    push("bfs_eff_dim", effDim);
    push("log10_est_band_fill", std::log10(estBandFill));
    push("log10_est_ldl_flops", std::log10(estLdlFlops));
    push("bfs_lcc_frac", static_cast<double>(lccNodes) / static_cast<double>(n));

    // Emit Group C (14, with log-compressed jac_lmax for outlier safety)
    push("lanczos_raw_lmax_log", std::log10(std::max(std::abs(rMax), 1e-30)));
    push("lanczos_raw_lmin_ratio", std::clamp(rMin / std::max(std::abs(rMax), 1e-30), -10.0, 10.0));
    push("lanczos_raw_kappa_log", rKappa);
    push("lanczos_raw_low_gap", (r2 - rMin) / rSpan);
    push("lanczos_raw_low_cluster", (r4 - rMin) / rSpan);
    push("lanczos_raw_median_pos", (rMid - rMin) / rSpan);
    push("lanczos_jac_lmax_log", std::log10(std::max(std::abs(jMax), 1e-30)));
    push("lanczos_jac_lmin_ratio", std::clamp(jMin / std::max(std::abs(jMax), 1e-30), -10.0, 10.0));
    push("lanczos_jac_kappa_log", jKappa);
    push("lanczos_jacobi_gain", rKappa - jKappa);
    push("lanczos_jac_low_gap", (j2 - jMin) / jSpan);
    push("minres_raw_half", mrRawHalf);
    push("minres_raw_full", mrRawFull);
    push("minres_jac_full", mrJacFull);

    // === GROUP D (10 features): Optional B-Matrix & Coupled (A, B) Pencil Summary (GHEP) ===
    if (bRowPtr != nullptr && bColIdx != nullptr && bVal != nullptr) {
        const long long nnzB = static_cast<long long>(bRowPtr[n]);
        double maxAbsB = 0.0;
        double minNzB = 1e300;
        double froSqB = 0.0;
        long long bPosCnt = 0;
        long long bZeroCnt = 0;
        long long bOffDiagCnt = 0;
        double ratioSum = 0.0;
        double ratioSq = 0.0;
        double ratioMax = 0.0;
        double ratioMin = 1e300;

#ifdef _OPENMP
#pragma omp parallel for reduction(max : maxAbsB, ratioMax) reduction(min : minNzB, ratioMin) \
    reduction(+ : froSqB, bPosCnt, bZeroCnt, bOffDiagCnt, ratioSum, ratioSq) schedule(static)
#endif
        for (int i = 0; i < n; ++i) {
            const NzIdx s = bRowPtr[i];
            const NzIdx e = bRowPtr[i + 1];
            double bi = 0.0;
            double rf2 = 0.0;
            for (NzIdx k = s; k < e; ++k) {
                const double v = bVal[k];
                rf2 += v * v;
                if (bColIdx[k] == i) {
                    bi = v;
                } else if (v != 0.0) {
                    bOffDiagCnt++;
                }
            }
            froSqB += rf2;
            const double ab = std::abs(bi);
            if (ab > maxAbsB) {
                maxAbsB = ab;
            }
            if (bi > 0.0) {
                bPosCnt++;
            }
            if (ab <= 1e-30) {
                bZeroCnt++;
            } else {
                if (ab < minNzB) {
                    minNzB = ab;
                }
                const double r = absDiag[i] / ab;
                ratioSum += r;
                ratioSq += r * r;
                if (r > ratioMax) {
                    ratioMax = r;
                }
                if (r > 0.0 && r < ratioMin) {
                    ratioMin = r;
                }
            }
        }
        if (minNzB > 1e299) {
            minNzB = 1e-30;
        }
        if (ratioMin > 1e299) {
            ratioMin = 1e-30;
        }
        const double validCnt = static_cast<double>(std::max(1LL, static_cast<long long>(n) - bZeroCnt));
        const double rMean = ratioSum / validCnt;
        const double rCv = std::sqrt(std::max(0.0, ratioSq / validCnt - rMean * rMean)) / std::max(rMean, 1e-30);

        push("B_is_present", 1.0);
        push("B_is_diagonal", (bOffDiagCnt == 0) ? 1.0 : 0.0);
        push("B_avg_deg", static_cast<double>(nnzB) / static_cast<double>(n));
        push("B_diag_pos_frac", static_cast<double>(bPosCnt) / static_cast<double>(n));
        push("B_diag_zero_frac", static_cast<double>(bZeroCnt) / static_cast<double>(n));
        push("B_log10_diag_dyn", std::log10(std::max(maxAbsB, 1e-30) / std::max(minNzB, 1e-30)));
        push("B_log10_norm_fro", 0.5 * std::log10(std::max(froSqB, 1e-30)));
        push("AB_log10_fro_ratio", 0.5 * std::log10(std::max(froSqA, 1e-30) / std::max(froSqB, 1e-30)));
        push("AB_log10_diag_ratio_dyn", std::log10(std::max(ratioMax, 1e-30) / std::max(ratioMin, 1e-30)));
        push("AB_log10_diag_ratio_cv", std::log10(rCv + 1e-12));
    } else {
        push("B_is_present", 0.0);
        push("B_is_diagonal", 1.0);
        push("B_avg_deg", 1.0);
        push("B_diag_pos_frac", 1.0);
        push("B_diag_zero_frac", 0.0);
        push("B_log10_diag_dyn", 0.0);
        push("B_log10_norm_fro", 0.5 * std::log10(static_cast<double>(n)));
        push("AB_log10_fro_ratio", 0.5 * std::log10(std::max(froSqA, 1e-30) / static_cast<double>(n)));
        push("AB_log10_diag_ratio_dyn", std::log10(std::max(maxAbsDiag, 1e-30) / std::max(minNzDiag, 1e-30)));
        push("AB_log10_diag_ratio_cv", std::log10(absDCv + 1e-12));
    }

#ifdef _OPENMP
    if (cfg.numThreads > 0) {
        omp_set_num_threads(prevThreads);
    }
#endif
    return out;
}

} // namespace ai4eigen
