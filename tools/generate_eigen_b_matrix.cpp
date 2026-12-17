// Standalone C++17 + OpenMP CLI for generating physics-grounded synthetic B matrices
// for Generalized Symmetric Eigenvalue Problems (GHEP: A x = lambda B x) from SuiteSparse A.mtx.
//
// Zero external dependencies; zero hardcoded paths.
// Supports single-archetype output (--out-b) or multi-archetype single-load batch output (--out-dir).

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "eigen_b_generator.hpp"

namespace {

struct CanonicalSymCsr {
    int n = 0;
    long long nnz = 0;
    std::vector<long long> rp;
    std::vector<int> ci;
    std::vector<double> val;
};

// Load Matrix Market (.mtx) and canonicalize into strictly symmetric CSR with sorted unique columns per row.
bool LoadCanonicalSymmetricCsr(const std::string& path, CanonicalSymCsr& m, std::string& err) {
    std::ifstream in(path);
    if (!in) {
        err = "Failed to open file: " + path;
        return false;
    }
    std::string line;
    if (!std::getline(in, line)) {
        err = "Empty file: " + path;
        return false;
    }
    if (line.find("complex") != std::string::npos) {
        err = "Complex Matrix Market input is not supported: " + path;
        return false;
    }
    const bool isSym = (line.find("symmetric") != std::string::npos);
    const bool isPattern = (line.find("pattern") != std::string::npos);

    while (std::getline(in, line)) {
        if (!line.empty() && line[0] != '%') {
            break;
        }
    }
    long long rows = 0, cols = 0, nz = 0;
    {
        std::istringstream iss(line);
        if (!(iss >> rows >> cols >> nz) || rows <= 0 || rows != cols || nz < 0) {
            err = "Invalid Matrix Market header dims in: " + path;
            return false;
        }
    }
    m.n = static_cast<int>(rows);

    std::vector<int> ui;
    std::vector<int> uj;
    std::vector<double> uv;
    ui.reserve(static_cast<std::size_t>(nz));
    uj.reserve(static_cast<std::size_t>(nz));
    uv.reserve(static_cast<std::size_t>(nz));
    std::vector<int> deg(static_cast<std::size_t>(m.n), 0);

    for (long long k = 0; k < nz; ++k) {
        int i = 0, j = 0;
        double v = 1.0;
        if (isPattern) {
            if (!(in >> i >> j)) {
                err = "Unexpected EOF in pattern matrix: " + path;
                return false;
            }
        } else {
            if (!(in >> i >> j >> v)) {
                err = "Unexpected EOF in coordinate matrix: " + path;
                return false;
            }
        }
        --i;
        --j;
        if (i < 0 || i >= m.n || j < 0 || j >= m.n) {
            err = "Index out of range in: " + path;
            return false;
        }
        ui.push_back(i);
        uj.push_back(j);
        uv.push_back(v);
        deg[static_cast<std::size_t>(i)]++;
        if (i != j) {
            // Always symmetrize structural pattern for B generation
            deg[static_cast<std::size_t>(j)]++;
        }
    }

    // Build raw CSR
    std::vector<long long> rawRp(static_cast<std::size_t>(m.n + 1), 0);
    for (int i = 0; i < m.n; ++i) {
        rawRp[static_cast<std::size_t>(i + 1)] =
            rawRp[static_cast<std::size_t>(i)] + static_cast<long long>(deg[static_cast<std::size_t>(i)]);
    }
    const long long rawNnz = rawRp[static_cast<std::size_t>(m.n)];
    std::vector<int> rawCi(static_cast<std::size_t>(rawNnz));
    std::vector<double> rawVal(static_cast<std::size_t>(rawNnz));
    std::vector<long long> cur = rawRp;

    for (std::size_t k = 0; k < ui.size(); ++k) {
        const int i = ui[k];
        const int j = uj[k];
        const double v = uv[k];
        const long long p = cur[static_cast<std::size_t>(i)]++;
        rawCi[static_cast<std::size_t>(p)] = j;
        rawVal[static_cast<std::size_t>(p)] = isSym ? v : 0.5 * v;
        if (i != j) {
            const long long q = cur[static_cast<std::size_t>(j)]++;
            rawCi[static_cast<std::size_t>(q)] = i;
            rawVal[static_cast<std::size_t>(q)] = isSym ? v : 0.5 * v;
        } else if (!isSym) {
            rawVal[static_cast<std::size_t>(p)] = v;
        }
    }

    // Sort & deduplicate each row so every neighbor appears once
    std::vector<int> cleanDeg(static_cast<std::size_t>(m.n), 0);
#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < m.n; ++i) {
        const long long rs = rawRp[static_cast<std::size_t>(i)];
        const long long re = rawRp[static_cast<std::size_t>(i + 1)];
        const std::size_t len = static_cast<std::size_t>(re - rs);
        std::vector<std::pair<int, double>> row(len);
        for (std::size_t t = 0; t < len; ++t) {
            row[t] = {rawCi[static_cast<std::size_t>(rs) + t], rawVal[static_cast<std::size_t>(rs) + t]};
        }
        std::sort(row.begin(), row.end(),
                  [](const std::pair<int, double>& a, const std::pair<int, double>& b) { return a.first < b.first; });
        std::size_t w = 0;
        for (std::size_t t = 0; t < len; ++t) {
            if (w > 0 && row[w - 1].first == row[t].first) {
                row[w - 1].second += row[t].second;
            } else {
                row[w++] = row[t];
            }
        }
        for (std::size_t t = 0; t < w; ++t) {
            rawCi[static_cast<std::size_t>(rs) + t] = row[t].first;
            rawVal[static_cast<std::size_t>(rs) + t] = row[t].second;
        }
        cleanDeg[static_cast<std::size_t>(i)] = static_cast<int>(w);
    }

    m.rp.assign(static_cast<std::size_t>(m.n + 1), 0);
    for (int i = 0; i < m.n; ++i) {
        m.rp[static_cast<std::size_t>(i + 1)] =
            m.rp[static_cast<std::size_t>(i)] + static_cast<long long>(cleanDeg[static_cast<std::size_t>(i)]);
    }
    m.nnz = m.rp[static_cast<std::size_t>(m.n)];
    m.ci.resize(static_cast<std::size_t>(m.nnz));
    m.val.resize(static_cast<std::size_t>(m.nnz));

#ifdef _OPENMP
#pragma omp parallel for schedule(static)
#endif
    for (int i = 0; i < m.n; ++i) {
        const long long src = rawRp[static_cast<std::size_t>(i)];
        const long long dst = m.rp[static_cast<std::size_t>(i)];
        const int cnt = cleanDeg[static_cast<std::size_t>(i)];
        for (int t = 0; t < cnt; ++t) {
            m.ci[static_cast<std::size_t>(dst + t)] = rawCi[static_cast<std::size_t>(src + t)];
            m.val[static_cast<std::size_t>(dst + t)] = rawVal[static_cast<std::size_t>(src + t)];
        }
    }
    return true;
}

std::vector<std::string> SplitCsv(const std::string& s) {
    std::vector<std::string> out;
    std::stringstream ss(s);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (!item.empty()) {
            out.push_back(item);
        }
    }
    return out;
}

std::string JsonEscape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (char c : s) {
        if (c == '\\') out += "\\\\";
        else if (c == '"') out += "\\\"";
        else out.push_back(c);
    }
    return out;
}

void PrintUsage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  Single output:\n"
              << "    " << prog << " --mtx-a <A.mtx> --archetype <B1..B8> --out-b <B.mtx> [options]\n"
              << "  Multi-archetype batch (single load of A.mtx):\n"
              << "    " << prog << " --mtx-a <A.mtx> --archetypes <B1,B4,...> --out-dir <dir> --prefix <name> [options]\n"
              << "\nArchetypes:\n"
              << "  B1_lump_smooth | B2_lump_multimat | B3_lump_rotational |\n"
              << "  B4_consist_galerkin | B5_consist_illcond | B6_consist_subset |\n"
              << "  B7_coupled_aniso | B8_indef_buckling\n"
              << "\nOptions:\n"
              << "  --seed <uint64>          Deterministic seed (default: 20260401)\n"
              << "  --scale-ratio-exp <f64>  Target log10(||A||_F / ||B||_F) (default: auto physical mass units)\n"
              << "  --regions <int>          Voronoi material subdomains in [2,16] (default: 6)\n"
              << "  --contrast-exp <f64>     Material density contrast 10^x (default: 5.0)\n"
              << "  --dof-stride <int>       DOF block stride for B3 (default: 6)\n"
              << "  --rot-eps <f64>          Rotational inertia ratio for B3 (default: 1e-5)\n"
              << "  --alpha <f64>            Galerkin alpha for B4 (default: 2.0)\n"
              << "  --delta <f64>            Ill-conditioned delta for B5 (default: 0.015)\n"
              << "  --subset-frac <f64>      Edge retention fraction for B6 (default: 0.35)\n"
              << "  --audit-steps <int>      Lanczos SPD audit steps (default: 6, 0=off)\n"
              << "  --threads <int>          OpenMP thread count (default: 0=env)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mtxA, outB, outDir, prefix, singleArch, multiArchs;
    ai4eigen::BGenConfig cfg;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto needVal = [&](std::string& dst) -> bool {
            if (i + 1 >= argc) {
                std::cerr << "Missing value for " << arg << "\n";
                return false;
            }
            dst = argv[++i];
            return true;
        };
        std::string v;
        if (arg == "--mtx-a") {
            if (!needVal(mtxA)) return 1;
        } else if (arg == "--out-b") {
            if (!needVal(outB)) return 1;
        } else if (arg == "--out-dir") {
            if (!needVal(outDir)) return 1;
        } else if (arg == "--prefix") {
            if (!needVal(prefix)) return 1;
        } else if (arg == "--archetype") {
            if (!needVal(singleArch)) return 1;
        } else if (arg == "--archetypes") {
            if (!needVal(multiArchs)) return 1;
        } else if (arg == "--seed") {
            if (!needVal(v)) return 1;
            cfg.seed = std::stoull(v);
        } else if (arg == "--scale-ratio-exp") {
            if (!needVal(v)) return 1;
            cfg.scaleRatioExp = std::stod(v);
        } else if (arg == "--regions") {
            if (!needVal(v)) return 1;
            cfg.numRegions = std::stoi(v);
        } else if (arg == "--contrast-exp") {
            if (!needVal(v)) return 1;
            cfg.contrastExp = std::stod(v);
        } else if (arg == "--dof-stride") {
            if (!needVal(v)) return 1;
            cfg.dofStride = std::stoi(v);
        } else if (arg == "--rot-eps") {
            if (!needVal(v)) return 1;
            cfg.rotEps = std::stod(v);
        } else if (arg == "--alpha") {
            if (!needVal(v)) return 1;
            cfg.galerkinAlpha = std::stod(v);
        } else if (arg == "--delta") {
            if (!needVal(v)) return 1;
            cfg.illcondDelta = std::stod(v);
        } else if (arg == "--subset-frac") {
            if (!needVal(v)) return 1;
            cfg.subsetFrac = std::stod(v);
        } else if (arg == "--audit-steps") {
            if (!needVal(v)) return 1;
            cfg.lanczosAuditSteps = std::stoi(v);
        } else if (arg == "--threads") {
            if (!needVal(v)) return 1;
            cfg.numThreads = std::stoi(v);
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    if (mtxA.empty()) {
        PrintUsage(argv[0]);
        return 1;
    }

    std::vector<std::pair<ai4eigen::BArchetype, std::string>> jobs;
    if (!singleArch.empty()) {
        ai4eigen::BArchetype arch;
        if (!ai4eigen::ParseBArchetype(singleArch, arch)) {
            std::cerr << "Invalid --archetype: " << singleArch << "\n";
            return 1;
        }
        if (outB.empty()) {
            std::cerr << "Missing --out-b for single-archetype mode\n";
            return 1;
        }
        jobs.push_back({arch, outB});
    } else if (!multiArchs.empty()) {
        if (outDir.empty() || prefix.empty()) {
            std::cerr << "Multi-archetype mode requires --out-dir and --prefix\n";
            return 1;
        }
        for (const std::string& tok : SplitCsv(multiArchs)) {
            ai4eigen::BArchetype arch;
            if (!ai4eigen::ParseBArchetype(tok, arch)) {
                std::cerr << "Invalid archetype token: " << tok << "\n";
                return 1;
            }
            const std::string dst = outDir + "/" + prefix + "__" + ai4eigen::BArchetypeName(arch) + ".mtx";
            jobs.push_back({arch, dst});
        }
    } else {
        std::cerr << "Specify either --archetype or --archetypes\n";
        return 1;
    }

    CanonicalSymCsr matA;
    std::string err;
    const auto tLoad0 = std::chrono::steady_clock::now();
    if (!LoadCanonicalSymmetricCsr(mtxA, matA, err)) {
        std::cerr << "[ERROR] " << err << "\n";
        return 2;
    }
    const double loadMs =
        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tLoad0).count();

    int anyFailed = 0;
    for (const auto& job : jobs) {
        ai4eigen::BGenConfig jCfg = cfg;
        jCfg.archetype = job.first;

        ai4eigen::BGenAuditReport rep;
        const auto tGen0 = std::chrono::steady_clock::now();
        const auto matB = ai4eigen::GenerateSyntheticBMatrix<long long>(
            matA.n, matA.rp.data(), matA.ci.data(), matA.val.data(), jCfg, &rep);
        const double genMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tGen0).count();

        const auto tWr0 = std::chrono::steady_clock::now();
        const std::string comment =
            "archetype=" + rep.archetype + " seed=" + std::to_string(jCfg.seed) +
            " ab_log10_fro_ratio=" + std::to_string(rep.abLog10FroRatio);
        if (!ai4eigen::WriteMatrixMarketSymmetricLower(job.second, matB, comment, err)) {
            std::cerr << "[ERROR] " << err << "\n";
            return 3;
        }
        const double writeMs =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tWr0).count();

        if (!rep.auditPassed) {
            anyFailed = 1;
        }
        std::cout << std::setprecision(6)
                  << "{\"archetype\":\"" << JsonEscape(rep.archetype)
                  << "\",\"n\":" << rep.n
                  << ",\"nnz_a\":" << rep.nnzA
                  << ",\"nnz_b\":" << rep.nnzB
                  << ",\"nnz_ratio_ba\":" << rep.nnzRatioBA
                  << ",\"is_diagonal\":" << (rep.isDiagonal ? "true" : "false")
                  << ",\"expected_spd\":" << (rep.expectedSpd ? "true" : "false")
                  << ",\"audit_passed\":" << (rep.auditPassed ? "true" : "false")
                  << ",\"diag_pos_frac\":" << rep.diagPosFrac
                  << ",\"diag_log_span\":" << rep.diagLogSpan
                  << ",\"ab_log10_fro_ratio\":" << rep.abLog10FroRatio
                  << ",\"est_min_eig_b\":" << rep.estMinEigB
                  << ",\"est_max_eig_b\":" << rep.estMaxEigB
                  << ",\"est_cond_b\":" << rep.estCondB
                  << ",\"load_ms\":" << loadMs
                  << ",\"gen_ms\":" << genMs
                  << ",\"write_ms\":" << writeMs
                  << ",\"out_b\":\"" << JsonEscape(job.second)
                  << "\",\"msg\":\"" << JsonEscape(rep.message) << "\"}\n";
    }
    return anyFailed;
}
