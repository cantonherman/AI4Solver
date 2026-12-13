// Standalone CLI tool for extracting EigenFeatV2 features (40 core A + 10 B/pencil)
// from Matrix Market (.mtx) files or "name path [path_b]" manifest files.
// Zero hardcoded paths; C++17 + optional OpenMP.

#include <algorithm>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "eigen_feature_extractor.hpp"

namespace {

struct CsrMatrix {
    int n = 0;
    long long nnz = 0;
    std::vector<int> rp;
    std::vector<int> ci;
    std::vector<double> val;
    bool symmetric = false;
};

bool LoadMatrixMarketCsr(const std::string& path, CsrMatrix& m, std::string& err) {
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
        err = "Complex matrices are not supported by real EigenFeatV2: " + path;
        return false;
    }
    m.symmetric = (line.find("symmetric") != std::string::npos);
    const bool pattern = (line.find("pattern") != std::string::npos);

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
    std::vector<int> deg(static_cast<std::size_t>(m.n), 0);
    std::vector<int> ui(static_cast<std::size_t>(nz));
    std::vector<int> uj(static_cast<std::size_t>(nz));
    std::vector<double> uv(static_cast<std::size_t>(nz), 1.0);

    for (long long k = 0; k < nz; ++k) {
        int i = 0, j = 0;
        double v = 1.0;
        if (pattern) {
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
            err = "Out-of-range index in: " + path;
            return false;
        }
        ui[static_cast<std::size_t>(k)] = i;
        uj[static_cast<std::size_t>(k)] = j;
        uv[static_cast<std::size_t>(k)] = v;
        deg[static_cast<std::size_t>(i)]++;
        if (m.symmetric && i != j) {
            deg[static_cast<std::size_t>(j)]++;
        }
    }

    m.rp.assign(static_cast<std::size_t>(m.n + 1), 0);
    for (int i = 0; i < m.n; ++i) {
        m.rp[static_cast<std::size_t>(i + 1)] = m.rp[static_cast<std::size_t>(i)] + deg[static_cast<std::size_t>(i)];
    }
    m.nnz = m.rp[static_cast<std::size_t>(m.n)];
    m.ci.resize(static_cast<std::size_t>(m.nnz));
    m.val.resize(static_cast<std::size_t>(m.nnz));
    std::vector<int> cur = m.rp;

    for (long long k = 0; k < nz; ++k) {
        const int i = ui[static_cast<std::size_t>(k)];
        const int j = uj[static_cast<std::size_t>(k)];
        const double v = uv[static_cast<std::size_t>(k)];
        const int p = cur[static_cast<std::size_t>(i)]++;
        m.ci[static_cast<std::size_t>(p)] = j;
        m.val[static_cast<std::size_t>(p)] = v;
        if (m.symmetric && i != j) {
            const int q = cur[static_cast<std::size_t>(j)]++;
            m.ci[static_cast<std::size_t>(q)] = i;
            m.val[static_cast<std::size_t>(q)] = v;
        }
    }
    return true;
}

struct JobEntry {
    std::string name;
    std::string pathA;
    std::string pathB;
};

void PrintUsage(const char* prog) {
    std::cerr << "Usage:\n"
              << "  " << prog << " --mtx-a <A.mtx> [--mtx-b <B.mtx>] [--name <label>] [options]\n"
              << "  " << prog << " --manifest <list.txt> [options]\n"
              << "Options:\n"
              << "  --out-tsv <file>        Output TSV path (default: stdout)\n"
              << "  --threads <int>         OpenMP thread count (default: 0 = env)\n"
              << "  --lanczos-steps <int>   Fused Lanczos steps in [4,16] (default: 8)\n"
              << "  --no-bfs                Disable Group B BFS features (Tier-1 mode)\n";
}

} // namespace

int main(int argc, char** argv) {
    std::string mtxA, mtxB, singleName, manifestPath, outPath;
    ai4eigen::EigenFeatureConfig cfg;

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
        if (arg == "--mtx-a") {
            if (!needVal(mtxA)) return 1;
        } else if (arg == "--mtx-b") {
            if (!needVal(mtxB)) return 1;
        } else if (arg == "--name") {
            if (!needVal(singleName)) return 1;
        } else if (arg == "--manifest") {
            if (!needVal(manifestPath)) return 1;
        } else if (arg == "--out-tsv") {
            if (!needVal(outPath)) return 1;
        } else if (arg == "--threads") {
            std::string v;
            if (!needVal(v)) return 1;
            cfg.numThreads = std::stoi(v);
        } else if (arg == "--lanczos-steps") {
            std::string v;
            if (!needVal(v)) return 1;
            cfg.lanczosSteps = std::stoi(v);
        } else if (arg == "--no-bfs") {
            cfg.enableBfs = false;
        } else if (arg == "-h" || arg == "--help") {
            PrintUsage(argv[0]);
            return 0;
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            PrintUsage(argv[0]);
            return 1;
        }
    }

    std::vector<JobEntry> jobs;
    if (!mtxA.empty()) {
        std::string nm = singleName;
        if (nm.empty()) {
            nm = mtxA;
            const auto sl = nm.find_last_of("/\\");
            if (sl != std::string::npos) nm = nm.substr(sl + 1);
            const auto dt = nm.rfind('.');
            if (dt != std::string::npos) nm = nm.substr(0, dt);
        }
        jobs.push_back({nm, mtxA, mtxB});
    } else if (!manifestPath.empty()) {
        std::ifstream mf(manifestPath);
        if (!mf) {
            std::cerr << "Failed to open manifest: " << manifestPath << "\n";
            return 1;
        }
        std::string line;
        while (std::getline(mf, line)) {
            if (line.empty() || line[0] == '#') continue;
            std::istringstream iss(line);
            std::string nm, pa, pb;
            if (!(iss >> nm >> pa)) continue;
            if (nm == "name" && (pa == "path" || pa == "path_a")) continue; // Skip header row
            if (iss >> pb) {
                if (pb == "-" || pb == "NONE" || pb == "none") pb.clear();
            }
            jobs.push_back({nm, pa, pb});
        }
    } else {
        PrintUsage(argv[0]);
        return 1;
    }

    std::ofstream outFile;
    std::ostream* os = &std::cout;
    if (!outPath.empty()) {
        outFile.open(outPath);
        if (!outFile) {
            std::cerr << "Failed to open output TSV: " << outPath << "\n";
            return 1;
        }
        os = &outFile;
    }

    bool wroteHeader = false;
    int failures = 0;
    for (const auto& job : jobs) {
        CsrMatrix matA, matB;
        std::string err;
        if (!LoadMatrixMarketCsr(job.pathA, matA, err)) {
            std::cerr << "[ERROR] " << job.name << ": " << err << "\n";
            failures++;
            continue;
        }
        bool hasB = false;
        if (!job.pathB.empty()) {
            if (!LoadMatrixMarketCsr(job.pathB, matB, err)) {
                std::cerr << "[ERROR] " << job.name << " (B): " << err << "\n";
                failures++;
                continue;
            }
            if (matB.n != matA.n) {
                std::cerr << "[ERROR] " << job.name << ": B dimension mismatch\n";
                failures++;
                continue;
            }
            hasB = true;
        }

        const auto t0 = std::chrono::steady_clock::now();
        const auto feats = hasB
                               ? ai4eigen::ExtractEigenFeatures<int>(matA.n, matA.rp.data(), matA.ci.data(), matA.val.data(),
                                                                     matB.rp.data(), matB.ci.data(), matB.val.data(), cfg)
                               : ai4eigen::ExtractEigenFeatures<int>(matA.n, matA.rp.data(), matA.ci.data(), matA.val.data(),
                                                                     nullptr, nullptr, nullptr, cfg);
        const double elapsedMs = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        if (!wroteHeader) {
            *os << "name\tdim\tnnz\textract_ms";
            for (const auto& fn : feats.names) {
                *os << "\t" << fn;
            }
            *os << "\n";
            wroteHeader = true;
        }
        *os << job.name << "\t" << matA.n << "\t" << matA.nnz << "\t"
            << std::fixed << std::setprecision(4) << elapsedMs
            << std::scientific << std::setprecision(8);
        for (double v : feats.values) {
            *os << "\t" << v;
        }
        *os << "\n";
    }

    return (failures == 0) ? 0 : 2;
}
